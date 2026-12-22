//! Only links and a slot number cross threads. Borrowed operations stay on the
//! owner task. A stale waker never dereferences a removed or recycled slot.
use futures_util::{stream, Stream};
use intrusive_collections::{
    intrusive_adapter, KeyAdapter, LinkedList, LinkedListAtomicLink, RBTree, RBTreeAtomicLink,
};
use slab::Slab;
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, Weak,
    },
    task::{Context, Poll, Wake, Waker},
};

/// Identifies one registration. A stale ID cannot remove another thread's interest.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Registration(u64);

impl Registration {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(
            NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("registration ID exhausted"),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Class {
    Abort,
    Runtime,
    Control,
    User,
    Steering,
    Input,
}

const CLASSES: usize = Class::Input as usize + 1;

struct Interest {
    id: Registration,
    slot: usize,
    class: Class,
    tree: RBTreeAtomicLink,
    ready: LinkedListAtomicLink,
    queue: Weak<Mutex<Ready>>,
    active: AtomicBool,
}

intrusive_adapter!(ById = Arc<Interest>: Interest { tree => RBTreeAtomicLink });
intrusive_adapter!(ByReadiness = Arc<Interest>: Interest { ready => LinkedListAtomicLink });
impl<'a> KeyAdapter<'a> for ById {
    type Key = Registration;
    fn get_key(&self, node: &'a Interest) -> Registration {
        node.id
    }
}

#[derive(Default)]
struct Ready {
    lists: [LinkedList<ByReadiness>; CLASSES],
    owner: Option<Waker>,
    runtime_last: bool,
    user_last: bool,
}

impl Ready {
    fn pop(&mut self, idle: bool) -> Option<Arc<Interest>> {
        // Abort always wins. Alternate runtime work with eligible inputs so a
        // continuous stream of live frames cannot starve the control path.
        if let Some(abort) = self.lists[Class::Abort as usize].pop_front() {
            return Some(abort);
        }
        let [_, runtime, control, user, steering, input] = &mut self.lists;
        let mut next_input = || {
            if let Some(change) = control.pop_front() {
                return Some(change);
            }
            if !idle {
                return user.pop_front();
            }
            if let Some(pending) = steering.pop_front() {
                return Some(pending);
            }
            // Alternate local user input and other application sources.
            if self.user_last {
                input.pop_front().or_else(|| user.pop_front())
            } else {
                user.pop_front().or_else(|| input.pop_front())
            }
        };
        let node = if self.runtime_last {
            next_input().or_else(|| runtime.pop_front())
        } else {
            runtime.pop_front().or_else(next_input)
        }?;
        self.runtime_last = node.class == Class::Runtime;
        if matches!(node.class, Class::User | Class::Input) {
            self.user_last = node.class == Class::User;
        }
        Some(node)
    }
}

impl Wake for Interest {
    fn wake(self: Arc<Self>) {
        let Some(queue) = self.queue.upgrade() else {
            return;
        };
        let owner = {
            let mut queue = queue.lock().unwrap();
            if !self.active.load(Ordering::Relaxed) || self.ready.is_linked() {
                return;
            }
            queue.lists[self.class as usize].push_back(self);
            queue.owner.take()
        };
        if let Some(owner) = owner {
            owner.wake()
        }
    }
}

struct Operation<'a, E> {
    stream: Pin<Box<dyn Stream<Item = E> + Send + 'a>>,
    once: bool,
}

pub(super) struct EventRegistry<'a, E> {
    interests: RBTree<ById>,
    operations: Slab<Operation<'a, E>>,
    ready: Arc<Mutex<Ready>>,
    inputs: usize,
}

impl<'a, E> EventRegistry<'a, E> {
    pub(super) fn new() -> Self {
        Self {
            interests: RBTree::new(ById::new()),
            operations: Slab::new(),
            ready: Arc::default(),
            inputs: 0,
        }
    }

    pub(super) fn has_inputs(&self) -> bool {
        self.inputs != 0
    }

    pub(super) fn once(
        &mut self,
        class: Class,
        future: impl Future<Output = E> + Send + 'a,
    ) -> Registration {
        let id = Registration::new();
        self.insert(
            id,
            class,
            Operation {
                stream: Box::pin(stream::once(future)),
                once: true,
            },
        );
        id
    }

    pub(super) fn recurring(
        &mut self,
        id: Registration,
        class: Class,
        stream: impl Stream<Item = E> + Send + 'a,
    ) {
        self.insert(
            id,
            class,
            Operation {
                stream: Box::pin(stream),
                once: false,
            },
        );
    }

    fn insert(&mut self, id: Registration, class: Class, operation: Operation<'a, E>) {
        let node = Arc::new(Interest {
            id,
            slot: self.operations.insert(operation),
            class,
            tree: RBTreeAtomicLink::new(),
            ready: LinkedListAtomicLink::new(),
            queue: Arc::downgrade(&self.ready),
            active: AtomicBool::new(true),
        });
        self.inputs += usize::from(matches!(class, Class::Control | Class::User | Class::Input));
        self.interests.insert(node.clone());
        node.wake(); // Install the producer's waker on the first eligible poll.
    }

    pub(super) fn remove(&mut self, id: Registration) {
        if let Some(node) = self.interests.find_mut(&id).remove() {
            {
                let mut queue = self.ready.lock().unwrap();
                node.active.store(false, Ordering::Relaxed);
                if node.ready.is_linked() {
                    let list = &mut queue.lists[node.class as usize];
                    // SAFETY: this link is only ever inserted in this immutable
                    // class's list, all changes hold this lock, and node owns
                    // a strong reference through removal.
                    unsafe { list.cursor_mut_from_ptr(Arc::as_ptr(&node)).remove() };
                }
            }
            self.inputs -= usize::from(matches!(
                node.class,
                Class::Control | Class::User | Class::Input
            ));
            self.operations.remove(node.slot); // Destructors may wake other interests.
        }
    }

    /// FIFO per class. Only inspect the fixed number of eligible list heads.
    /// Bound a poll pass so a self-waking operation yields to the executor.
    pub(super) fn poll_ready(&mut self, cx: &mut Context<'_>, idle: bool) -> Poll<Option<E>> {
        for _ in 0..128 {
            if self.operations.is_empty() || (idle && !self.has_inputs()) {
                return Poll::Ready(None);
            }
            let node = {
                let mut ready = self.ready.lock().unwrap();
                let Some(node) = ready.pop(idle) else {
                    let old = ready.owner.replace(cx.waker().clone());
                    drop(ready);
                    drop(old);
                    return Poll::Pending;
                };
                node
            };
            let op = &mut self.operations[node.slot];
            let waker = Waker::from(node.clone());
            match op
                .stream
                .as_mut()
                .poll_next(&mut Context::from_waker(&waker))
            {
                Poll::Pending => {}
                Poll::Ready(None) => self.remove(node.id),
                Poll::Ready(Some(event)) => {
                    if op.once {
                        self.remove(node.id)
                    } else {
                        node.wake()
                    }
                    return Poll::Ready(Some(event));
                }
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

#[cfg(test)]
impl<'a, E> EventRegistry<'a, E> {
    fn register(&mut self, future: impl Future<Output = E> + Send + 'a) -> Registration {
        self.once(Class::Runtime, future)
    }
    async fn wait(&mut self) -> Option<E> {
        std::future::poll_fn(|cx| self.poll_ready(cx, false)).await
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::{poll_fn, ready},
        time::Duration,
    };
    use tokio::{sync::oneshot, time::timeout};

    #[tokio::test]
    async fn one_shot_waits_preserve_priority_and_can_be_rearmed() {
        let mut core = EventRegistry::new();
        assert_eq!(core.wait().await, None);
        let first = core.register(ready(1));
        core.register(ready(2));
        assert_eq!(core.wait().await, Some(1));
        core.register(ready(3));
        core.remove(first);
        assert_eq!(core.wait().await, Some(2));
        assert_eq!(core.wait().await, Some(3));
        assert_eq!(core.wait().await, None);
    }

    #[tokio::test]
    async fn removing_handles_out_of_order_preserves_priority() {
        let mut core = EventRegistry::new();
        let handles: Vec<_> = (0..128).map(|i| core.register(ready(i))).collect();

        for i in (0..128).rev().step_by(2) {
            core.remove(handles[i]);
        }
        core.register(ready(128));
        core.remove(handles[63]); // A stale handle cannot remove a new entry.

        for expected in (0..=128).step_by(2) {
            assert_eq!(core.wait().await, Some(expected));
        }
        assert_eq!(core.wait().await, None);
    }

    #[tokio::test]
    async fn pending_operation_survives_another_completion_and_wakes_the_owner() {
        let (tx, rx) = oneshot::channel();
        let mut core = EventRegistry::new();
        core.register(async { rx.await.unwrap() });
        core.register(ready(1));
        assert_eq!(core.wait().await, Some(1));
        let sender = tokio::spawn(async move {
            tx.send(2).unwrap();
        });
        let event = timeout(Duration::from_secs(2), core.wait()).await.unwrap();
        sender.await.unwrap();
        assert_eq!(event, Some(2));
        assert_eq!(core.wait().await, None);
    }

    #[tokio::test]
    async fn cancelling_a_wait_keeps_the_registration_alive() {
        let (tx, rx) = oneshot::channel();
        let mut core = EventRegistry::new();
        core.register(rx);
        tokio::select! {
            biased;
            _ = core.wait() => panic!("no event is ready"),
            () = ready(()) => {}
        }
        tx.send(7).unwrap();
        assert_eq!(core.wait().await, Some(Ok(7)));
    }

    #[tokio::test]
    async fn unregister_and_drop_release_outstanding_waits() {
        let (a, first) = oneshot::channel::<()>();
        let (b, second) = oneshot::channel::<()>();
        let mut core = EventRegistry::new();
        let id = core.register(first);
        core.register(second);
        core.remove(id);
        assert!(a.is_closed());
        assert!(!b.is_closed());
        drop(core);
        assert!(b.is_closed());
    }

    #[tokio::test]
    async fn only_woken_interests_are_repolled_and_duplicate_wakes_coalesce() {
        use std::{
            sync::{Arc, Mutex},
            task::Poll,
        };
        let mut core = EventRegistry::new();
        let probes = Arc::new(Mutex::new(Vec::new()));
        let mut handles = Vec::new();
        for index in 0..4096 {
            let probes = probes.clone();
            handles.push(core.register(poll_fn(move |cx| {
                probes.lock().unwrap().push((index, cx.waker().clone()));
                Poll::<()>::Pending
            })));
        }
        let poll_once = |core: &mut EventRegistry<'_, ()>| {
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(core.poll_ready(&mut cx, false).is_pending());
        };
        for _ in 0..32 {
            poll_once(&mut core);
        }
        let initial = std::mem::take(&mut *probes.lock().unwrap());
        assert_eq!(initial.len(), 4096);
        poll_once(&mut core);
        assert!(probes.lock().unwrap().is_empty());

        for _ in 0..10 {
            initial[4095].1.wake_by_ref();
            initial[3].1.wake_by_ref();
        }
        core.remove(handles[8]);
        initial[8].1.wake_by_ref();
        poll_once(&mut core);
        assert_eq!(
            probes
                .lock()
                .unwrap()
                .iter()
                .map(|(i, _)| *i)
                .collect::<Vec<_>>(),
            [4095, 3]
        );
        drop(core);
        initial[3].1.wake_by_ref();
    }

    #[tokio::test]
    async fn self_wake_during_poll_survives_without_starving_other_waits() {
        let mut core = EventRegistry::new();
        let mut first = true;
        core.register(poll_fn(move |cx| {
            if std::mem::take(&mut first) {
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            } else {
                std::task::Poll::Ready(1)
            }
        }));
        core.register(ready(2));
        assert_eq!(core.wait().await, Some(2));
        assert_eq!(
            timeout(Duration::from_secs(2), core.wait()).await.unwrap(),
            Some(1)
        );
    }

    #[tokio::test]
    async fn continuous_runtime_output_cannot_starve_idle_inputs() {
        let mut registry = EventRegistry::new();
        registry.recurring(Registration::new(), Class::Runtime, stream::repeat(1));
        registry.once(Class::Input, ready(2));
        registry.once(Class::Abort, ready(3));
        assert_eq!(registry.wait().await, Some(3));
        assert_eq!(registry.wait().await, Some(1));
        assert_eq!(registry.wait().await, Some(1));
        assert_eq!(poll_fn(|cx| registry.poll_ready(cx, true)).await, Some(2));
    }

    #[tokio::test]
    async fn continuous_user_input_leaves_room_for_steering_and_application_events() {
        let mut registry = EventRegistry::new();
        registry.recurring(Registration::new(), Class::User, stream::repeat(1));
        registry.recurring(Registration::new(), Class::Input, stream::repeat(2));
        registry.once(Class::Steering, ready(3));
        assert_eq!(registry.wait().await, Some(1));
        for expected in [3, 2, 1, 2] {
            assert_eq!(
                poll_fn(|cx| registry.poll_ready(cx, true)).await,
                Some(expected)
            );
        }
    }

    #[tokio::test]
    async fn cross_thread_wakes_deliver_in_fifo_order() {
        let mut core = EventRegistry::new();
        let (a, first) = oneshot::channel();
        let (b, second) = oneshot::channel();
        core.register(first);
        core.register(second);
        tokio::select! {
            biased;
            _ = core.wait() => panic!("neither event is ready"),
            () = ready(()) => {}
        }
        std::thread::spawn(move || {
            b.send(2).unwrap();
            a.send(1).unwrap();
        })
        .join()
        .unwrap();
        assert_eq!(core.wait().await, Some(Ok(2)));
        assert_eq!(core.wait().await, Some(Ok(1)));
    }
}
