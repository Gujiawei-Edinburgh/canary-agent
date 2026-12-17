//! Agent-internal scheduling. The caller defines the event vocabulary and
//! decides when a delivered event can change the conversation.

mod registry;

use registry::EventRegistry;
pub(crate) use registry::Registration;
use std::future::{poll_fn, Future};

/// The owner drives all operations on its own task, including futures that
/// borrow a model callback or an input source. No detached tasks outlive it.
pub(crate) struct ExecutionCore<'a, E> {
    registry: EventRegistry<'a, E>,
}

impl<'a, E> ExecutionCore<'a, E> {
    pub(crate) fn new() -> Self {
        Self {
            registry: EventRegistry::new(),
        }
    }

    pub(crate) fn register(
        &mut self,
        operation: impl Future<Output = E> + Send + 'a,
    ) -> Registration {
        self.registry.register(operation)
    }

    /// Drop the registered wait. A completed registration is harmless.
    pub(crate) fn unregister(&mut self, id: Registration) {
        self.registry.remove(id);
    }

    /// Deliver one event. Remaining operations survive until the next wait
    /// or until the owner drops this scope. An empty registry returns None.
    pub(crate) async fn wait(&mut self) -> Option<E> {
        let (id, event) = poll_fn(|cx| self.registry.poll_ready(cx)).await?;
        self.unregister(id);
        Some(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::ready, time::Duration};
    use tokio::{sync::oneshot, time::timeout};

    #[tokio::test]
    async fn one_shot_waits_preserve_priority_and_can_be_rearmed() {
        let mut core = ExecutionCore::new();
        assert_eq!(core.wait().await, None);
        let first = core.register(ready(1));
        core.register(ready(2));
        assert_eq!(core.wait().await, Some(1));
        core.register(ready(3));
        core.unregister(first);
        assert_eq!(core.wait().await, Some(2));
        assert_eq!(core.wait().await, Some(3));
        assert_eq!(core.wait().await, None);
    }

    #[tokio::test]
    async fn removing_handles_out_of_order_preserves_priority_after_rebalancing() {
        let mut core = ExecutionCore::new();
        let handles: Vec<_> = (0..128).map(|i| core.register(ready(i))).collect();

        for i in (0..128).rev().step_by(2) {
            core.unregister(handles[i]);
        }
        core.register(ready(128));
        core.unregister(handles[63]); // A stale handle cannot remove a new entry.

        for expected in (0..=128).step_by(2) {
            assert_eq!(core.wait().await, Some(expected));
        }
        assert_eq!(core.wait().await, None);
    }

    #[tokio::test]
    async fn pending_operation_survives_another_completion_and_wakes_the_owner() {
        let (tx, rx) = oneshot::channel();
        let mut core = ExecutionCore::new();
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
        let mut core = ExecutionCore::new();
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
        let mut core = ExecutionCore::new();
        let id = core.register(first);
        core.register(second);
        core.unregister(id);
        assert!(a.is_closed());
        assert!(!b.is_closed());
        drop(core);
        assert!(b.is_closed());
    }
}
