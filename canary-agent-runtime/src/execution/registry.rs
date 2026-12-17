use intrusive_collections::{intrusive_adapter, KeyAdapter, RBTree, RBTreeLink};
use std::{
    cell::RefCell,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

type Operation<'a, E> = Pin<Box<dyn Future<Output = E> + Send + 'a>>;

/// A handle is local to the registry that issued it. IDs are never reused.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Registration(u64);

struct Entry<'a, E> {
    link: RBTreeLink,
    registration: Registration,
    // Tree iteration borrows entries by shared reference. Only the operation
    // needs mutation during polling. The registration key stays immutable.
    operation: RefCell<Operation<'a, E>>,
}

intrusive_adapter!(EntryAdapter<'a, E> = Box<Entry<'a, E>>: Entry<'a, E> { link => RBTreeLink });

impl<'entry, E> KeyAdapter<'entry> for EntryAdapter<'_, E> {
    type Key = Registration;

    fn get_key(&self, entry: &'entry Entry<'_, E>) -> Registration {
        entry.registration
    }
}

/// One-shot waits indexed by registration ID. Removal takes O(log n).
/// Polling walks entries in registration order and stops at the first ready
/// operation, so a lower-priority source cannot consume input on a tie.
pub(super) struct EventRegistry<'a, E> {
    next: u64,
    entries: RBTree<EntryAdapter<'a, E>>,
}

impl<'a, E> EventRegistry<'a, E> {
    pub(super) fn new() -> Self {
        Self {
            next: 0,
            entries: RBTree::new(EntryAdapter::new()),
        }
    }

    pub(super) fn register(
        &mut self,
        operation: impl Future<Output = E> + Send + 'a,
    ) -> Registration {
        let registration = Registration(self.next);
        self.next = self.next.checked_add(1).expect("registration ID exhausted");
        self.entries.insert(Box::new(Entry {
            link: RBTreeLink::new(),
            registration,
            operation: RefCell::new(Box::pin(operation)),
        }));
        registration
    }

    pub(super) fn remove(&mut self, id: Registration) {
        self.entries.find_mut(&id).remove();
    }

    pub(super) fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Option<(Registration, E)>> {
        if self.entries.is_empty() {
            return Poll::Ready(None);
        }
        for entry in self.entries.iter() {
            if let Poll::Ready(event) = entry.operation.borrow_mut().as_mut().poll(cx) {
                return Poll::Ready(Some((entry.registration, event)));
            }
        }
        Poll::Pending
    }
}
