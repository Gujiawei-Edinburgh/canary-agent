#![doc = include_str!("../README.md")]

mod in_proc;
mod message;

pub use in_proc::InProcAgentHostChannel;

include!(concat!(env!("OUT_DIR"), "/canary.agent.host.v1.rs"));

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ChannelError {
    #[error("both agent host endpoints have already been bound")]
    AlreadyBound,
    #[error("agent host channel is closed")]
    Closed,
    #[error("agent host message has no recognized body")]
    MissingBody,
    #[error("missing or empty host message field: {0}")]
    MissingField(&'static str),
}

/// A point-to-point connection. Each host binds once. The channel can be
/// dropped after both binds without interrupting the connection.
pub trait AgentHostChannel: Send + Sync {
    fn bind(&self) -> Result<std::sync::Arc<dyn AgentHostEndpoint>, ChannelError>;
}

/// One full-duplex endpoint. A host can share the endpoint with its producers
/// through an `Arc` while a single receive loop dispatches incoming messages.
#[async_trait::async_trait]
pub trait AgentHostEndpoint: Send + Sync {
    /// Validate the message and wait for capacity. Success means local
    /// admission. A peer signals task acceptance with `DelegationAccepted`.
    async fn send(&self, message: AgentHostMessage) -> Result<(), ChannelError>;

    /// Receive the next message in order, or `None` after the channel has
    /// closed and the inbound queue has drained. Cancelling a pending receive
    /// leaves the next message available.
    async fn receive(&self) -> Result<Option<AgentHostMessage>, ChannelError>;

    /// Stop new sends in both directions and wake pending operations.
    /// Both endpoints can still drain messages accepted before closure.
    fn close(&self);
}
