#![doc = include_str!("../README.md")]

mod host;
mod role;

use canary_agent_host_channel::ChannelError;
use canary_agent_runtime::{AgentError, TurnOutcome, TurnStreamEvent};

/// Local user input. The Agent decides how to process each event.
pub use canary_agent_runtime::UserInput as HostEvent;
pub use host::{AgentHost, AgentHostHandle, ShutdownHandle};
pub use role::{AgentRole, HostAction};

pub type Result<T> = std::result::Result<T, HostError>;

#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error(transparent)]
    Channel(#[from] ChannelError),
    #[error("role failed: {0}")]
    Role(String),
    #[error("host outbound message queue is full")]
    OutboxFull,
}

/// Local observations. These never go to the peer automatically.
#[derive(Debug)]
pub enum HostObservation {
    Agent(TurnStreamEvent),
    Finished(canary_agent_runtime::Result<TurnOutcome>),
    SteeringRecorded { input_id: String },
    ActionFailed(AgentError),
}
