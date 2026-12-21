use crate::Result;
use canary_agent_host_channel::{AgentHostMessage, Delegation};
use canary_agent_runtime::{InterestHandle, ModelInput, SuspensionResolution};
use serde_json::Value;

/// A stateful message handler. Return an empty vector to buffer or ignore a
/// message. The host applies actions in order without waiting for turns to end.
pub trait AgentRole: Send {
    fn handle_message(&mut self, message: AgentHostMessage) -> Result<Vec<HostAction>>;
}

pub enum HostAction {
    /// Accept a peer task on a local thread and report the terminal outcome.
    StartTask {
        thread_id: String,
        conversation_id: String,
        delegation: Delegation,
    },
    /// Only cancel the execution matching both identifiers.
    CancelTask {
        conversation_id: String,
        delegation_id: String,
    },
    /// Start a local turn without sending its answer to the peer.
    RunTurn {
        thread_id: String,
        input: String,
        metadata: Value,
    },
    /// Start a long-lived execution with application-defined interests.
    Run {
        thread_id: String,
        metadata: Value,
        configure: Box<dyn FnOnce(InterestHandle) -> canary_agent_runtime::Result<()> + Send>,
    },
    Steer {
        thread_id: String,
        text: String,
    },
    Abort {
        thread_id: String,
    },
    ModelInput {
        thread_id: String,
        input: ModelInput,
    },
    Recover {
        thread_id: String,
    },
    /// The application must authorize the resolution before submitting it.
    Resume {
        thread_id: String,
        suspension_id: String,
        resolution: SuspensionResolution,
    },
    SendMessage(AgentHostMessage),
}
