use crate::Result;
use serde_json::Value;
use std::{future::Future, pin::Pin};
use tokio::sync::mpsc;

/// Local input from a registered producer. The Agent journals text and
/// decides whether the current execution can accept transient media.
#[derive(Debug, Clone, PartialEq)]
pub enum UserInput {
    Text(String),
    Audio(Vec<u8>),
    Video(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    User {
        text: String,
    },
    External {
        source: String,
        name: String,
        payload: Value,
    },
}

/// The host decides which producers to listen to and how they are multiplexed.
pub trait AgentEventSource: Send {
    /// Wait for a ready event. Return `Ok(None)` to close the source.
    /// Dropping a pending wait must not consume an event: steering or abort
    /// can wake the turn before the source does.
    fn wait(&mut self) -> Pin<Box<dyn Future<Output = Result<Option<AgentEvent>>> + Send + '_>>;
}

impl AgentEventSource for mpsc::Receiver<AgentEvent> {
    fn wait(&mut self) -> Pin<Box<dyn Future<Output = Result<Option<AgentEvent>>> + Send + '_>> {
        Box::pin(async move { Ok(self.recv().await) })
    }
}

impl AgentEventSource for &mut dyn AgentEventSource {
    fn wait(&mut self) -> Pin<Box<dyn Future<Output = Result<Option<AgentEvent>>> + Send + '_>> {
        (**self).wait()
    }
}
