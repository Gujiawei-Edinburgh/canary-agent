//! One driver invocation per active turn. The runtime owns and polls the
//! future. Dropping it must release the transport and cancel outstanding I/O.
use super::{ModelClient, ModelDescriptor, ModelRequest, ModelResponse, ModelStreamEvent};
use crate::{AgentError, Result};
use std::{
    future::{poll_fn, Future},
    pin::Pin,
    sync::{Arc, Mutex},
    task::Poll,
};
use tokio::sync::mpsc;

pub type DriverFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

#[derive(Debug, Clone)]
pub struct ModelSessionContext {
    pub thread_id: String,
    pub turn_id: String,
}

/// Each generation receives a fresh projection including committed tool results.
/// A stateful adapter is responsible for translating it to provider deltas.
#[derive(Debug)]
pub enum ModelCommand {
    Generate { id: usize, request: ModelRequest },
    Input(ModelInput),
}

/// Out-of-band live input. This bypasses the durable steering queue.
#[derive(Debug)]
pub enum ModelInput {
    Audio(Vec<u8>),
    Text(String),
    /// Encoded frame. Format and time base are negotiated by the adapter.
    Video(Vec<u8>),
}

#[derive(Debug)]
pub enum ModelEvent {
    /// Provider-initiated response. Use the next sequential generation ID,
    /// counting both Generate commands and provider starts from zero.
    Started {
        id: usize,
    },
    Stream {
        id: usize,
        event: ModelStreamEvent,
    },
    Completed {
        id: usize,
        response: ModelResponse,
    },
    /// Session output can arrive during inference, tool calls or idle waits.
    Output(ModelOutput),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ModelOutput {
    Audio(Vec<u8>),
    Transcript { text: String, finalized: bool },
}

pub struct ModelIo {
    pub context: ModelSessionContext,
    pub commands: mpsc::Receiver<ModelCommand>,
    pub events: mpsc::Sender<ModelEvent>,
}

/// Live input modalities and whether an idle session may initiate a response.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelCapabilities {
    pub text: bool,
    pub audio: bool,
    pub video: bool,
    pub autonomous: bool,
}

impl ModelCapabilities {
    pub const LIVE: Self = Self {
        text: true,
        audio: true,
        video: false,
        autonomous: false,
    };

    pub fn supports(self, input: &ModelInput) -> bool {
        match input {
            ModelInput::Text(_) => self.text,
            ModelInput::Audio(_) => self.audio,
            ModelInput::Video(_) => self.video,
        }
    }
}

/// A driver runs until dropped or disconnected. Emit exactly one completion
/// per generation. An early return (including EOF) ends the session.
pub trait ModelDriver: Send + Sync {
    fn model_descriptor(&self) -> ModelDescriptor;
    fn accepts_input(&self) -> bool {
        false
    }
    fn capabilities(&self) -> ModelCapabilities {
        if self.accepts_input() {
            ModelCapabilities::LIVE
        } else {
            ModelCapabilities::default()
        }
    }
    fn run(&self, io: ModelIo) -> DriverFuture<'_, ()>;
}

pub struct RequestResponseDriver {
    client: Arc<dyn ModelClient>,
}

impl RequestResponseDriver {
    pub fn new(client: Arc<dyn ModelClient>) -> Self {
        Self { client }
    }
}

fn closed() -> AgentError {
    AgentError::Model("model channel closed".into())
}

impl ModelDriver for RequestResponseDriver {
    fn model_descriptor(&self) -> ModelDescriptor {
        self.client.model_descriptor()
    }

    fn run(&self, mut io: ModelIo) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            while let Some(command) = io.commands.recv().await {
                let ModelCommand::Generate { id, request } = command else {
                    return Err(AgentError::Model("unexpected live input".into()));
                };
                // A synchronous callback cannot await capacity. Forward the
                // common case immediately and buffer only the overflow from
                // one provider poll. Preserve FIFO until it has drained.
                let pending = Mutex::new(Vec::new());
                let mut emit = |event| {
                    let event = ModelEvent::Stream { id, event };
                    let mut overflow = pending.lock().unwrap();
                    if overflow.is_empty() {
                        if let Err(error) = io.events.try_send(event) {
                            overflow.push(error.into_inner());
                        }
                    } else {
                        overflow.push(event);
                    }
                };
                let mut call = self.client.stream_complete(request, &mut emit);
                let response = loop {
                    let result = poll_fn(|cx| {
                        let result = call.as_mut().poll(cx);
                        if result.is_ready() || !pending.lock().unwrap().is_empty() {
                            Poll::Ready(result)
                        } else {
                            Poll::Pending
                        }
                    })
                    .await;
                    let batch = std::mem::take(&mut *pending.lock().unwrap());
                    for event in batch {
                        io.events.send(event).await.map_err(|_| closed())?;
                    }
                    if let Poll::Ready(response) = result {
                        break response?;
                    }
                };
                io.events
                    .send(ModelEvent::Completed { id, response })
                    .await
                    .map_err(|_| closed())?;
            }
            Ok(())
        })
    }
}

/// A transport adapter owns framing, codecs, and mapping native response IDs
/// to the generation IDs received from the runtime.
pub trait LiveSessionClient: Send + Sync {
    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities::LIVE
    }
    fn model_descriptor(&self) -> ModelDescriptor;
    fn connect(&self, context: ModelSessionContext) -> DriverFuture<'_, LiveSession>;
}

pub struct LiveSession {
    pub sender: Box<dyn LiveSender>,
    pub receiver: Box<dyn LiveReceiver>,
}

pub trait LiveSender: Send {
    fn send(&mut self, command: ModelCommand) -> DriverFuture<'_, ()>;
}

pub trait LiveReceiver: Send {
    fn receive(&mut self) -> DriverFuture<'_, Option<ModelEvent>>;
}

pub struct LiveSessionDriver {
    client: Arc<dyn LiveSessionClient>,
}

impl LiveSessionDriver {
    pub fn new(client: Arc<dyn LiveSessionClient>) -> Self {
        Self { client }
    }
}

impl ModelDriver for LiveSessionDriver {
    fn model_descriptor(&self) -> ModelDescriptor {
        self.client.model_descriptor()
    }

    fn capabilities(&self) -> ModelCapabilities {
        self.client.capabilities()
    }

    fn accepts_input(&self) -> bool {
        let c = self.capabilities();
        c.text || c.audio || c.video
    }

    fn run(&self, mut io: ModelIo) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            let LiveSession {
                mut sender,
                mut receiver,
            } = self.client.connect(io.context).await?;
            // Keep each loop pinned across progress on the other half. In
            // particular, receiving an event must not cancel a partial send.
            let write = async {
                while let Some(command) = io.commands.recv().await {
                    sender.send(command).await?;
                }
                Ok(())
            };
            let read = async {
                while let Some(event) = receiver.receive().await? {
                    io.events.send(event).await.map_err(|_| closed())?;
                }
                Err(AgentError::Model("live model disconnected".into()))
            };
            tokio::select! {
                result = write => result,
                result = read => result,
            }
        })
    }
}
