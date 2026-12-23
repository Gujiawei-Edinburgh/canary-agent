//! One owner task per thread execution, from first input through idle waits.
//! All transport and operation futures are dropped with that execution.
mod registry;
use crate::model::ModelInput;

use crate::{
    AgentError, AgentEvent, AgentEventSource, FunctionExecution, ModelCapabilities, ModelClient,
    ModelCommand, ModelDescriptor, ModelDriver, ModelEvent, ModelIo, ModelRequest,
    ModelSessionContext, RequestResponseDriver, Result, UserInput,
};
use canary_agent_kernel::MediaKind;
use futures_util::{stream, StreamExt};
pub use registry::Registration;
use registry::{Class, EventRegistry};
use std::{
    future::{poll_fn, Future},
    sync::Arc,
};
use tokio::sync::{mpsc, oneshot};

enum Change {
    Input(Registration, mpsc::Receiver<UserInput>),
    Add(Registration, Box<dyn AgentEventSource>),
    Remove(Registration),
}

/// A control interest scoped to a single execution. Clones keep admission open
/// even with zero sources. Drop the last clone to finish when all sources close.
#[derive(Clone)]
pub struct InterestHandle(mpsc::Sender<Change>);

impl InterestHandle {
    /// Queue a recurring source. Changes are applied in FIFO order by the owner.
    pub fn register(&self, source: impl AgentEventSource + 'static) -> Result<Registration> {
        let id = Registration::new();
        self.send(Change::Add(id, Box::new(source)))?;
        Ok(id)
    }

    /// Register a bounded source of user input. The Agent owns admission,
    /// journal ordering and the decision to use live media.
    pub fn register_input(&self, input: mpsc::Receiver<UserInput>) -> Result<Registration> {
        let id = Registration::new();
        self.send(Change::Input(id, input))?;
        Ok(id)
    }

    /// Queue removal. An already delivered event cannot be withdrawn.
    pub fn unregister(&self, id: Registration) -> Result<()> {
        self.send(Change::Remove(id))
    }

    fn send(&self, change: Change) -> Result<()> {
        self.0
            .try_send(change)
            .map_err(|e| AgentError::Interest(e.to_string()))
    }
}

#[derive(Clone)]
pub(crate) struct ExecutionConfig(Arc<dyn ModelDriver>);

impl ExecutionConfig {
    pub fn new(driver: Arc<dyn ModelDriver>) -> Self {
        Self(driver)
    }
    pub fn request_response(client: Arc<dyn ModelClient>) -> Self {
        Self::new(Arc::new(RequestResponseDriver::new(client)))
    }
    pub fn model_descriptor(&self) -> ModelDescriptor {
        self.0.model_descriptor()
    }
    pub fn core<'a>(&self) -> ExecutionCore<'a> {
        ExecutionCore {
            driver: self.0.clone(),
            capabilities: self.0.capabilities(),
            registry: EventRegistry::new(),
            commands: None,
            failure: None,
        }
    }
}

pub(crate) enum Event {
    Abort,
    Model(ModelEvent),
    Function(Result<FunctionExecution>),
    Disconnected(AgentError),
    Steering(Result<()>),
    Input(Result<AgentEvent>),
    Media(MediaKind, Vec<u8>),
    InputsClosed,
}

enum Completion {
    Deliver(Event),
    Control(Change),
    DriverEnded(AgentError),
    OutputClosed,
}

#[derive(Clone, Copy)]
pub(crate) enum WaitFor {
    Runtime,
    Input,
}

pub(crate) struct ExecutionCore<'a> {
    driver: Arc<dyn ModelDriver>,
    capabilities: ModelCapabilities,
    registry: EventRegistry<'a, Completion>,
    commands: Option<mpsc::Sender<ModelCommand>>,
    failure: Option<AgentError>,
}

impl<'a> ExecutionCore<'a> {
    pub fn controls(&mut self) -> InterestHandle {
        let (tx, mut rx) = mpsc::channel(256);
        self.registry.recurring(
            Registration::new(),
            Class::Control,
            stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Completion::Control),
        );
        InterestHandle(tx)
    }

    pub fn register_source(&mut self, id: Registration, source: Box<dyn AgentEventSource + 'a>) {
        self.registry.recurring(
            id,
            Class::Input,
            stream::unfold(source, |mut source| async move {
                let input = source.wait().await.transpose()?;
                Some((Completion::Deliver(Event::Input(input)), source))
            }),
        );
    }

    pub fn register_once(&mut self, input: AgentEvent) {
        self.registry.once(Class::Input, async move {
            Completion::Deliver(Event::Input(Ok(input)))
        });
    }

    pub fn abort_on(&mut self, signal: impl Future<Output = ()> + Send + 'a) {
        self.registry.once(Class::Abort, async move {
            signal.await;
            Completion::Deliver(Event::Abort)
        });
    }

    pub fn steering_on(&mut self, signal: impl Future<Output = Result<()>> + Send + 'a) {
        self.registry.once(Class::Steering, async move {
            Completion::Deliver(Event::Steering(signal.await))
        });
    }

    pub fn has_inputs(&self) -> bool {
        self.registry.has_inputs()
    }

    pub fn start_model(&mut self, context: ModelSessionContext) {
        let (commands, rx) = mpsc::channel(32);
        let (events, mut output) = mpsc::channel(64);
        let io = ModelIo {
            context,
            commands: rx,
            events,
        };
        let driver = self.driver.clone();
        let (stop, mut stopped) = oneshot::channel();
        self.registry.once(Class::Runtime, async move {
            let error = driver
                .run(io)
                .await
                .err()
                .unwrap_or_else(|| AgentError::Model("model driver closed".into()));
            let _ = stop.send(());
            Completion::DriverEnded(error)
        });
        // Preserve all buffered deltas and usage ahead of EOF.
        self.registry.recurring(
            Registration::new(),
            Class::Runtime,
            stream::poll_fn(move |cx| {
                // A custom driver can leave sender clones behind. Stop accepting
                // writes when run() ends even if a clone is still alive.
                if !output.is_closed() && std::pin::Pin::new(&mut stopped).poll(cx).is_ready() {
                    output.close();
                }
                output.poll_recv(cx)
            })
            .map(|event| Completion::Deliver(Event::Model(event)))
            .chain(stream::once(async { Completion::OutputClosed })),
        );
        self.commands = Some(commands);
    }

    pub fn supports_media(&self, modality: MediaKind) -> bool {
        match modality {
            MediaKind::Audio => self.capabilities.audio,
            MediaKind::Video => self.capabilities.video,
        }
    }

    pub fn media(&self, modality: MediaKind, frame: Vec<u8>) -> Result<()> {
        if !self.supports_media(modality) {
            return Err(AgentError::Model("unsupported live input modality".into()));
        }
        let input = match modality {
            MediaKind::Audio => ModelInput::Audio(frame),
            MediaKind::Video => ModelInput::Video(frame),
        };
        let commands = self.commands.as_ref().expect("model started");
        // The owner serializes all sends. Keep one slot for generation.
        if commands.capacity() <= 1 {
            return Err(AgentError::Model("live input queue full".into()));
        }
        commands
            .try_send(ModelCommand::Input(input))
            .map_err(|error| AgentError::Model(format!("live input unavailable: {error}")))
    }

    pub fn generate(&self, id: usize, request: ModelRequest) -> Result<()> {
        self.commands
            .as_ref()
            .expect("model started")
            .try_send(ModelCommand::Generate { id, request })
            .map_err(|e| AgentError::Model(format!("cannot submit generation: {e}")))
    }

    pub fn register_function(
        &mut self,
        function: impl Future<Output = Result<FunctionExecution>> + Send + 'a,
    ) {
        self.registry.once(Class::Runtime, async move {
            Completion::Deliver(Event::Function(function.await))
        });
    }

    pub async fn wait(&mut self, scope: WaitFor) -> Event {
        loop {
            let completion = poll_fn(|cx| {
                self.registry
                    .poll_ready(cx, matches!(scope, WaitFor::Input))
            })
            .await;
            match completion {
                Some(Completion::Control(Change::Input(id, mut input))) => {
                    // User input must remain live during tools and inference.
                    self.registry.recurring(
                        id,
                        Class::User,
                        stream::poll_fn(move |cx| input.poll_recv(cx)).map(|item| {
                            Completion::Deliver(match item {
                                UserInput::Text(text) => {
                                    Event::Input(Ok(AgentEvent::User { text }))
                                }
                                UserInput::Audio(bytes) => Event::Media(MediaKind::Audio, bytes),
                                UserInput::Video(bytes) => Event::Media(MediaKind::Video, bytes),
                            })
                        }),
                    );
                }
                Some(Completion::Control(Change::Add(id, source))) => {
                    self.register_source(id, source)
                }
                Some(Completion::Control(Change::Remove(id))) => self.registry.remove(id),
                Some(Completion::DriverEnded(error)) => self.failure = Some(error),
                Some(Completion::OutputClosed) => {
                    return Event::Disconnected(
                        self.failure
                            .take()
                            .unwrap_or_else(|| AgentError::Model("model output closed".into())),
                    )
                }
                Some(Completion::Deliver(Event::Model(ModelEvent::Started { .. })))
                    if !self.capabilities.autonomous =>
                {
                    return Event::Disconnected(AgentError::Model(
                        "autonomous generation unsupported".into(),
                    ));
                }
                Some(Completion::Deliver(event)) => return event,
                None => return Event::InputsClosed,
            }
        }
    }
}
