use crate::{AgentRole, HostAction, HostError, HostEvent, HostObservation, Result};
use canary_agent_host_channel::{
    delegation_result::Outcome, AgentHostEndpoint, AgentHostMessage, ChannelError,
    DelegationAccepted, DelegationFailure, DelegationOutput, DelegationResult,
};
use canary_agent_runtime::{
    Agent, AgentError, InterestHandle, Registration, TurnOutcome, TurnStreamEvent,
};
use futures_util::{future::BoxFuture, stream::FuturesUnordered, FutureExt, StreamExt};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

type Observer = Arc<dyn Fn(&str, HostObservation) + Send + Sync>;
type SendFuture = BoxFuture<'static, std::result::Result<(), ChannelError>>;

#[derive(Clone, PartialEq, Eq, Hash)]
struct TaskId {
    conversation_id: String,
    delegation_id: String,
}

impl TaskId {
    fn result(self, outcome: Outcome) -> AgentHostMessage {
        AgentHostMessage::new(
            self.conversation_id,
            DelegationResult {
                delegation_id: self.delegation_id,
                outcome: Some(outcome),
            },
        )
    }
}

/// Signal cooperative shutdown. Await the host's run future to wait for
/// cancellation to be recorded and all owned operations to finish.
#[derive(Clone)]
pub struct ShutdownHandle(CancellationToken);

impl ShutdownHandle {
    pub fn shutdown(&self) {
        self.0.cancel();
    }
}

/// A local thread's input registrations. Clone to attach independent producers.
/// The last handle can be dropped to let the execution finish as sources close.
#[derive(Clone)]
pub struct AgentHostHandle(watch::Receiver<Option<InterestHandle>>);

impl AgentHostHandle {
    /// Wait for host startup and register a bounded source on this thread.
    pub async fn submit(
        &self,
        input: mpsc::Receiver<HostEvent>,
    ) -> canary_agent_runtime::Result<Registration> {
        let mut ready = self.0.clone();
        let interests = ready
            .wait_for(Option::is_some)
            .await
            .map_err(|_| AgentError::Interest("host input closed".into()))?;
        interests.as_ref().unwrap().register_input(input)
    }

    pub fn unregister(&self, id: Registration) -> canary_agent_runtime::Result<()> {
        self.0
            .borrow()
            .as_ref()
            .ok_or_else(|| AgentError::Interest("host input unavailable".into()))?
            .unregister(id)
    }
}

/// An application host driving independent agent threads and one endpoint.
/// All work is polled on the owning task. No worker is detached on drop.
pub struct AgentHost<R> {
    agent: Agent,
    role: R,
    endpoint: Arc<dyn AgentHostEndpoint>,
    observe: Observer,
    stop: CancellationToken,
    startup: Vec<HostAction>,
    active: HashSet<String>,
    tasks: HashMap<TaskId, String>,
    suspended: HashMap<String, (String, TaskId)>,
    work: FuturesUnordered<BoxFuture<'static, Completion>>,
    outbox: VecDeque<SendFuture>,
}

enum Completion {
    Turn {
        thread_id: String,
        task: Option<TaskId>,
        result: canary_agent_runtime::Result<TurnOutcome>,
    },
    Steering,
}

impl<R: AgentRole> AgentHost<R> {
    pub fn new(agent: Agent, role: R, endpoint: Arc<dyn AgentHostEndpoint>) -> Self {
        Self {
            agent,
            role,
            endpoint,
            observe: Arc::new(|thread_id, event| match event {
                HostObservation::ActionFailed(error) | HostObservation::Finished(Err(error)) => {
                    tracing::warn!(thread_id, %error, "host action failed");
                }
                _ => {}
            }),
            stop: CancellationToken::new(),
            startup: Vec::new(),
            active: HashSet::new(),
            tasks: HashMap::new(),
            suspended: HashMap::new(),
            work: FuturesUnordered::new(),
            outbox: VecDeque::new(),
        }
    }

    /// Prepare a local input thread. Call once per thread before run(), then
    /// clone the returned handle to add or remove sources while running.
    pub fn handle(&mut self, thread_id: impl Into<String>) -> AgentHostHandle {
        let (ready, receiver) = watch::channel(None);
        self.startup.push(HostAction::Run {
            thread_id: thread_id.into(),
            metadata: serde_json::Value::Null,
            configure: Box::new(move |interests| {
                let _ = ready.send(Some(interests));
                Ok(())
            }),
        });
        AgentHostHandle(receiver)
    }

    /// Register local work, including long-lived input interests, before receiving.
    pub fn with_startup_action(mut self, action: HostAction) -> Self {
        self.startup.push(action);
        self
    }

    /// Observe execution and steering results locally. Return promptly.
    pub fn with_observer(
        mut self,
        observe: impl Fn(&str, HostObservation) + Send + Sync + 'static,
    ) -> Self {
        self.observe = Arc::new(observe);
        self
    }

    pub fn shutdown_handle(&self) -> ShutdownHandle {
        ShutdownHandle(self.stop.clone())
    }

    pub async fn run(mut self) -> Result<()> {
        let result = self.drive().await;
        self.endpoint.close();
        // Keep polling aborted turns so the Agent can commit its terminal state.
        for thread_id in &self.active {
            let _ = self.agent.abort(thread_id);
        }
        while let Some(completion) = self.work.next().await {
            if let Completion::Turn {
                thread_id, result, ..
            } = completion
            {
                (self.observe)(&thread_id, HostObservation::Finished(result));
            }
        }
        result
    }

    async fn drive(&mut self) -> Result<()> {
        for action in std::mem::take(&mut self.startup) {
            if self.stop.is_cancelled() {
                return Ok(());
            }
            self.apply(action)?;
        }
        while !self.stop.is_cancelled() {
            tokio::select! {
                _ = self.stop.cancelled() => break,
                message = self.endpoint.receive() => {
                    let Some(message) = message? else { break };
                    for action in self.role.handle_message(message)? {
                        self.apply(action)?;
                    }
                }
                Some(completion) = self.work.next(), if !self.work.is_empty() => {
                    self.complete(completion)?;
                }
                sent = async { self.outbox.front_mut().unwrap().await }, if !self.outbox.is_empty() => {
                    self.outbox.pop_front();
                    match sent {
                        // Peer closure still permits draining already accepted
                        // inbound messages. Let receive() report EOF.
                        Err(ChannelError::Closed) => self.outbox.clear(),
                        result => result?,
                    }
                }
            }
        }
        Ok(())
    }

    // Poll only the first send to preserve ordering. Never await outbound
    // capacity inside a receive handler, even when both peers are sending.
    fn send(&mut self, message: AgentHostMessage) -> Result<()> {
        const MAX_PENDING_SENDS: usize = 256;
        message.validate()?;
        if self.outbox.len() >= MAX_PENDING_SENDS {
            return Err(HostError::OutboxFull);
        }
        let endpoint = self.endpoint.clone();
        self.outbox
            .push_back(async move { endpoint.send(message).await }.boxed());
        Ok(())
    }

    fn apply(&mut self, action: HostAction) -> Result<()> {
        use HostAction::*;
        match action {
            SendMessage(message) => self.send(message),
            StartTask {
                thread_id,
                conversation_id,
                delegation,
            } => {
                let key = TaskId {
                    conversation_id,
                    delegation_id: delegation.delegation_id,
                };
                if self.tasks.contains_key(&key) {
                    return Ok(());
                }
                if self.active.contains(&thread_id) || self.suspended.contains_key(&thread_id) {
                    return self.send(key.result(Outcome::Rejected("thread is busy".into())));
                }
                self.send(AgentHostMessage::new(
                    key.conversation_id.clone(),
                    DelegationAccepted {
                        delegation_id: key.delegation_id.clone(),
                    },
                ))?;
                self.tasks.insert(key.clone(), thread_id.clone());
                let input = delegation.task;
                self.start(thread_id, Some(key), move |agent, id, emit| async move {
                    agent
                        .run_turn(&id, input, serde_json::Value::Null, emit)
                        .await
                })
            }
            CancelTask {
                conversation_id,
                delegation_id,
            } => {
                let key = TaskId {
                    conversation_id,
                    delegation_id,
                };
                if let Some(thread_id) = self.tasks.get(&key) {
                    self.control(thread_id, || self.agent.abort(thread_id));
                }
                Ok(())
            }
            Abort { thread_id } => {
                self.control(&thread_id, || self.agent.abort(&thread_id));
                Ok(())
            }
            Steer { thread_id, text } => {
                if let Some(receipt) =
                    self.control(&thread_id, || self.agent.steer(&thread_id, text))
                {
                    let observe = self.observe.clone();
                    self.work.push(
                        async move {
                            let input_id = receipt.input_id.clone();
                            let event = match receipt.wait_recorded().await {
                                Ok(()) => HostObservation::SteeringRecorded { input_id },
                                Err(error) => HostObservation::ActionFailed(error),
                            };
                            observe(&thread_id, event);
                            Completion::Steering
                        }
                        .boxed(),
                    );
                }
                Ok(())
            }
            RunTurn {
                thread_id,
                input,
                metadata,
            } => self.start(thread_id, None, move |agent, id, emit| async move {
                agent.run_turn(&id, input, metadata, emit).await
            }),
            Run {
                thread_id,
                metadata,
                configure,
            } => self.start(thread_id, None, move |agent, id, emit| async move {
                agent.run(&id, metadata, configure, emit).await
            }),
            Recover { thread_id } => self.start(thread_id, None, |agent, id, emit| async move {
                agent.recover_turn(&id, emit).await
            }),
            Resume {
                thread_id,
                suspension_id,
                resolution,
            } => {
                // A stale response must not retire the current delegation.
                if let Some((expected, _)) = self.suspended.get(&thread_id) {
                    if expected != &suspension_id {
                        (self.observe)(
                            &thread_id,
                            HostObservation::ActionFailed(AgentError::TurnNotFound(suspension_id)),
                        );
                        return Ok(());
                    }
                }
                let task = self.suspended.remove(&thread_id).map(|(_, key)| key);
                self.start(thread_id, task, move |agent, id, emit| async move {
                    agent
                        .resume_suspended_turn(&id, &suspension_id, resolution, emit)
                        .await
                })
            }
        }
    }

    // A cloned Agent may also serve other hosts. Only control our own turns.
    fn control<T>(
        &self,
        id: &str,
        action: impl FnOnce() -> canary_agent_runtime::Result<T>,
    ) -> Option<T> {
        let result = if self.active.contains(id) {
            action()
        } else {
            Err(AgentError::TurnNotActive(id.into()))
        };
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                (self.observe)(id, HostObservation::ActionFailed(error));
                None
            }
        }
    }

    fn start<F>(
        &mut self,
        thread_id: String,
        task: Option<TaskId>,
        run: impl FnOnce(Agent, String, Box<dyn FnMut(TurnStreamEvent) + Send>) -> F,
    ) -> Result<()>
    where
        F: std::future::Future<Output = canary_agent_runtime::Result<TurnOutcome>> + Send + 'static,
    {
        if self.suspended.contains_key(&thread_id) || !self.active.insert(thread_id.clone()) {
            (self.observe)(
                &thread_id,
                HostObservation::ActionFailed(AgentError::TurnAlreadyActive(thread_id.clone())),
            );
            return Ok(());
        }
        let observe = self.observe.clone();
        let id = thread_id.clone();
        let emit = Box::new(move |event| observe(&id, HostObservation::Agent(event)));
        let turn = run(self.agent.clone(), thread_id.clone(), emit);
        let mut future = async move {
            Completion::Turn {
                thread_id,
                task,
                result: turn.await,
            }
        }
        .boxed();
        // The Agent reserves this thread on first poll. Do that before applying
        // subsequent actions so a following abort or steer cannot overtake start.
        if let Some(done) = future.as_mut().now_or_never() {
            self.complete(done)?;
        } else {
            self.work.push(future);
        }
        Ok(())
    }

    fn complete(&mut self, completion: Completion) -> Result<()> {
        let Completion::Turn {
            thread_id,
            task,
            result,
        } = completion
        else {
            return Ok(());
        };
        self.active.remove(&thread_id);
        if let Some(key) = task {
            let outcome = match &result {
                Ok(TurnOutcome::Suspended { .. }) => None,
                Ok(TurnOutcome::AssistantMessage { text }) => {
                    Some(Outcome::Completed(DelegationOutput {
                        text: text.clone(),
                        artifacts: Vec::new(),
                    }))
                }
                Ok(TurnOutcome::CompletedWithoutMessage) => {
                    Some(Outcome::Completed(DelegationOutput::default()))
                }
                Ok(TurnOutcome::Aborted { reason }) => Some(Outcome::Cancelled(reason.clone())),
                Ok(TurnOutcome::Failed { .. }) | Err(_) => {
                    Some(Outcome::Failed(DelegationFailure {
                        code: "execution_failed".into(),
                        message: "Delegated task failed".into(),
                    }))
                }
            };
            if let Some(outcome) = outcome {
                self.tasks.remove(&key);
                self.send(key.result(outcome))?;
            } else if let Ok(TurnOutcome::Suspended { suspension }) = &result {
                self.suspended
                    .insert(thread_id.clone(), (suspension.id.clone(), key));
            }
        }
        (self.observe)(&thread_id, HostObservation::Finished(result));
        Ok(())
    }
}
