//! Shared scheduling for a single active turn.
//! Only the agent owns the session lease and finalizes the turn.

mod functions;
mod model;
use super::{
    external_fact, user_text_fact, ActiveTurnGuard, Agent, AgentError, Event, Result, SessionLease,
    Thread, TraceEventKind, TurnEventHandler, TurnId, TurnItem, TurnItemKind, TurnItemSource,
    TurnModelEvent, TurnOutcome, TurnStateEvent, TurnStats, TurnStatus, TurnStreamEvent, WaitFor,
};
use crate::model::ModelResponse;
use crate::{AgentEvent, ModelEvent, ModelSessionContext};
use canary_agent_kernel::MediaKind;

/// Limits reset when an idle turn wakes. The iteration number and token totals
/// span the entire turn, including all of its activations.
#[derive(Default)]
struct Activation {
    iterations: usize,
    function_calls: usize,
}

pub(super) struct TurnExecutor<'a, 'exec> {
    agent: &'exec Agent,
    active: &'a mut ActiveTurnGuard<'exec>,
    lease: &'a SessionLease,
    turn_id: &'a TurnId,
    on_event: &'a mut TurnEventHandler<'a>,
    trace_sequence: &'a mut u64,
    stats: &'a mut TurnStats,
    autonomous: bool,
    driver_failure: Option<AgentError>,
    iteration: usize,
    activation: Activation,
}

impl<'a, 'exec> TurnExecutor<'a, 'exec> {
    pub(super) fn new(
        agent: &'exec Agent,
        active: &'a mut ActiveTurnGuard<'exec>,
        lease: &'a SessionLease,
        turn_id: &'a TurnId,
        on_event: &'a mut TurnEventHandler<'a>,
        trace_sequence: &'a mut u64,
        stats: &'a mut TurnStats,
    ) -> Self {
        active.core.start_model(ModelSessionContext {
            thread_id: active.thread_id.clone(),
            turn_id: turn_id.clone(),
        });
        let input = active.input.clone();
        active
            .core
            .steering_on(async move { input.wait_pending().await });
        Self {
            agent,
            active,
            lease,
            turn_id,
            on_event,
            trace_sequence,
            stats,
            autonomous: false,
            driver_failure: None,
            iteration: 0,
            activation: Activation::default(),
        }
    }

    fn trace(&mut self, kind: TraceEventKind) {
        self.agent.record_trace(
            self.trace_sequence,
            &self.active.thread_id,
            self.turn_id,
            kind,
        );
    }

    fn fail(&self, thread: &mut Thread, error: String) -> Result<TurnOutcome> {
        self.agent.fail_turn(thread, self.turn_id, error.clone())?;
        Ok(TurnOutcome::Failed { error })
    }

    fn aborted() -> TurnOutcome {
        TurnOutcome::Aborted {
            reason: "turn aborted by caller".into(),
        }
    }

    pub(super) async fn run(
        mut self,
        mut thread: Thread,
        first_frame: Option<(MediaKind, Vec<u8>)>,
    ) -> Result<(Thread, TurnOutcome)> {
        if let Some((modality, bytes)) = first_frame {
            // Open the session without requesting a response to an incomplete
            // utterance. The first generation still uses ID zero.
            if let Err(error) = self.active.core.media(modality, bytes) {
                let outcome = self.fail(&mut thread, error.to_string())?;
                return Ok((thread, outcome));
            }
            let terminal;
            (thread, terminal) = self.wait_for_input(thread).await?;
            if let Some(outcome) = terminal {
                return Ok((thread, outcome));
            }
        }
        let limits = self.agent.config.turn_execution_limits;
        let outcome = loop {
            if self.active.signal.is_cancelled() {
                self.record_abort(&mut thread)?;
                break Self::aborted();
            }
            if let Some(error) = self.driver_failure.take() {
                break self.fail(&mut thread, error.to_string())?;
            }
            if self.activation.iterations >= limits.max_model_iterations {
                let error = AgentError::MaxIterations(limits.max_model_iterations).to_string();
                tracing::warn!(error, "turn exceeded max iterations");
                break self.fail(&mut thread, error)?;
            }

            // This is the only admission boundary, including after a tool batch.
            if !self.autonomous {
                self.agent
                    .record_steering_inputs(
                        &self.active.input,
                        &mut thread,
                        self.turn_id,
                        self.lease,
                        self.trace_sequence,
                    )
                    .await?;
            }
            let response = match self.request(&mut thread).await? {
                None => break Self::aborted(),
                Some(Err(error)) => {
                    let error = error.to_string();
                    tracing::error!(error, "turn failed during model request");
                    break self.fail(&mut thread, error)?;
                }
                Some(Ok(response)) => response,
            };
            let (continuation, text, function_calls) = match response {
                ModelResponse::Assistant {
                    continuation,
                    text,
                    function_calls,
                } => (continuation, text, function_calls),
                ModelResponse::AssistantMessage { text } => (None, Some(text), Vec::new()),
                ModelResponse::FunctionCalls { calls } => (None, None, calls),
            };
            let empty = text.as_ref().is_none_or(String::is_empty) && function_calls.is_empty();
            if empty && !self.agent.config.allow_empty_response {
                let error = "model returned neither assistant text nor function calls".to_string();
                tracing::error!(error, "empty model response");
                break self.fail(&mut thread, error)?;
            }

            (self.on_event)(TurnStreamEvent::Model(TurnModelEvent::AssistantResponse {
                text: text.clone(),
                function_calls: function_calls.clone(),
            }));
            Agent::push_turn_items(
                &mut thread,
                self.turn_id,
                vec![TurnItem::new(
                    TurnItemSource::Model,
                    TurnItemKind::ModelResponse {
                        continuation,
                        text: text.clone(),
                        function_calls: function_calls.clone(),
                    },
                )],
            )?;
            let trace = TraceEventKind::ModelResponse {
                text: text.clone(),
                function_calls: function_calls.clone(),
            };
            if !function_calls.is_empty() {
                (self.on_event)(TurnStreamEvent::State(
                    TurnStateEvent::FunctionCallsRequested {
                        calls: function_calls.clone(),
                    },
                ));
                thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
                self.trace(trace);
                let terminal;
                (thread, terminal) = self.execute_batch(thread, &function_calls).await?;
                if let Some(outcome) = terminal {
                    break outcome;
                }
                continue;
            }

            let complete = !self.active.core.has_inputs() && self.active.input.seal_if_empty()?;
            if complete {
                Agent::set_turn_status(&mut thread, self.turn_id, TurnStatus::Completed)?;
            }
            if self.active.core.has_inputs() {
                Agent::apply_turn_token_usage(
                    &mut thread,
                    std::mem::take(&mut self.stats.pending_token_usage),
                );
            }
            thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
            self.trace(trace);
            if complete {
                break if empty {
                    TurnOutcome::CompletedWithoutMessage
                } else {
                    TurnOutcome::AssistantMessage {
                        text: text.unwrap_or_default(),
                    }
                };
            }

            // Check after committing the response. Steering queued during the
            // request continues this activation without resetting its limits.
            if self.active.core.has_inputs() && !self.active.input.has_pending()? {
                let terminal;
                (thread, terminal) = self.wait_for_input(thread).await?;
                if let Some(outcome) = terminal {
                    break outcome;
                }
                self.activation = Activation::default();
            }
        };
        Ok((thread, outcome))
    }

    async fn wait_for_input(
        &mut self,
        mut thread: Thread,
    ) -> Result<(Thread, Option<TurnOutcome>)> {
        (self.on_event)(TurnStreamEvent::State(TurnStateEvent::WaitingForInput));
        let terminal = match self.next_event(WaitFor::Input).await {
            Event::Abort => {
                self.record_abort(&mut thread)?;
                Some(Self::aborted())
            }
            Event::Disconnected(error) | Event::Input(Err(error)) | Event::Steering(Err(error)) => {
                Some(self.fail(&mut thread, error.to_string())?)
            }
            Event::InputsClosed => {
                self.active.input.close("event source closed");
                Agent::set_turn_status(&mut thread, self.turn_id, TurnStatus::Completed)?;
                Some(TurnOutcome::CompletedWithoutMessage)
            }
            Event::Steering(Ok(())) => {
                let input = self.active.input.clone();
                self.active
                    .core
                    .steering_on(async move { input.wait_pending().await });
                None
            }
            Event::Model(ModelEvent::Started { id }) if id == self.iteration => {
                self.autonomous = true;
                None
            }
            Event::Input(Ok(event)) => {
                let (item, trace) = match event {
                    AgentEvent::User { text } => user_text_fact(text),
                    AgentEvent::External {
                        source,
                        name,
                        payload,
                    } => external_fact(source, name, payload),
                };
                Agent::push_turn_items(&mut thread, self.turn_id, vec![item])?;
                thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
                self.trace(trace);
                None
            }
            _ => Some(self.fail(&mut thread, "unexpected completion while idle".into())?),
        };
        Ok((thread, terminal))
    }

    pub(super) async fn next_event(&mut self, scope: WaitFor) -> Event {
        loop {
            let result = match self.active.core.wait(scope).await {
                Event::Media(modality, frame) => self.active.core.media(modality, frame),
                // During inference or a tool call, record text at the
                // next safe iteration boundary just like a refinement.
                Event::Input(Ok(AgentEvent::User { text }))
                    if matches!(scope, WaitFor::Runtime) =>
                {
                    self.active.input.enqueue(text).map(drop)
                }
                Event::Model(ModelEvent::Output(output)) => {
                    (self.on_event)(TurnStreamEvent::Model(TurnModelEvent::SessionOutput(
                        output,
                    )));
                    continue;
                }
                event => return event,
            };
            if let Err(error) = result {
                (self.on_event)(TurnStreamEvent::State(TurnStateEvent::InputRejected {
                    reason: error.to_string(),
                }));
            }
        }
    }

    pub(super) fn record_abort(&self, thread: &mut Thread) -> Result<()> {
        self.agent
            .abort_turn(thread, self.turn_id, "turn aborted by caller".into())
    }
}
