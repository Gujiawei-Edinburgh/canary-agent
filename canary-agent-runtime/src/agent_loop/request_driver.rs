//! Request/response scheduling for a single active turn.
//! Only the agent owns the session lease and finalizes the turn.

mod functions;
mod model;

use super::{
    event_fact, wait_for_work, ActiveTurnGuard, Agent, AgentError, AgentEventSource, Result,
    SessionLease, Thread, TraceEventKind, TurnAbortSignal, TurnEventHandler, TurnId, TurnItem,
    TurnItemKind, TurnItemSource, TurnModelEvent, TurnOutcome, TurnStateEvent, TurnStats,
    TurnStatus, TurnStreamEvent, TurnWake,
};
use crate::model::ModelResponse;

/// Limits reset when an idle turn wakes. The iteration number and token totals
/// span the entire turn, including all of its activations.
#[derive(Default)]
struct Activation {
    iterations: usize,
    function_calls: usize,
}

pub(super) struct RequestDriver<'a> {
    agent: &'a Agent,
    active: &'a ActiveTurnGuard,
    lease: &'a SessionLease,
    turn_id: &'a TurnId,
    on_event: &'a mut TurnEventHandler<'a>,
    trace_sequence: &'a mut u64,
    stats: &'a mut TurnStats,
    abort: TurnAbortSignal,
    iteration: usize,
    activation: Activation,
}

impl<'a> RequestDriver<'a> {
    pub(super) fn new(
        agent: &'a Agent,
        active: &'a ActiveTurnGuard,
        lease: &'a SessionLease,
        turn_id: &'a TurnId,
        on_event: &'a mut TurnEventHandler<'a>,
        trace_sequence: &'a mut u64,
        stats: &'a mut TurnStats,
    ) -> Self {
        Self {
            agent,
            active,
            lease,
            turn_id,
            on_event,
            trace_sequence,
            stats,
            abort: active.signal.clone(),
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
        mut source: Option<&mut dyn AgentEventSource>,
    ) -> Result<(Thread, TurnOutcome)> {
        let limits = self.agent.config.turn_execution_limits;
        let outcome = loop {
            if self.abort.is_cancelled() {
                self.agent.abort_turn(
                    &mut thread,
                    self.turn_id,
                    "turn aborted by caller".into(),
                )?;
                break Self::aborted();
            }
            if self.activation.iterations >= limits.max_model_iterations {
                let error = AgentError::MaxIterations(limits.max_model_iterations).to_string();
                tracing::warn!(error, "turn exceeded max iterations");
                break self.fail(&mut thread, error)?;
            }

            // This is the only admission boundary, including after a tool batch.
            self.agent
                .record_steering_inputs(
                    &self.active.input,
                    &mut thread,
                    self.turn_id,
                    self.lease,
                    self.trace_sequence,
                )
                .await?;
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

            let complete = source.is_none() && self.active.input.seal_if_empty()?;
            if complete {
                Agent::set_turn_status(&mut thread, self.turn_id, TurnStatus::Completed)?;
            }
            if source.is_some() {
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
            if let Some(source) = source.as_deref_mut() {
                if !self.active.input.has_pending()? {
                    let terminal;
                    (thread, terminal) = self.wait_for_input(thread, source).await?;
                    if let Some(outcome) = terminal {
                        break outcome;
                    }
                    self.activation = Activation::default();
                }
            }
        };
        Ok((thread, outcome))
    }

    async fn wait_for_input(
        &mut self,
        mut thread: Thread,
        source: &mut dyn AgentEventSource,
    ) -> Result<(Thread, Option<TurnOutcome>)> {
        (self.on_event)(TurnStreamEvent::State(TurnStateEvent::WaitingForInput));
        let wake = self
            .agent
            .await_step_or_abort(
                wait_for_work(source, &self.active.input),
                &mut self.abort,
                &mut thread,
                &self.active.thread_id,
                self.turn_id,
                "event readiness",
            )
            .await?;
        let terminal = match wake {
            None => Some(Self::aborted()),
            Some(Err(error)) => Some(self.fail(&mut thread, error.to_string())?),
            Some(Ok(TurnWake::SourceClosed)) => {
                self.active.input.close("event source closed");
                Agent::set_turn_status(&mut thread, self.turn_id, TurnStatus::Completed)?;
                Some(TurnOutcome::CompletedWithoutMessage)
            }
            Some(Ok(TurnWake::Steering)) => None,
            Some(Ok(TurnWake::Event(event))) => {
                let (item, trace) = event_fact(event);
                Agent::push_turn_items(&mut thread, self.turn_id, vec![item])?;
                thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
                self.trace(trace);
                None
            }
        };
        Ok((thread, terminal))
    }
}
