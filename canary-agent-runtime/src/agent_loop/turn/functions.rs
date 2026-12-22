use super::{Agent, Event, TurnExecutor};
use crate::{
    AgentError, FunctionCallHookContext, FunctionCallHookResult, FunctionCallOutcome,
    FunctionCallSkipReason, FunctionContext, FunctionExecution, ModelFunctionCall, Result,
    RuntimeMetric, TraceEventKind, TurnOutcome, TurnStateEvent, TurnStreamEvent,
};
use canary_agent_kernel::{
    Thread, ThreadProjection, ToolResult, TurnItem, TurnItemKind, TurnItemSource, TurnStatus,
};
use std::time::Instant;

const SUSPENDED: &str = "function not executed because a previous function suspended the turn";

fn output_item(call: &ModelFunctionCall, result: ToolResult) -> TurnItem {
    TurnItem::new(
        TurnItemSource::Tool,
        TurnItemKind::ToolOutput {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            result,
        },
    )
}

impl TurnExecutor<'_, '_> {
    pub(super) async fn execute_batch(
        &mut self,
        mut thread: Thread,
        calls: &[ModelFunctionCall],
    ) -> Result<(Thread, Option<TurnOutcome>)> {
        let limit = self.agent.config.turn_execution_limits.max_function_calls;
        let admitted = calls
            .len()
            .min(limit.saturating_sub(self.activation.function_calls));
        self.activation.function_calls += admitted;
        self.stats.function_calls = self.stats.function_calls.saturating_add(admitted);

        for (index, call) in calls[..admitted].iter().enumerate() {
            let terminal;
            (thread, terminal) = self.execute_call(thread, call, &calls[index + 1..]).await?;
            if terminal.is_some() {
                return Ok((thread, terminal));
            }
        }
        let skipped = &calls[admitted..];
        if skipped.is_empty() {
            return Ok((thread, None));
        }

        let error = AgentError::MaxFunctionCalls(limit).to_string();
        let reason = format!("function call not executed because {error}");
        let mut items = Vec::new();
        self.skip_calls(
            skipped,
            FunctionCallSkipReason::MaxCallsPerTurn,
            &reason,
            &mut items,
        );
        Agent::push_turn_items(&mut thread, self.turn_id, items)?;
        let outcome = self.fail(&mut thread, error.clone())?;
        thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
        for call in skipped {
            self.trace_output(
                call,
                ToolResult::Error {
                    error: reason.clone(),
                },
            );
            self.report_skipped(call, &reason);
        }
        tracing::warn!(error, "turn exceeded max function calls");
        Ok((thread, Some(outcome)))
    }

    async fn execute_call(
        &mut self,
        mut thread: Thread,
        call: &ModelFunctionCall,
        remaining: &[ModelFunctionCall],
    ) -> Result<(Thread, Option<TurnOutcome>)> {
        let call_id = call.call_id.clone();
        let name = call.name.clone();
        (self.on_event)(TurnStreamEvent::State(TurnStateEvent::FunctionStarted {
            call_id: call_id.clone(),
            name: name.clone(),
        }));
        self.trace(TraceEventKind::FunctionCall {
            call_id: call_id.clone(),
            name: name.clone(),
            arguments: call.arguments.clone(),
        });
        let mut hook_context = FunctionCallHookContext {
            thread_id: thread.id.clone(),
            turn_id: self.turn_id.clone(),
            call_id: call_id.clone(),
            name: name.clone(),
            arguments: call.arguments.clone(),
            projection: ThreadProjection::from_thread(&thread),
        };
        let (entered_hooks, pre_hook_result) = self
            .agent
            .run_before_function_call_hooks(&hook_context, self.on_event)
            .await;
        let started = Instant::now();
        let execution = match pre_hook_result {
            Ok(()) => {
                // Commit the attempt before executing any external side effect.
                Agent::push_turn_items(
                    &mut thread,
                    self.turn_id,
                    vec![TurnItem::new(
                        TurnItemSource::Runtime,
                        TurnItemKind::FunctionCallStarted {
                            call_id: call_id.clone(),
                            name: name.clone(),
                            attempt: 1,
                        },
                    )],
                )?;
                thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
                hook_context.projection = ThreadProjection::from_thread(&thread);
                let context = FunctionContext {
                    thread_id: thread.id.clone(),
                    metadata: thread.metadata.clone(),
                    turn_id: self.turn_id.clone(),
                    call_id: call_id.clone(),
                    projection: hook_context.projection.clone(),
                    abort_signal: self.active.signal.clone(),
                };
                let registry = &self.agent.function_registry;
                let function = call.name.clone();
                let args = call.arguments.clone();
                self.active.core.register_function(async move {
                    registry.call(&function, args, context).await
                });
                loop {
                    match self.next_event(super::WaitFor::Runtime).await {
                        Event::Function(result) => break Some(result),
                        Event::Abort => {
                            self.record_abort(&mut thread)?;
                            break None;
                        }
                        // A transport failure must not discard the result of
                        // an already admitted external action.
                        Event::Disconnected(error) => self.driver_failure = Some(error),
                        Event::Input(_)
                        | Event::UserInput(_)
                        | Event::InputsClosed
                        | Event::Steering(_) => {
                            unreachable!(
                                "user input handled by next_event, other input waits until idle"
                            )
                        }
                        Event::Model(_) => {
                            self.driver_failure = Some(AgentError::Model(
                                "unexpected generation during tool execution".into(),
                            ));
                        }
                    }
                }
            }
            Err(error) => Some(Err(error)),
        };

        self.agent
            .record_metric(RuntimeMetric::FunctionCallFinished {
                name: name.clone(),
                outcome: match &execution {
                    None => FunctionCallOutcome::Aborted,
                    Some(Ok(FunctionExecution::Completed { .. })) => FunctionCallOutcome::Completed,
                    Some(Ok(
                        FunctionExecution::SuspendedBeforeExecution { .. }
                        | FunctionExecution::SuspendedAfterExecution { .. },
                    )) => FunctionCallOutcome::Suspended,
                    Some(Err(_)) => FunctionCallOutcome::Failed,
                },
                duration: started.elapsed(),
            });

        let Some(execution) = execution else {
            for skipped in remaining {
                self.agent
                    .record_metric(RuntimeMetric::FunctionCallSkipped {
                        name: skipped.name.clone(),
                        reason: FunctionCallSkipReason::TurnAborted,
                    });
            }
            Agent::append_aborted_function_outputs(
                &mut thread,
                self.turn_id,
                std::iter::once(call).chain(remaining),
            )?;
            return Ok((thread, Some(Self::aborted())));
        };

        let (result, suspension) = match execution {
            Ok(FunctionExecution::Completed { output }) => (Some(Ok(output)), None),
            Ok(FunctionExecution::SuspendedBeforeExecution { suspension }) => {
                (None, Some(suspension))
            }
            Ok(FunctionExecution::SuspendedAfterExecution { suspension, output }) => {
                (Some(Ok(output)), Some(suspension))
            }
            Err(error) => (Some(Err(error.to_string())), None),
        };
        thread = self
            .record_execution(
                thread,
                call,
                remaining,
                result.as_ref(),
                suspension.as_ref(),
            )
            .await?;
        // A suspension before execution leaves the call open without post hooks.
        if let Some(result) = result {
            let (hook, event) = match result {
                Ok(output) => {
                    let hook = match &suspension {
                        Some(suspension) => FunctionCallHookResult::Suspended {
                            suspension: suspension.clone(),
                            output,
                        },
                        None => FunctionCallHookResult::Completed { output },
                    };
                    (hook, TurnStateEvent::FunctionCompleted { call_id, name })
                }
                Err(error) => (
                    FunctionCallHookResult::Failed {
                        error: error.clone(),
                    },
                    TurnStateEvent::FunctionFailed {
                        call_id,
                        name,
                        error,
                    },
                ),
            };
            hook_context.projection = ThreadProjection::from_thread(&thread);
            self.agent
                .run_after_function_call_hooks(&entered_hooks, &hook_context, hook, self.on_event)
                .await;
            (self.on_event)(TurnStreamEvent::State(event));
        }
        if let Some(suspension) = suspension {
            (self.on_event)(TurnStreamEvent::State(TurnStateEvent::Suspended {
                suspension: suspension.clone(),
            }));
            for skipped in remaining {
                self.report_skipped(skipped, SUSPENDED);
            }
            return Ok((thread, Some(TurnOutcome::Suspended { suspension })));
        }
        Ok((thread, None))
    }

    async fn record_execution(
        &mut self,
        mut thread: Thread,
        call: &ModelFunctionCall,
        remaining: &[ModelFunctionCall],
        result: Option<&std::result::Result<serde_json::Value, String>>,
        suspension: Option<&canary_agent_kernel::Suspension>,
    ) -> Result<Thread> {
        let result = result.map(|value| match value {
            Ok(output) => ToolResult::Success {
                output: output.clone(),
            },
            Err(error) => ToolResult::Error {
                error: error.clone(),
            },
        });
        let mut items = Vec::new();
        if let Some(result) = &result {
            items.push(output_item(call, result.clone()));
        }
        if let Some(suspension) = suspension {
            items.push(TurnItem::new(
                TurnItemSource::Runtime,
                TurnItemKind::SuspensionCreated {
                    suspension: suspension.clone(),
                },
            ));
            self.skip_calls(
                remaining,
                FunctionCallSkipReason::PreviousFunctionSuspended,
                SUSPENDED,
                &mut items,
            );
        }
        Agent::push_turn_items(&mut thread, self.turn_id, items)?;
        if suspension.is_some() {
            Agent::set_turn_status(&mut thread, self.turn_id, TurnStatus::Suspended)?;
        }
        thread = self.agent.commit_thread(thread, self.lease.fence()).await?;
        if let Some(suspension) = suspension {
            self.trace(TraceEventKind::SuspensionCreated {
                suspension: suspension.clone(),
            });
        }
        if let Some(result) = result {
            self.trace_output(call, result);
        }
        if suspension.is_some() {
            for skipped in remaining {
                self.trace_output(
                    skipped,
                    ToolResult::Error {
                        error: SUSPENDED.into(),
                    },
                );
            }
        }
        Ok(thread)
    }

    fn trace_output(&mut self, call: &ModelFunctionCall, result: ToolResult) {
        self.trace(TraceEventKind::ToolOutput {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            result,
        });
    }

    fn skip_calls(
        &self,
        calls: &[ModelFunctionCall],
        reason: FunctionCallSkipReason,
        error: &str,
        items: &mut Vec<TurnItem>,
    ) {
        for call in calls {
            self.agent
                .record_metric(RuntimeMetric::FunctionCallSkipped {
                    name: call.name.clone(),
                    reason,
                });
            items.push(output_item(
                call,
                ToolResult::Error {
                    error: error.into(),
                },
            ));
        }
    }

    fn report_skipped(&mut self, call: &ModelFunctionCall, error: &str) {
        (self.on_event)(TurnStreamEvent::State(TurnStateEvent::FunctionFailed {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            error: error.into(),
        }));
    }
}
