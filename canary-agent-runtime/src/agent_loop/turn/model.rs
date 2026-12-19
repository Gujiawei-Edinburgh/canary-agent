use super::{Event, TurnExecutor};
use crate::{AgentError, ModelEvent};
use crate::{
    MetricStatus, ModelResponse, ModelStreamEvent, Result, RuntimeMetric, TurnModelEvent,
    TurnStreamEvent,
};
use canary_agent_kernel::{Thread, ThreadProjection};
use std::time::Instant;

impl TurnExecutor<'_, '_> {
    /// Preserve the distinction between an infrastructure error, cancellation,
    /// and a model response (including a provider error).
    pub(super) async fn request(
        &mut self,
        thread: &mut Thread,
    ) -> Result<Option<Result<ModelResponse>>> {
        let agent = self.agent;
        let thread_id = &self.active.thread_id;
        let id = self.iteration;
        let submission = if std::mem::take(&mut self.autonomous) {
            Ok(())
        } else {
            let cache = agent.store.load_context_cache(thread_id).await?;
            let request = agent
                .model_request_from_projection(
                    thread_id,
                    &thread.revision,
                    ThreadProjection::from_thread(thread),
                    cache.as_ref(),
                )
                .await?;
            self.active.core.generate(id, request)
        };
        self.iteration = self.iteration.saturating_add(1);
        self.activation.iterations += 1;
        let model_started = Instant::now();
        let mut first_token_recorded = false;
        let mut first_output = None;
        let mut last_output = None;
        let mut request_output_tokens = 0;
        (self.on_event)(TurnStreamEvent::Model(TurnModelEvent::RequestStarted {
            iteration: id,
        }));
        let response = if let Err(error) = submission {
            Some(Err(error))
        } else {
            loop {
                let event = match self.next_event(super::WaitFor::Runtime).await {
                    Event::Abort => {
                        self.record_abort(thread)?;
                        break None;
                    }
                    Event::Disconnected(error) => break Some(Err(error)),
                    Event::Model(ModelEvent::Completed {
                        id: current,
                        response,
                    }) if current == id => break Some(Ok(response)),
                    Event::Model(ModelEvent::Stream { id: current, event }) if current == id => {
                        event
                    }
                    _ => {
                        break Some(Err(AgentError::Model(
                            "unexpected model response ID".into(),
                        )))
                    }
                };
                match event {
                    ModelStreamEvent::OutputProgress => {
                        let now = Instant::now();
                        first_output.get_or_insert(now);
                        if let Some(previous) = last_output {
                            agent.record_metric(RuntimeMetric::ModelInterChunkLatency {
                                duration: now.duration_since(previous),
                            });
                        }
                        last_output = Some(now);
                        if !first_token_recorded {
                            first_token_recorded = true;
                            agent.record_metric(RuntimeMetric::TimeToFirstToken {
                                duration: now.duration_since(model_started),
                            });
                        }
                    }
                    ModelStreamEvent::AssistantDelta { text } => {
                        (self.on_event)(TurnStreamEvent::Model(TurnModelEvent::AssistantDelta {
                            text,
                        }));
                    }
                    ModelStreamEvent::TokenUsage { usage } => {
                        request_output_tokens = usage.output_tokens;
                        self.stats.token_usage.add_assign(usage);
                        self.stats.pending_token_usage.add_assign(usage);
                    }
                }
            }
        };
        agent.record_metric(RuntimeMetric::ModelRequestFinished {
            status: match &response {
                None => MetricStatus::Aborted,
                Some(Ok(_)) => MetricStatus::Completed,
                Some(Err(_)) => MetricStatus::Failed,
            },
            duration: model_started.elapsed(),
        });
        if matches!(&response, Some(Ok(_))) && request_output_tokens > 0 {
            if let (Some(first), Some(last)) = (first_output, last_output) {
                let streaming_duration = last.duration_since(first);
                if !streaming_duration.is_zero() {
                    agent.record_metric(RuntimeMetric::ModelStreamingThroughput {
                        output_tokens: request_output_tokens,
                        streaming_duration,
                    });
                }
            }
        }

        Ok(response)
    }
}
