use canary_agent_eval::{
    AgentActionEvent, AgentActionStatus, EnvironmentDecision, EnvironmentDecisionSink,
    EnvironmentDecisionTool, EvalError, RuntimeAgentPolicy,
};
use canary_agent_kernel::{Suspension, SuspensionKind, TokenUsage};
use canary_agent_runtime::{
    Agent, AgentConfig, AgentError, FunctionExecution, FunctionLimits, FunctionRecoveryPolicy,
    FunctionRegistry, FunctionSpec, LocalSessionCoordinator, ModelClient, ModelDescriptor,
    ModelFunctionCall, ModelRequest, ModelResponse, ModelStreamEvent, Result, SimpleFunction,
    model::ModelStreamHandler,
};
use canary_agent_store_json::JsonFileThreadStore;
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

struct ScriptedModel(Mutex<VecDeque<ModelResponse>>);

impl ModelClient for ScriptedModel {
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor {
            fqn: "test/eval".into(),
            settings: json!({}),
        }
    }

    fn stream_complete<'a>(
        &'a self,
        _: ModelRequest,
        on_event: &'a mut ModelStreamHandler<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<ModelResponse>> + Send + 'a>> {
        Box::pin(async move {
            on_event(ModelStreamEvent::TokenUsage {
                usage: TokenUsage {
                    input_tokens: 4,
                    output_tokens: 2,
                    total_tokens: 6,
                    ..TokenUsage::default()
                },
            });
            Ok(self
                .0
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted response"))
        })
    }
}

fn build_policy(
    dir: &tempfile::TempDir,
    registry: FunctionRegistry,
    responses: impl Into<VecDeque<ModelResponse>>,
) -> RuntimeAgentPolicy {
    RuntimeAgentPolicy::new(
        Arc::new(Agent::new(
            AgentConfig::default(),
            Arc::new(JsonFileThreadStore::open(dir.path()).unwrap()),
            Arc::new(ScriptedModel(Mutex::new(responses.into()))),
            registry,
            Arc::new(LocalSessionCoordinator::default()),
        )),
        "eval-policy",
    )
}

#[tokio::test]
async fn records_tool_lifecycle_and_total_usage_across_iterations() {
    let dir = tempfile::tempdir().unwrap();
    let sink = Arc::new(EnvironmentDecisionSink::default());
    let mut registry = FunctionRegistry::new();
    registry.register(EnvironmentDecisionTool::new(sink.clone()));
    let call = ModelFunctionCall {
        call_id: "decision-1".into(),
        name: "environment_decision".into(),
        arguments: json!({"kind": "retry", "reason": "missing citation"}),
    };
    let policy = build_policy(
        &dir,
        registry,
        [
            ModelResponse::Assistant {
                continuation: None,
                text: Some("Checking the evidence.".into()),
                function_calls: vec![call.clone()],
            },
            ModelResponse::AssistantMessage {
                text: "Decision submitted.".into(),
            },
        ],
    );
    let action = policy
        .act_text("Evaluate the answer.".into(), json!({}))
        .await
        .unwrap();

    assert_eq!(action.status, AgentActionStatus::Completed);
    assert_eq!(action.assistant_text, "Decision submitted.");
    assert_eq!(
        action.events,
        vec![
            AgentActionEvent::AssistantText {
                text: "Checking the evidence.".into()
            },
            AgentActionEvent::FunctionCallsRequested {
                calls: json!([call])
            },
            AgentActionEvent::FunctionStarted {
                call_id: call.call_id.clone(),
                name: call.name.clone()
            },
            AgentActionEvent::FunctionCompleted {
                call_id: call.call_id,
                name: call.name
            },
            AgentActionEvent::AssistantText {
                text: "Decision submitted.".into()
            },
            AgentActionEvent::TokenUsage {
                usage: json!({"input_tokens": 8, "cached_input_tokens": 0, "output_tokens": 4, "total_tokens": 12}),
            },
        ],
    );
    assert_eq!(
        sink.take(),
        Some(EnvironmentDecision::Retry {
            reason: "missing citation".into()
        })
    );
}

#[tokio::test]
async fn suspension_remains_pending_without_aborting_the_turn() {
    let dir = tempfile::tempdir().unwrap();
    let mut registry = FunctionRegistry::new();
    registry.register(SimpleFunction::new(
        FunctionSpec {
            name: "require_approval".into(),
            description: "Request approval.".into(),
            parameters: json!({"type": "object"}),
        },
        json!({"type": "object"}),
        FunctionLimits {
            time_budget: Duration::from_secs(1),
            max_output_bytes: 1024,
        },
        FunctionRecoveryPolicy::Idempotent,
        |_, _| async {
            Ok(FunctionExecution::SuspendedBeforeExecution {
                suspension: Suspension {
                    id: "approval-1".into(),
                    kind: SuspensionKind::HumanApproval,
                    payload: json!({}),
                },
            })
        },
    ));
    let policy = build_policy(
        &dir,
        registry,
        [ModelResponse::FunctionCalls {
            calls: vec![ModelFunctionCall {
                call_id: "approval-call".into(),
                name: "require_approval".into(),
                arguments: json!({}),
            }],
        }],
    );
    let action = policy.act_text("Start.".into(), json!({})).await.unwrap();
    assert_eq!(action.status, AgentActionStatus::Suspended);
    assert!(matches!(
        policy.act_text("Start again.".into(), json!({})).await,
        Err(EvalError::Agent(AgentError::SuspendedTurn { .. }))
    ));
}
