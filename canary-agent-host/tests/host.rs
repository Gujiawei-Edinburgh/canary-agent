use canary_agent_host::{AgentHost, AgentRole, HostAction, HostEvent};
use canary_agent_host_channel::{
    agent_host_message::Body, delegation_result::Outcome, AgentHostChannel, AgentHostMessage,
    CancelDelegation, Delegation, InProcAgentHostChannel, Notification, Transcript,
};
use canary_agent_kernel::{ChatMessage, Suspension, SuspensionKind, TurnStatus};
use canary_agent_runtime::{
    model::ModelStreamHandler, Agent, AgentConfig, AgentEvent, FunctionRegistry,
    LocalSessionCoordinator, ModelClient, ModelDescriptor, ModelRequest, ModelResponse,
    ThreadStore, TurnOutcome,
};
use canary_agent_store_json::JsonFileThreadStore;
use serde_json::Value;
use std::{collections::HashMap, future::Future, pin::Pin, sync::Arc, time::Duration};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};

const WAIT: Duration = Duration::from_secs(5);

// This policy is entirely local to the test application. No Agent or endpoint
// is needed to exercise its per-conversation transcript buffers.
#[derive(Default)]
struct TestRole(HashMap<String, Vec<String>>);

impl AgentRole for TestRole {
    fn handle_message(
        &mut self,
        message: AgentHostMessage,
    ) -> canary_agent_host::Result<Vec<HostAction>> {
        let conversation_id = message.conversation_id;
        let thread_id = format!("local-{conversation_id}");
        Ok(match message.body.unwrap() {
            Body::Delegation(delegation) => vec![HostAction::StartTask {
                conversation_id,
                delegation,
                thread_id,
            }],
            Body::CancelDelegation(cancel) => vec![HostAction::CancelTask {
                conversation_id,
                delegation_id: cancel.delegation_id,
            }],
            Body::InteractionResponse(reply) if reply.delegation_id == "job" => match reply.reply {
                Some(canary_agent_host_channel::interaction_response::Reply::Answer(text)) => {
                    vec![HostAction::Resume {
                        thread_id,
                        suspension_id: reply.interaction_id,
                        resolution: canary_agent_runtime::SuspensionResolution::UserInput { text },
                    }]
                }
                _ => vec![],
            },
            Body::Transcript(update) if update.finalized => {
                let buffer = self.0.entry(conversation_id.clone()).or_default();
                buffer.push(update.text);
                if buffer.len() < 2 {
                    return Ok(vec![]);
                }
                let text = std::mem::take(buffer).join(" ");
                vec![
                    HostAction::Steer { thread_id, text },
                    HostAction::SendMessage(AgentHostMessage::new(
                        conversation_id,
                        Notification {
                            text: "batch submitted".into(),
                        },
                    )),
                ]
            }
            _ => vec![],
        })
    }
}

fn transcript(id: &str, text: &str) -> AgentHostMessage {
    AgentHostMessage::new(
        id,
        Transcript {
            text: text.into(),
            finalized: true,
        },
    )
}

fn task(id: &str) -> AgentHostMessage {
    AgentHostMessage::new(
        id,
        Delegation {
            delegation_id: "job".into(),
            task: format!("task {id}"),
        },
    )
}

#[test]
fn role_can_buffer_and_route_without_a_runtime() {
    let mut role = TestRole::default();
    for id in ["a", "b"] {
        assert!(role.handle_message(transcript(id, id)).unwrap().is_empty());
    }
    let actions = role.handle_message(transcript("a", "second")).unwrap();
    assert!(
        matches!(&actions[0], HostAction::Steer {thread_id, text} if thread_id == "local-a" && text == "a second")
    );
}

struct Request(ModelRequest, oneshot::Sender<ModelResponse>);
struct Model(mpsc::UnboundedSender<Request>);

impl ModelClient for Model {
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor {
            fqn: "test/controlled".into(),
            settings: Value::Null,
        }
    }
    fn stream_complete<'a>(
        &'a self,
        context: ModelRequest,
        _: &'a mut ModelStreamHandler<'a>,
    ) -> Pin<Box<dyn Future<Output = canary_agent_runtime::Result<ModelResponse>> + Send + 'a>>
    {
        Box::pin(async move {
            let (reply, result) = oneshot::channel();
            self.0.send(Request(context, reply)).unwrap();
            Ok(result.await.unwrap())
        })
    }
}

struct Harness {
    agent: Agent,
    requests: mpsc::UnboundedReceiver<Request>,
    store: Arc<JsonFileThreadStore>,
    _dir: tempfile::TempDir,
}

impl Harness {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(JsonFileThreadStore::open(dir.path()).unwrap());
        let (tx, requests) = mpsc::unbounded_channel();
        let agent = Agent::new(
            AgentConfig::default(),
            store.clone(),
            Arc::new(Model(tx)),
            FunctionRegistry::default(),
            Arc::new(LocalSessionCoordinator::default()),
        );
        Self {
            agent,
            requests,
            store,
            _dir: dir,
        }
    }
}

#[tokio::test]
async fn role_steering_waits_for_the_next_iteration_without_blocking_messages() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let channel = InProcAgentHostChannel::new(1);
        let peer = channel.bind().unwrap();
        let (recorded, mut receipts) = mpsc::unbounded_channel();
        let host = AgentHost::new(h.agent, TestRole::default(), channel.bind().unwrap())
            .with_observer(move |id, event| {
                if let HostEvent::SteeringRecorded { .. } = event {
                    recorded.send(id.to_owned()).unwrap();
                }
            });
        let run = tokio::spawn(host.run());
        peer.send(task("a")).await.unwrap();
        assert!(matches!(
            peer.receive().await.unwrap().unwrap().body,
            Some(Body::DelegationAccepted(_))
        ));
        let Request(_, first) = h.requests.recv().await.unwrap();
        peer.send(transcript("a", "change")).await.unwrap();
        peer.send(transcript("a", "direction")).await.unwrap();
        assert!(matches!(
            peer.receive().await.unwrap().unwrap().body,
            Some(Body::Notification(_))
        ));
        assert!(receipts.is_empty());
        first.send(ModelResponse::AssistantMessage {text: "initial".into()}).unwrap();
        let Request(request, second) = h.requests.recv().await.unwrap();
        assert_eq!(receipts.recv().await.unwrap(), "local-a");
        assert!(matches!(request.messages.last(), Some(ChatMessage::User { content }) if content == "change direction"));
        second.send(ModelResponse::AssistantMessage {text: "revised".into()}).unwrap();
        let result = peer.receive().await.unwrap().unwrap();
        assert_eq!(result.conversation_id, "a");
        assert_eq!(result.delegation_id(), Some("job"));
        let Some(Body::DelegationResult(result)) = result.body else {
            panic!()
        };
        assert!(
            matches!(result.outcome, Some(Outcome::Completed(output)) if output.text == "revised")
        );
        peer.close();
        run.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn cancellation_is_scoped_and_outbound_backpressure_does_not_block_control() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let channel = InProcAgentHostChannel::new(1);
        let peer = channel.bind().unwrap();
        let host = AgentHost::new(h.agent, TestRole::default(), channel.bind().unwrap());
        let run = tokio::spawn(host.run());
        peer.send(task("a")).await.unwrap();
        let Request(_, mut a) = h.requests.recv().await.unwrap();
        peer.send(task("b")).await.unwrap();
        let Request(_, b) = h.requests.recv().await.unwrap();
        // Both acceptances are outstanding and the peer queue holds only one.
        peer.send(AgentHostMessage::new(
            "a",
            CancelDelegation {
                delegation_id: "job".into(),
                reason: "stop".into(),
            },
        ))
        .await
        .unwrap();
        a.closed().await;
        assert!(!b.is_closed());
        for id in ["a", "b"] {
            let message = peer.receive().await.unwrap().unwrap();
            assert_eq!(message.conversation_id, id);
            assert!(matches!(message.body, Some(Body::DelegationAccepted(_))));
        }
        let cancelled = peer.receive().await.unwrap().unwrap();
        assert_eq!(cancelled.conversation_id, "a");
        let Some(Body::DelegationResult(result)) = cancelled.body else {
            panic!()
        };
        assert!(matches!(result.outcome, Some(Outcome::Cancelled(_))));
        b.send(ModelResponse::AssistantMessage {
            text: "still running".into(),
        })
        .unwrap();
        let message = peer.receive().await.unwrap().unwrap();
        assert_eq!(message.conversation_id, "b");
        assert!(matches!(message.body, Some(Body::DelegationResult(_))));
        peer.close();
        run.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn shutdown_drains_owned_work_and_persists_abort_before_returning() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let channel = InProcAgentHostChannel::new(1);
        let peer = channel.bind().unwrap();
        let (input, events) = mpsc::channel(1);
        let host = AgentHost::new(
            h.agent.clone(),
            TestRole::default(),
            channel.bind().unwrap(),
        )
        .with_startup_action(HostAction::Run {
            thread_id: "watch".into(),
            metadata: Value::Null,
            configure: Box::new(move |interests| {
                interests.register(events)?;
                Ok(())
            }),
        })
        .with_observer(|_, event| {
            if let HostEvent::Finished(result) = event {
                assert!(matches!(result, Ok(TurnOutcome::Aborted { .. })));
            }
        });
        let shutdown = host.shutdown_handle();
        let run = tokio::spawn(host.run());
        input
            .send(AgentEvent::User { text: "go".into() })
            .await
            .unwrap();
        let Request(_, response) = h.requests.recv().await.unwrap();
        shutdown.shutdown();
        run.await.unwrap().unwrap();
        assert!(response.is_closed() && input.is_closed());
        assert_eq!(peer.receive().await.unwrap(), None);
        let thread = h.store.load("watch").await.unwrap();
        assert_eq!(thread.turns[0].status, TurnStatus::Aborted);
        assert!(h.agent.abort("watch").is_err());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stale_reply_does_not_break_delegation_across_suspension() {
    use canary_agent_host_channel::{interaction_response::Reply, InteractionResponse};
    use canary_agent_runtime::{
        FunctionExecution, FunctionLimits, FunctionRecoveryPolicy, FunctionSpec, ModelFunctionCall,
        SimpleFunction,
    };
    use serde_json::json;
    timeout(WAIT, async {
        let mut h = Harness::new();
        let agent = h.agent.with_function(SimpleFunction::new(
            FunctionSpec {
                name: "ask".into(),
                description: "Ask for input".into(),
                parameters: json!({}),
            },
            json!({}),
            FunctionLimits {
                time_budget: WAIT,
                max_output_bytes: 1024,
            },
            FunctionRecoveryPolicy::Idempotent,
            |_, _| async {
                Ok(FunctionExecution::SuspendedAfterExecution {
                    suspension: Suspension {
                        id: "question".into(),
                        kind: SuspensionKind::UserInput,
                        payload: json!({}),
                    },
                    output: json!({}),
                })
            },
        ));
        let channel = InProcAgentHostChannel::new(1);
        let peer = channel.bind().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let host = AgentHost::new(agent, TestRole::default(), channel.bind().unwrap())
            .with_observer(move |_, event| {
                if let HostEvent::Finished(Ok(TurnOutcome::Suspended { suspension })) = event {
                    tx.send(suspension.id).unwrap();
                }
            });
        let run = tokio::spawn(host.run());
        peer.send(task("a")).await.unwrap();
        assert!(matches!(
            peer.receive().await.unwrap().unwrap().body,
            Some(Body::DelegationAccepted(_))
        ));
        let Request(_, first) = h.requests.recv().await.unwrap();
        first
            .send(ModelResponse::FunctionCalls {
                calls: vec![ModelFunctionCall {
                    name: "ask".into(),
                    call_id: "call".into(),
                    arguments: json!({}),
                }],
            })
            .unwrap();
        assert_eq!(rx.recv().await.unwrap(), "question");
        for id in ["old", "question"] {
            peer.send(AgentHostMessage::new(
                "a",
                InteractionResponse {
                    delegation_id: "job".into(),
                    interaction_id: id.into(),
                    reply: Some(Reply::Answer("Paris".into())),
                },
            ))
            .await
            .unwrap();
        }
        let Request(_, second) = h.requests.recv().await.unwrap();
        second
            .send(ModelResponse::AssistantMessage {
                text: "done".into(),
            })
            .unwrap();
        let result = peer.receive().await.unwrap().unwrap();
        assert_eq!(result.delegation_id(), Some("job"));
        let Some(Body::DelegationResult(result)) = result.body else {
            panic!()
        };
        assert!(
            matches!(result.outcome, Some(Outcome::Completed(output)) if output.text == "done")
        );
        peer.close();
        run.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

// A second policy requests a local model decision after receiving a peer result.
struct Requester;
impl AgentRole for Requester {
    fn handle_message(
        &mut self,
        message: AgentHostMessage,
    ) -> canary_agent_host::Result<Vec<HostAction>> {
        if let Some(Body::DelegationResult(result)) = message.body {
            if let Some(Outcome::Completed(output)) = result.outcome {
                return Ok(vec![HostAction::RunTurn {
                    thread_id: "present".into(),
                    input: format!("Summarize: {}", output.text),
                    metadata: Value::Null,
                }]);
            }
        }
        Ok(vec![])
    }
}

#[tokio::test]
async fn two_hosts_use_separate_agents_for_delegation_and_presentation() {
    timeout(WAIT, async {
        let mut frontend = Harness::new();
        let mut backend = Harness::new();
        let channel = InProcAgentHostChannel::new(1);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let requester = AgentHost::new(frontend.agent, Requester, channel.bind().unwrap())
            .with_startup_action(HostAction::SendMessage(task("remote")))
            .with_observer(move |_, event| {
                if let HostEvent::Finished(result) = event {
                    tx.send(result.unwrap()).unwrap();
                }
            });
        let worker = AgentHost::new(backend.agent, TestRole::default(), channel.bind().unwrap());
        let stop = requester.shutdown_handle();
        let requester = tokio::spawn(requester.run());
        let worker = tokio::spawn(worker.run());
        let Request(_, answer) = backend.requests.recv().await.unwrap();
        answer.send(ModelResponse::AssistantMessage {text: "details".into()}).unwrap();
        let Request(request, reply) = frontend.requests.recv().await.unwrap();
        assert!(matches!(request.messages.last(), Some(ChatMessage::User {content}) if content == "Summarize: details"));
        reply.send(ModelResponse::AssistantMessage {text: "summary".into()}).unwrap();
        assert_eq!(rx.recv().await.unwrap(), TurnOutcome::AssistantMessage { text: "summary".into() });
        stop.shutdown();
        requester.await.unwrap().unwrap();
        worker.await.unwrap().unwrap();
    }).await.unwrap();
}
