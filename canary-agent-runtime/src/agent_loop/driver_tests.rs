use super::tests::{test_registry, RecordingTraceCollector, TestStore};
use super::*;
use crate::model::ModelInput;
use crate::{
    DriverFuture, LiveReceiver, LiveSender, LiveSession, LiveSessionClient, LiveSessionDriver,
    ModelCommand, ModelDescriptor, ModelEvent, ModelSessionContext, UserInput,
};
use canary_agent_kernel::MediaKind;
use serde_json::json;
use std::time::Duration;
use tokio::{sync::mpsc, time::timeout};

const WAIT: Duration = Duration::from_secs(3);

struct Transport(Mutex<Option<LiveSession>>, crate::ModelCapabilities);
struct Writer(mpsc::Sender<ModelCommand>);
struct Reader(mpsc::Receiver<ModelEvent>);

impl LiveSessionClient for Transport {
    fn capabilities(&self) -> crate::ModelCapabilities {
        self.1
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor {
            fqn: "test/live".into(),
            settings: json!({}),
        }
    }

    fn connect(&self, context: ModelSessionContext) -> DriverFuture<'_, LiveSession> {
        Box::pin(async move {
            assert_eq!(context.thread_id, "t");
            assert!(!context.turn_id.is_empty());
            Ok(self
                .0
                .lock()
                .unwrap()
                .take()
                .expect("only one connection per turn"))
        })
    }
}

impl LiveSender for Writer {
    fn send(&mut self, command: ModelCommand) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            self.0
                .send(command)
                .await
                .map_err(|_| AgentError::Model("write failed".into()))
        })
    }
}

impl LiveReceiver for Reader {
    fn receive(&mut self) -> DriverFuture<'_, Option<ModelEvent>> {
        Box::pin(async move { Ok(self.0.recv().await) })
    }
}

struct Harness {
    agent: Agent,
    commands: mpsc::Receiver<ModelCommand>,
    output: mpsc::Sender<ModelEvent>,
    store: Arc<TestStore>,
}

impl Harness {
    fn new() -> Self {
        Self::with_capabilities(crate::ModelCapabilities::LIVE)
    }
    fn with_capabilities(capabilities: crate::ModelCapabilities) -> Self {
        let (sender, commands) = mpsc::channel(1);
        let (output, receiver) = mpsc::channel(8);
        let client = Transport(
            Mutex::new(Some(LiveSession {
                sender: Box::new(Writer(sender)),
                receiver: Box::new(Reader(receiver)),
            })),
            capabilities,
        );
        let store = Arc::new(TestStore::default());
        let agent = Agent::new_with_driver(
            AgentConfig::default(),
            store.clone(),
            Arc::new(LiveSessionDriver::new(Arc::new(client))),
            test_registry(),
            Arc::new(crate::LocalSessionCoordinator::default()),
        );
        assert_eq!(agent.spec_snapshot("build").model.fqn, "test/live");
        Self {
            agent,
            commands,
            output,
            store,
        }
    }

    fn listen(
        &self,
    ) -> (
        mpsc::Sender<UserInput>,
        tokio::task::JoinHandle<Result<TurnOutcome>>,
    ) {
        let agent = self.agent.clone();
        let (input, source) = mpsc::channel(4);
        let run = tokio::spawn(async move {
            agent
                .run(
                    "t",
                    Value::Null,
                    |handle| handle.register_input(source).map(drop),
                    |event| {
                        if let TurnStreamEvent::State(TurnStateEvent::InputRejected { reason }) =
                            event
                        {
                            panic!("unexpected rejection: {reason}");
                        }
                    },
                )
                .await
        });
        (input, run)
    }

    async fn generate(&mut self, expected: usize) -> ModelRequest {
        let ModelCommand::Generate { id, request } = self.commands.recv().await.unwrap() else {
            panic!("expected generation")
        };
        assert_eq!(id, expected);
        request
    }
}

fn answer(id: usize) -> ModelEvent {
    ModelEvent::Completed {
        id,
        response: ModelResponse::AssistantMessage { text: "ok".into() },
    }
}

#[tokio::test]
async fn live_session_reuses_transport_across_tools_and_idle_input() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let agent = h.agent.clone();
        let (input, source) = mpsc::channel(1);
        let (idle, mut parked) = mpsc::unbounded_channel();
        let (audio, mut heard) = mpsc::unbounded_channel();
        let run = tokio::spawn(async move {
            agent
                .run(
                    "t",
                    Value::Null,
                    |handle| handle.register_input(source).map(drop),
                    |event| match event {
                        TurnStreamEvent::State(TurnStateEvent::WaitingForInput) => {
                            idle.send(()).unwrap()
                        }
                        TurnStreamEvent::Model(TurnModelEvent::SessionOutput(output)) => {
                            audio.send(output).unwrap()
                        }
                        _ => {}
                    },
                )
                .await
        });
        input.send(UserInput::Text("hello".into())).await.unwrap();
        h.generate(0).await;
        h.output
            .send(ModelEvent::Completed {
                id: 0,
                response: ModelResponse::FunctionCalls {
                    calls: vec![ModelFunctionCall {
                        call_id: "id".into(),
                        name: "test_function".into(),
                        arguments: json!({}),
                    }],
                },
            })
            .await
            .unwrap();
        let followup = h.generate(1).await;
        assert!(matches!(
            followup.messages.last(),
            Some(canary_agent_kernel::ChatMessage::Tool { .. })
        ));
        h.output.send(answer(1)).await.unwrap();
        parked.recv().await.unwrap();
        input.send(UserInput::Audio(vec![1])).await.unwrap();
        assert!(matches!(
            h.commands.recv().await,
            Some(ModelCommand::Input(ModelInput::Audio(_)))
        ));
        let output = ModelOutput::Transcript {
            text: "new".into(),
            finalized: true,
        };
        h.output
            .send(ModelEvent::Output(output.clone()))
            .await
            .unwrap();
        assert_eq!(heard.recv().await.unwrap(), output);
        input.send(UserInput::Text("next".into())).await.unwrap();
        h.generate(2).await;
        h.output.send(answer(2)).await.unwrap();
        parked.recv().await.unwrap();
        drop(input);
        assert_eq!(
            run.await.unwrap().unwrap(),
            TurnOutcome::CompletedWithoutMessage
        );
        assert_eq!(h.store.load("t").await.unwrap().turns.len(), 1);
        assert!(h.output.is_closed());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn audio_opens_a_turn_and_provider_can_start_generation_zero() {
    timeout(WAIT, async {
        let mut h = Harness::with_capabilities(crate::ModelCapabilities {
            autonomous: true,
            ..crate::ModelCapabilities::LIVE
        });
        let trace = Arc::new(RecordingTraceCollector::default());
        h.agent = h.agent.with_shared_trace_collector(trace.clone());
        let (input, run) = h.listen();
        for bytes in [vec![13, 37], vec![42]] {
            input.send(UserInput::Audio(bytes.clone())).await.unwrap();
            assert!(matches!(h.commands.recv().await,
                Some(ModelCommand::Input(ModelInput::Audio(actual))) if actual == bytes));
        }
        let thread = h.store.load("t").await.unwrap();
        assert_eq!(thread.turns.len(), 1);
        assert_eq!(thread.turns[0].status, TurnStatus::Running);
        assert_eq!(thread.turns[0].items.len(), 1);
        assert_eq!(
            serde_json::to_value(&thread.turns[0].items[0].kind).unwrap(),
            json!({"type":"media_input_started", "modality":"audio"})
        );
        assert!(ThreadProjection::from_thread(&thread)
            .conversation
            .is_empty());
        assert!(matches!(
            trace.events.lock().unwrap()[0].kind,
            TraceEventKind::MediaInputStarted {
                modality: MediaKind::Audio
            }
        ));

        h.output.send(ModelEvent::Started { id: 0 }).await.unwrap();
        h.output
            .send(ModelEvent::Completed {
                id: 0,
                response: ModelResponse::FunctionCalls {
                    calls: vec![ModelFunctionCall {
                        call_id: "id".into(),
                        name: "test_function".into(),
                        arguments: json!({}),
                    }],
                },
            })
            .await
            .unwrap();
        // The first explicit Generate follows the tool, with no duplicate ID 0.
        let followup = h.generate(1).await;
        assert!(matches!(
            followup.messages.last(),
            Some(canary_agent_kernel::ChatMessage::Tool { .. })
        ));
        h.output.send(answer(1)).await.unwrap();
        drop(input);
        run.await.unwrap().unwrap();
        assert_eq!(
            h.store.load("t").await.unwrap().turns[0].status,
            TurnStatus::Completed
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn video_opens_a_turn_and_text_triggers_the_first_explicit_request() {
    timeout(WAIT, async {
        let mut h = Harness::with_capabilities(crate::ModelCapabilities {
            video: true,
            ..crate::ModelCapabilities::default()
        });
        let (input, run) = h.listen();
        input.send(UserInput::Video(vec![7])).await.unwrap();
        assert!(matches!(h.commands.recv().await,
            Some(ModelCommand::Input(ModelInput::Video(bytes))) if bytes == [7]));
        input
            .send(UserInput::Text("Describe it".into()))
            .await
            .unwrap();
        let request = h.generate(0).await;
        assert!(matches!(request.messages.last(),
            Some(canary_agent_kernel::ChatMessage::User { content }) if content == "Describe it"));
        let thread = h.store.load("t").await.unwrap();
        assert_eq!(thread.turns.len(), 1);
        assert!(matches!(
            thread.turns[0].items[0].kind,
            TurnItemKind::MediaInputStarted {
                modality: MediaKind::Video
            }
        ));
        h.output.send(answer(0)).await.unwrap();
        drop(input);
        run.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn media_only_turn_can_be_aborted_or_recovered_without_replaying_frames() {
    for crash in [false, true] {
        timeout(WAIT, async {
            let mut h = Harness::new();
            let (input, run) = h.listen();
            input.send(UserInput::Audio(vec![1])).await.unwrap();
            assert!(matches!(
                h.commands.recv().await,
                Some(ModelCommand::Input(ModelInput::Audio(_)))
            ));
            let outcome = if crash {
                run.abort();
                assert!(run.await.unwrap_err().is_cancelled());
                assert_eq!(
                    h.store.load("t").await.unwrap().turns[0].status,
                    TurnStatus::Running
                );
                h.agent.recover_turn("t", |_| {}).await.unwrap()
            } else {
                h.agent.abort("t").unwrap();
                run.await.unwrap().unwrap()
            };
            assert!(matches!(outcome, TurnOutcome::Aborted { .. }));
            assert!(input.is_closed());
            assert!(h.commands.is_empty());
            let thread = h.store.load("t").await.unwrap();
            assert_eq!(thread.turns[0].status, TurnStatus::Aborted);
            assert!(ThreadProjection::from_thread(&thread)
                .active_turn_id
                .is_none());
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn registered_text_is_journaled_at_the_boundary_even_on_a_live_session() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let agent = h.agent.clone();
        let (input, source) = mpsc::channel(4);
        let (rejected, mut errors) = mpsc::unbounded_channel();
        let run = tokio::spawn(async move {
            agent
                .run(
                    "t",
                    Value::Null,
                    |handle| handle.register_input(source).map(drop),
                    |event| {
                        if let TurnStreamEvent::State(TurnStateEvent::InputRejected { reason }) =
                            event
                        {
                            rejected.send(reason).unwrap();
                        }
                    },
                )
                .await
        });

        input.send(UserInput::Video(vec![0])).await.unwrap();
        assert!(errors.recv().await.unwrap().contains("unsupported"));
        assert!(matches!(
            h.store.load("t").await,
            Err(AgentError::ThreadNotFound(_))
        ));
        input.send(UserInput::Text("first".into())).await.unwrap();
        h.generate(0).await;
        input.send(UserInput::Text("second".into())).await.unwrap();
        // The frame follows the text on the same FIFO. Only the frame can
        // reach the live adapter before this generation completes.
        input.send(UserInput::Audio(vec![1])).await.unwrap();
        assert!(matches!(
            h.commands.recv().await,
            Some(ModelCommand::Input(ModelInput::Audio(_)))
        ));
        let before = h.store.load("t").await.unwrap();
        assert!(!before.turns[0].items.iter().any(
            |item| matches!(&item.kind, TurnItemKind::UserInput { text, .. } if text == "second")
        ));

        h.output.send(answer(0)).await.unwrap();
        let request = h.generate(1).await;
        assert!(matches!(request.messages.last(),
            Some(canary_agent_kernel::ChatMessage::User { content }) if content == "second"));
        let after = h.store.load("t").await.unwrap();
        let texts: Vec<_> = after.turns[0]
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                TurnItemKind::UserInput { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, ["first", "second"]);
        h.output.send(answer(1)).await.unwrap();
        drop(input);
        run.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn blocked_send_does_not_block_receive_or_abort() {
    timeout(WAIT, async {
        let mut h = Harness::new();
        let agent = h.agent.clone();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (input, source) = mpsc::channel(1);
        input.try_send(UserInput::Text("hello".into())).unwrap();
        let run = tokio::spawn(async move {
            agent
                .run(
                    "t",
                    Value::Null,
                    |handle| handle.register_input(source).map(drop),
                    |event| {
                        if let TurnStreamEvent::Model(TurnModelEvent::SessionOutput(output)) = event
                        {
                            tx.send(output).unwrap();
                        }
                    },
                )
                .await
        });
        h.generate(0).await;
        // A single-slot transport, with no reader until the turn ends.
        for _ in 0..3 {
            input.send(UserInput::Audio(vec![1])).await.unwrap();
        }
        while h.commands.is_empty() {
            tokio::task::yield_now().await;
        }
        h.output
            .send(ModelEvent::Output(ModelOutput::Audio(vec![2])))
            .await
            .unwrap();
        assert_eq!(rx.recv().await, Some(ModelOutput::Audio(vec![2])));
        h.agent.abort("t").unwrap();
        assert!(matches!(
            run.await.unwrap().unwrap(),
            TurnOutcome::Aborted { .. }
        ));
        assert!(h.commands.is_closed() && h.output.is_closed());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn disconnect_and_wrong_generation_fail_without_executing_tools() {
    for disconnect in [true, false] {
        timeout(WAIT, async {
            let mut h = Harness::new();
            let agent = h.agent.clone();
            let run =
                tokio::spawn(
                    async move { agent.run_turn("t", "hello", Value::Null, |_| {}).await },
                );
            h.generate(0).await;
            if disconnect {
                drop(h.output);
            } else {
                h.output
                    .send(ModelEvent::Completed {
                        id: 99,
                        response: ModelResponse::FunctionCalls {
                            calls: vec![ModelFunctionCall {
                                call_id: "wrong".into(),
                                name: "test_function".into(),
                                arguments: json!({}),
                            }],
                        },
                    })
                    .await
                    .unwrap();
            }
            let TurnOutcome::Failed { error } = run.await.unwrap().unwrap() else {
                panic!("expected failure")
            };
            assert!(
                error.contains(if disconnect {
                    "disconnected"
                } else {
                    "response ID"
                }),
                "{error}"
            );
            let thread = h.store.load("t").await.unwrap();
            assert!(!thread.turns[0]
                .items
                .iter()
                .any(|item| matches!(item.kind, TurnItemKind::FunctionCallStarted { .. })));
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn session_output_and_disconnect_do_not_lose_an_inflight_tool_result() {
    use crate::{FunctionLimits, FunctionSpec, SimpleFunction};
    timeout(WAIT, async {
        let mut h = Harness::new();
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let agent = h.agent.clone().with_function(SimpleFunction::new(
            FunctionSpec {
                name: "delayed".into(),
                description: "holds the call until released".into(),
                parameters: json!({"type":"object"}),
            },
            json!({"type":"object"}),
            FunctionLimits {
                time_budget: WAIT,
                max_output_bytes: 4096,
            },
            FunctionRecoveryPolicy::NonIdempotent,
            {
                let started = started.clone();
                let release = release.clone();
                move |_, _| {
                    let started = started.clone();
                    let release = release.clone();
                    async move {
                        started.notify_one();
                        release.notified().await;
                        Ok(FunctionExecution::Completed {
                            output: json!({"done":true}),
                        })
                    }
                }
            },
        ));
        let (output, mut heard) = mpsc::unbounded_channel();
        let (input, mut source) = mpsc::channel(1);
        input
            .try_send(AgentEvent::User { text: "go".into() })
            .unwrap();
        let run = tokio::spawn(async move {
            agent
                .run_events("t", Value::Null, &mut source, |event| {
                    if let TurnStreamEvent::Model(TurnModelEvent::SessionOutput(value)) = event {
                        output.send(value).unwrap();
                    }
                })
                .await
        });
        h.generate(0).await;
        h.output
            .send(ModelEvent::Completed {
                id: 0,
                response: ModelResponse::FunctionCalls {
                    calls: vec![ModelFunctionCall {
                        call_id: "delayed-id".into(),
                        name: "delayed".into(),
                        arguments: json!({}),
                    }],
                },
            })
            .await
            .unwrap();
        started.notified().await;
        input
            .try_send(AgentEvent::User {
                text: "later".into(),
            })
            .unwrap();
        h.output
            .send(ModelEvent::Output(ModelOutput::Audio(vec![4])))
            .await
            .unwrap();
        assert_eq!(heard.recv().await, Some(ModelOutput::Audio(vec![4])));
        assert_eq!(
            input.capacity(),
            0,
            "input must stay queued during the tool"
        );
        drop(h.output);
        // Wait until EOF has actually torn down the write half.
        assert!(h.commands.recv().await.is_none());
        release.notify_one();
        assert!(matches!(
            run.await.unwrap().unwrap(),
            TurnOutcome::Failed { .. }
        ));
        let thread = h.store.load("t").await.unwrap();
        assert!(thread.turns[0].items.iter().any(|item| matches!(
            &item.kind, TurnItemKind::ToolOutput { call_id, result: ToolResult::Success { .. }, .. }
            if call_id == "delayed-id"
        )));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn request_driver_preserves_bursts_larger_than_the_output_channel() {
    struct Burst;
    impl ModelClient for Burst {
        fn model_descriptor(&self) -> ModelDescriptor {
            ModelDescriptor {
                fqn: "test/burst".into(),
                settings: json!({}),
            }
        }

        fn stream_complete<'a>(
            &'a self,
            _: ModelRequest,
            emit: &'a mut crate::model::ModelStreamHandler<'a>,
        ) -> DriverFuture<'a, ModelResponse> {
            Box::pin(async move {
                for i in 0..512 {
                    emit(ModelStreamEvent::AssistantDelta {
                        text: i.to_string(),
                    });
                }
                Ok(ModelResponse::AssistantMessage {
                    text: "done".into(),
                })
            })
        }
    }

    let agent = Agent::new(
        AgentConfig::default(),
        Arc::new(TestStore::default()),
        Arc::new(Burst),
        test_registry(),
        Arc::new(crate::LocalSessionCoordinator::default()),
    );
    let mut count = 0;
    let outcome = timeout(
        WAIT,
        agent.run_turn("t", "go", Value::Null, |event| {
            if let TurnStreamEvent::Model(TurnModelEvent::AssistantDelta { text }) = event {
                assert_eq!(text, count.to_string());
                count += 1;
            }
        }),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(count, 512);
    assert_eq!(
        outcome,
        TurnOutcome::AssistantMessage {
            text: "done".into()
        }
    );
}

#[tokio::test]
async fn autonomous_responses_require_capability_and_next_generation_id() {
    for (enabled, id) in [(true, 1), (false, 1), (true, 0)] {
        timeout(WAIT, async {
            let mut h = Harness::with_capabilities(crate::ModelCapabilities {
                autonomous: enabled, video: enabled, ..crate::ModelCapabilities::LIVE
            });
            let agent = h.agent.clone();
            let (input, source) = mpsc::channel(1);
            input.try_send(UserInput::Text("hello".into())).unwrap();
            let (rejected, mut errors) = mpsc::unbounded_channel();
            let (idle, mut parked) = mpsc::unbounded_channel();
            let run = tokio::spawn(async move {
                agent.run("t", Value::Null, |handle| handle.register_input(source).map(drop), |event| {
                    if let TurnStreamEvent::State(TurnStateEvent::InputRejected {ref reason}) = event {
                        rejected.send(reason.clone()).unwrap();
                    }
                    if matches!(event, TurnStreamEvent::State(TurnStateEvent::WaitingForInput)) {
                        idle.send(()).unwrap();
                    }
                }).await
            });
            h.generate(0).await;
            h.output.send(answer(0)).await.unwrap();
            parked.recv().await.unwrap();
            input.send(UserInput::Video(vec![7])).await.unwrap();
            if !enabled {
                assert!(errors.recv().await.unwrap().contains("unsupported"));
            } else {
                assert!(matches!(h.commands.recv().await, Some(ModelCommand::Input(ModelInput::Video(bytes))) if bytes == [7]));
            }
            h.output.send(ModelEvent::Started { id }).await.unwrap();
            if enabled && id == 1 {
                h.output.send(answer(id)).await.unwrap();
                parked.recv().await.unwrap();
                assert!(h.commands.is_empty(), "autonomous response must not trigger Generate");
                drop(input);
                assert_eq!(run.await.unwrap().unwrap(), TurnOutcome::CompletedWithoutMessage);
                let thread = h.store.load("t").await.unwrap();
                assert_eq!(thread.turns[0].items.iter().filter(|item| matches!(item.kind, TurnItemKind::ModelResponse {..})).count(), 2);
            } else {
                assert!(matches!(run.await.unwrap().unwrap(), TurnOutcome::Failed { .. }));
            }
        }).await.unwrap();
    }
}

#[tokio::test]
async fn driver_exit_drains_output_even_with_a_retained_sender() {
    struct EarlyExit(Mutex<Option<mpsc::Sender<ModelEvent>>>);
    impl ModelDriver for EarlyExit {
        fn model_descriptor(&self) -> ModelDescriptor {
            ModelDescriptor {
                fqn: "test/early".into(),
                settings: Value::Null,
            }
        }
        fn run(&self, mut io: crate::ModelIo) -> DriverFuture<'_, ()> {
            Box::pin(async move {
                io.commands.recv().await.unwrap();
                *self.0.lock().unwrap() = Some(io.events.clone());
                io.events
                    .send(ModelEvent::Stream {
                        id: 0,
                        event: ModelStreamEvent::AssistantDelta {
                            text: "partial".into(),
                        },
                    })
                    .await
                    .unwrap();
                Err(AgentError::Model("test disconnect".into()))
            })
        }
    }
    let driver = Arc::new(EarlyExit(Mutex::new(None)));
    let agent = Agent::new_with_driver(
        AgentConfig::default(),
        Arc::new(TestStore::default()),
        driver.clone(),
        test_registry(),
        Arc::new(crate::LocalSessionCoordinator::default()),
    );
    let mut deltas = Vec::new();
    let result = timeout(
        WAIT,
        agent.run_turn("t", "go", Value::Null, |event| {
            if let TurnStreamEvent::Model(TurnModelEvent::AssistantDelta { text }) = event {
                deltas.push(text);
            }
        }),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(deltas, ["partial"]);
    assert!(matches!(result, TurnOutcome::Failed {error} if error.contains("test disconnect")));
    assert!(driver.0.lock().unwrap().as_ref().unwrap().is_closed());
}
