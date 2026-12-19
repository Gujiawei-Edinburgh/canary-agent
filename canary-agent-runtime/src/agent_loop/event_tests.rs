use super::tests::{agent_with, test_registry, MockModel, RecordingTraceCollector, TestStore};
use super::*;
use crate::model::{ModelDescriptor, ModelStreamHandler};
use serde_json::json;
use std::time::Duration;
use tokio::{sync::mpsc, time::timeout};

const WAIT: Duration = Duration::from_secs(2);

fn user(text: &str) -> AgentEvent {
    AgentEvent::User { text: text.into() }
}

fn answer(text: &str) -> ModelResponse {
    ModelResponse::AssistantMessage { text: text.into() }
}

#[tokio::test]
async fn timer_events_can_start_and_continue_a_turn_without_user_input() {
    let store = Arc::new(TestStore::default());
    let agent = agent_with(store.clone(), vec![answer("morning"), answer("evening")]);
    let (sender, mut source) = mpsc::channel(2);
    for id in ["am", "pm"] {
        sender
            .try_send(AgentEvent::External {
                source: "timer_tool".into(),
                name: "timer_elapsed".into(),
                payload: json!({"timer_id": id}),
            })
            .unwrap();
    }
    drop(sender);

    let mut replies = Vec::new();
    let outcome = agent
        .run_events("thread", json!({}), &mut source, |event| {
            if let TurnStreamEvent::Model(TurnModelEvent::AssistantResponse {
                text: Some(text),
                ..
            }) = event
            {
                replies.push(text);
            }
        })
        .await
        .unwrap();
    assert_eq!(replies, ["morning", "evening"]);
    assert_eq!(outcome, TurnOutcome::CompletedWithoutMessage);
    assert_eq!(store.load("thread").await.unwrap().turns.len(), 1);
}

struct MeteredModel(MockModel);

impl ModelClient for MeteredModel {
    fn model_descriptor(&self) -> ModelDescriptor {
        self.0.model_descriptor()
    }

    fn stream_complete<'a>(
        &'a self,
        request: ModelRequest,
        on_event: &'a mut ModelStreamHandler<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<ModelResponse>> + Send + 'a>> {
        on_event(ModelStreamEvent::TokenUsage {
            usage: TokenUsage {
                total_tokens: 10,
                ..TokenUsage::default()
            },
        });
        self.0.stream_complete(request, on_event)
    }
}

#[tokio::test]
async fn source_wakes_the_same_turn_and_tool_followups_need_no_event() {
    fn call(id: &str) -> ModelResponse {
        ModelResponse::FunctionCalls {
            calls: vec![ModelFunctionCall {
                call_id: id.into(),
                name: "test_function".into(),
                arguments: json!({}),
            }],
        }
    }

    let store = Arc::new(TestStore::default());
    let model = Arc::new(MeteredModel(MockModel::new(vec![
        call("first"),
        answer("hello"),
        call("second"),
        answer("timer handled"),
    ])));
    let trace = Arc::new(RecordingTraceCollector::default());
    let agent = Agent::new(
        AgentConfig {
            turn_execution_limits: TurnExecutionLimits {
                max_model_iterations: 2,
                max_function_calls: 1,
            },
            ..AgentConfig::default()
        },
        store.clone(),
        model.clone(),
        test_registry(),
        Arc::new(crate::LocalSessionCoordinator::default()),
    )
    .with_shared_trace_collector(trace.clone());
    let (sender, mut source) = mpsc::channel(2);
    let (idle, mut waits) = mpsc::unbounded_channel();
    let driver = tokio::spawn(async move {
        agent
            .run_events(
                "thread",
                json!({"initialized": true}),
                &mut source,
                |event| {
                    if matches!(
                        event,
                        TurnStreamEvent::State(TurnStateEvent::WaitingForInput)
                    ) {
                        idle.send(()).unwrap();
                    }
                },
            )
            .await
    });
    assert!(matches!(
        store.load("thread").await,
        Err(AgentError::ThreadNotFound(_))
    ));
    sender.send(user("start")).await.unwrap();
    timeout(WAIT, waits.recv()).await.unwrap().unwrap();
    let before = store.load("thread").await.unwrap();
    assert_eq!(before.turns[0].status, TurnStatus::Running);
    assert_eq!(before.token_usage.total_tokens, 20);
    assert_eq!(model.0.requests.lock().unwrap().len(), 2);

    sender
        .send(AgentEvent::External {
            source: "app-clock".into(),
            name: "timer_elapsed".into(),
            payload: json!({"timer_id": "daily"}),
        })
        .await
        .unwrap();
    timeout(WAIT, waits.recv()).await.unwrap().unwrap();
    let after = store.load("thread").await.unwrap();
    assert_eq!(after.turns.len(), 1);
    assert_eq!(after.turns[0].id, before.turns[0].id);
    assert_eq!(after.turns[0].status, TurnStatus::Running);
    assert_eq!(after.metadata, json!({"initialized": true}));
    assert_eq!(after.token_usage.total_tokens, 40);
    assert!(matches!(
        &after.turns[0].items[before.turns[0].items.len()].kind,
        TurnItemKind::ExternalEvent { source, name, payload }
            if source == "app-clock" && name == "timer_elapsed" && payload["timer_id"] == "daily"
    ));
    {
        let requests = model.0.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        let Some(canary_agent_kernel::ChatMessage::User { content }) = requests[2].messages.last()
        else {
            panic!("missing external event in model request");
        };
        let envelope: Value = serde_json::from_str(content).unwrap();
        assert_eq!(envelope["event"]["type"], "external_event");
        assert_eq!(envelope["event"]["payload"]["timer_id"], "daily");
    }
    assert!(trace.events.lock().unwrap().iter().any(|event| {
        event.turn_id == before.turns[0].id
            && matches!(&event.kind, TraceEventKind::ExternalEvent { name, .. } if name == "timer_elapsed")
    }));
    drop(sender);
    let outcome = timeout(WAIT, driver).await.unwrap().unwrap().unwrap();
    assert_eq!(outcome, TurnOutcome::CompletedWithoutMessage);
    let thread = store.load("thread").await.unwrap();
    assert_eq!(thread.turns[0].status, TurnStatus::Completed);
    assert_eq!(thread.token_usage.total_tokens, 40);
}

#[tokio::test]
async fn steering_and_abort_wake_an_idle_turn_without_a_source_event() {
    let store = Arc::new(TestStore::default());
    let agent = agent_with(store.clone(), vec![answer("first"), answer("refined")]);
    let (sender, mut source) = mpsc::channel::<AgentEvent>(1);
    sender.send(user("start")).await.unwrap();
    let (idle, mut waits) = mpsc::unbounded_channel();
    let driver = {
        let agent = agent.clone();
        tokio::spawn(async move {
            agent
                .run_events("thread", Value::Null, &mut source, |event| {
                    if matches!(
                        event,
                        TurnStreamEvent::State(TurnStateEvent::WaitingForInput)
                    ) {
                        idle.send(()).unwrap();
                    }
                })
                .await
        })
    };
    timeout(WAIT, waits.recv()).await.unwrap().unwrap();
    assert!(matches!(
        agent
            .run_turn("thread", "another turn", Value::Null, |_| {})
            .await,
        Err(AgentError::TurnAlreadyActive(_))
    ));
    let receipt = agent.steer("thread", "refinement").unwrap();
    timeout(WAIT, receipt.wait_recorded())
        .await
        .unwrap()
        .unwrap();
    timeout(WAIT, waits.recv()).await.unwrap().unwrap();
    agent.abort("thread").unwrap();
    let outcome = timeout(WAIT, driver).await.unwrap().unwrap().unwrap();
    assert!(matches!(outcome, TurnOutcome::Aborted { .. }));
    drop(sender);
    let thread = store.load("thread").await.unwrap();
    assert_eq!(thread.turns.len(), 1);
    assert_eq!(thread.turns[0].status, TurnStatus::Aborted);
}

#[tokio::test]
async fn starting_another_turn_on_an_unrecovered_thread_is_rejected() {
    let store = Arc::new(TestStore::default());
    let mut stale = Thread::new("thread");
    stale.turns.push(Turn::new());
    store.insert_thread(stale);
    let agent = agent_with(store.clone(), vec![]);
    let (sender, mut source) = mpsc::channel(1);
    sender.send(user("do not start")).await.unwrap();
    let result = agent
        .run_events("thread", Value::Null, &mut source, |_| {})
        .await;
    assert!(matches!(result, Err(AgentError::UnrecoveredTurn { .. })));
    assert_eq!(store.load("thread").await.unwrap().turns.len(), 1);
}

#[tokio::test]
async fn a_closed_source_without_input_does_not_open_a_turn() {
    let store = Arc::new(TestStore::default());
    let agent = agent_with(store.clone(), vec![]);
    let (sender, mut source) = mpsc::channel::<AgentEvent>(1);
    drop(sender);
    let outcome = agent
        .run_events("thread", Value::Null, &mut source, |_| {
            panic!("no turn expected")
        })
        .await
        .unwrap();
    assert_eq!(outcome, TurnOutcome::CompletedWithoutMessage);
    assert!(matches!(
        store.load("thread").await,
        Err(AgentError::ThreadNotFound(_))
    ));
}

#[tokio::test]
async fn ready_steering_leaves_a_simultaneous_source_event_queued() {
    let queue = InputQueue::new(1);
    let _receipt = queue.enqueue("correction".into()).unwrap();
    let (sender, mut source) = mpsc::channel(1);
    sender.try_send(user("next")).unwrap();

    let agent = agent_with(Arc::new(TestStore::default()), vec![]);
    let mut core = agent.execution.core();
    core.register_source(
        Registration::new(),
        Box::new(&mut source as &mut dyn AgentEventSource),
    );
    core.steering_on(queue.wait_pending());
    assert!(matches!(
        core.wait(WaitFor::Input).await,
        Event::Steering(Ok(()))
    ));
    drop(core);
    assert_eq!(source.try_recv().unwrap(), user("next"));
    assert_eq!(queue.drain().unwrap().len(), 1);
}

#[tokio::test]
async fn steering_before_parking_keeps_the_current_iteration_budget() {
    let store = Arc::new(TestStore::default());
    let mut agent = agent_with(store, vec![answer("first")]);
    agent.config.turn_execution_limits.max_model_iterations = 1;
    let (sender, mut source) = mpsc::channel(1);
    sender.try_send(user("start")).unwrap();
    drop(sender);

    let outcome = agent
        .run_events("thread", Value::Null, &mut source, |event| match event {
            TurnStreamEvent::Model(TurnModelEvent::AssistantResponse { .. }) => {
                agent.steer("thread", "follow-up").unwrap();
            }
            TurnStreamEvent::State(TurnStateEvent::WaitingForInput) => {
                panic!("queued steering should bypass the idle wait")
            }
            _ => {}
        })
        .await
        .unwrap();
    assert_eq!(
        outcome,
        TurnOutcome::Failed {
            error: AgentError::MaxIterations(1).to_string()
        }
    );
}

#[tokio::test]
async fn dynamic_registrations_are_isolated_by_execution() {
    timeout(WAIT, async {
        let store = Arc::new(TestStore::default());
        let agent = agent_with(store.clone(), vec![answer("a"), answer("b"), answer("c")]);
        let start = |id: &'static str| {
            let agent = agent.clone();
            let (tx, rx) = tokio::sync::oneshot::channel();
            let (idle, parked) = mpsc::unbounded_channel();
            let task = tokio::spawn(async move {
                agent
                    .run(
                        id,
                        Value::Null,
                        |handle| {
                            tx.send(handle).ok().unwrap();
                            Ok(())
                        },
                        |event| {
                            if matches!(
                                event,
                                TurnStreamEvent::State(TurnStateEvent::WaitingForInput)
                            ) {
                                idle.send(()).unwrap();
                            }
                        },
                    )
                    .await
            });
            (rx, parked, task)
        };
        let (left, mut left_idle, left_task) = start("left");
        let (right, mut right_idle, right_task) = start("right");
        let left = left.await.unwrap();
        let right = right.await.unwrap();
        let (tx, rx) = mpsc::channel(1);
        let id = left.register(rx).unwrap();
        right.unregister(id).unwrap();
        let (other, rx) = mpsc::channel(1);
        right.register(rx).unwrap();
        tx.send(user("left only")).await.unwrap();
        other.send(user("right only")).await.unwrap();
        left_idle.recv().await.unwrap();
        right_idle.recv().await.unwrap();
        left.unregister(id).unwrap();
        tx.closed().await;
        left.unregister(id).unwrap();
        let (replacement, rx) = mpsc::channel(1);
        left.register(rx).unwrap();
        replacement.send(user("replacement")).await.unwrap();
        left_idle.recv().await.unwrap();
        agent.abort("right").unwrap();
        assert!(matches!(
            right_task.await.unwrap().unwrap(),
            TurnOutcome::Aborted { .. }
        ));
        assert!(right.unregister(id).is_err());
        drop(replacement);
        drop(left);
        assert_eq!(
            left_task.await.unwrap().unwrap(),
            TurnOutcome::CompletedWithoutMessage
        );
        for (thread_id, expected) in [
            ("left", vec!["left only", "replacement"]),
            ("right", vec!["right only"]),
        ] {
            let thread = store.load(thread_id).await.unwrap();
            assert_eq!(thread.turns.len(), 1);
            let inputs: Vec<_> = thread.turns[0]
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    TurnItemKind::UserInput { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(inputs, expected);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn abort_before_first_input_releases_thread_without_opening_a_turn() {
    let store = Arc::new(TestStore::default());
    let agent = agent_with(store.clone(), vec![answer("ok")]);
    let (started, waiting) = tokio::sync::oneshot::channel();
    let task = tokio::spawn({
        let agent = agent.clone();
        async move {
            agent
                .run(
                    "t",
                    Value::Null,
                    |handle| {
                        started.send(handle).ok().unwrap();
                        Ok(())
                    },
                    |_| panic!("no turn"),
                )
                .await
        }
    });
    let _handle = waiting.await.unwrap();
    assert!(matches!(
        agent.steer("t", "before input"),
        Err(AgentError::TurnNotActive(_))
    ));
    agent.abort("t").unwrap();
    assert!(matches!(
        timeout(WAIT, task).await.unwrap().unwrap().unwrap(),
        TurnOutcome::Aborted { .. }
    ));
    assert!(matches!(
        store.load("t").await,
        Err(AgentError::ThreadNotFound(_))
    ));
    agent
        .run_turn("t", "next", Value::Null, |_| {})
        .await
        .unwrap();
}
