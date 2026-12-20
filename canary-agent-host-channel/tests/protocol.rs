use canary_agent_host_channel::{
    delegation_result::Outcome, interaction_request::Prompt, interaction_response::Reply,
    AgentHostChannel, AgentHostEndpoint, AgentHostMessage, Artifact, CancelDelegation,
    ChannelError, Delegation, DelegationAccepted, DelegationFailure, DelegationOutput,
    DelegationProgress, DelegationResult, InProcAgentHostChannel, InteractionRequest,
    InteractionResponse, Notification, Transcript,
};
use prost::Message;
use std::sync::Arc;

async fn exchange(
    sender: &Arc<dyn AgentHostEndpoint>,
    receiver: &Arc<dyn AgentHostEndpoint>,
    body: impl Into<AgentHostMessage>,
    task: Option<&str>,
) {
    let message = AgentHostMessage::new("conversation", body);
    assert_eq!(message.delegation_id(), task);
    let bytes = message.encode_to_vec();
    let decoded = AgentHostMessage::decode(bytes.as_slice()).unwrap();
    assert_eq!(decoded, message);
    sender.send(decoded).await.unwrap();
    assert_eq!(receiver.receive().await.unwrap(), Some(message));
}

#[tokio::test]
async fn hosts_delegate_clarify_and_return_an_artifact() {
    let channel = InProcAgentHostChannel::new(1);
    let frontend = channel.bind().unwrap();
    let backend = channel.bind().unwrap();
    let task = Some("report");
    exchange(
        &frontend,
        &backend,
        Delegation {
            delegation_id: "report".into(),
            task: "Prepare the sales report".into(),
        },
        task,
    )
    .await;
    exchange(
        &backend,
        &frontend,
        DelegationAccepted {
            delegation_id: "report".into(),
        },
        task,
    )
    .await;
    exchange(
        &backend,
        &frontend,
        InteractionRequest {
            delegation_id: "report".into(),
            interaction_id: "period".into(),
            prompt: Some(Prompt::Question("Which quarter?".into())),
        },
        task,
    )
    .await;
    exchange(
        &frontend,
        &backend,
        InteractionResponse {
            delegation_id: "report".into(),
            interaction_id: "period".into(),
            reply: Some(Reply::Answer("Q3".into())),
        },
        task,
    )
    .await;
    exchange(
        &backend,
        &frontend,
        DelegationProgress {
            delegation_id: "report".into(),
            text: "Preparing the chart".into(),
        },
        task,
    )
    .await;
    exchange(
        &backend,
        &frontend,
        InteractionRequest {
            delegation_id: "report".into(),
            interaction_id: "publish".into(),
            prompt: Some(Prompt::ApprovalRequest("Publish the report?".into())),
        },
        task,
    )
    .await;
    // A transcript is conversation context, independent of the pending approval.
    exchange(
        &frontend,
        &backend,
        Transcript {
            text: "yes".into(),
            finalized: true,
        },
        None,
    )
    .await;
    exchange(
        &frontend,
        &backend,
        InteractionResponse {
            delegation_id: "report".into(),
            interaction_id: "publish".into(),
            reply: Some(Reply::Approved(false)),
        },
        task,
    )
    .await;
    exchange(
        &backend,
        &frontend,
        DelegationResult {
            delegation_id: "report".into(),
            outcome: Some(Outcome::Completed(DelegationOutput {
                text: "Private draft ready".into(),
                artifacts: vec![Artifact {
                    uri: "artifact:report-q3".into(),
                    media_type: "application/pdf".into(),
                    name: "Q3.pdf".into(),
                }],
            })),
        },
        task,
    )
    .await;
}

#[tokio::test]
async fn cancellation_targets_one_task_and_leaves_channel_open() {
    let channel = InProcAgentHostChannel::new(2);
    let requester = channel.bind().unwrap();
    let worker = channel.bind().unwrap();
    for id in ["first", "second"] {
        requester
            .send(AgentHostMessage::new(
                id,
                Delegation {
                    delegation_id: "job".into(),
                    task: "Check availability".into(),
                },
            ))
            .await
            .unwrap();
    }
    for id in ["first", "second"] {
        let request = worker.receive().await.unwrap().unwrap();
        assert_eq!(request.conversation_id, id);
        assert_eq!(request.delegation_id(), Some("job"));
        worker
            .send(AgentHostMessage::new(
                id,
                DelegationAccepted {
                    delegation_id: "job".into(),
                },
            ))
            .await
            .unwrap();
    }
    for id in ["first", "second"] {
        assert_eq!(
            requester.receive().await.unwrap().unwrap().conversation_id,
            id
        );
    }
    requester
        .send(AgentHostMessage::new(
            "first",
            CancelDelegation {
                delegation_id: "job".into(),
                reason: "Changed plans".into(),
            },
        ))
        .await
        .unwrap();
    let cancel = worker.receive().await.unwrap().unwrap();
    assert_eq!(cancel.conversation_id, "first");
    assert_eq!(cancel.delegation_id(), Some("job"));
    for (id, outcome) in [
        ("second", Outcome::Completed(DelegationOutput::default())),
        ("first", Outcome::Cancelled("Stopped".into())),
    ] {
        let result = AgentHostMessage::new(
            id,
            DelegationResult {
                delegation_id: "job".into(),
                outcome: Some(outcome),
            },
        );
        worker.send(result.clone()).await.unwrap();
        assert_eq!(requester.receive().await.unwrap().unwrap(), result);
    }
    exchange(
        &worker,
        &requester,
        Notification {
            text: "Your reminder is due".into(),
        },
        None,
    )
    .await;
}

#[test]
fn negative_outcomes_and_decisions_survive_protobuf_encoding() {
    for outcome in [
        Outcome::Rejected("No capacity".into()),
        Outcome::Cancelled("".into()),
        Outcome::Failed(DelegationFailure {
            code: "timeout".into(),
            message: "Timed out".into(),
        }),
    ] {
        let message = AgentHostMessage::from(DelegationResult {
            delegation_id: "task".into(),
            outcome: Some(outcome),
        });
        message.validate().unwrap();
        assert_eq!(
            AgentHostMessage::decode(message.encode_to_vec().as_slice()).unwrap(),
            message
        );
    }
    for reply in [
        Reply::Approved(true),
        Reply::Approved(false),
        Reply::Dismissed(String::new()),
    ] {
        let message = AgentHostMessage::from(InteractionResponse {
            delegation_id: "task".into(),
            interaction_id: "approval".into(),
            reply: Some(reply),
        });
        message.validate().unwrap();
        assert_eq!(
            AgentHostMessage::decode(message.encode_to_vec().as_slice()).unwrap(),
            message
        );
    }
}

#[tokio::test]
async fn invalid_envelopes_never_reach_the_peer() {
    let channel = InProcAgentHostChannel::new(1);
    let sender = channel.bind().unwrap();
    let receiver = channel.bind().unwrap();
    for (message, field) in [
        (
            AgentHostMessage::from(Delegation {
                delegation_id: " ".into(),
                task: "go".into(),
            }),
            "delegation_id",
        ),
        (
            Delegation {
                delegation_id: "x".into(),
                task: "".into(),
            }
            .into(),
            "task",
        ),
        (
            InteractionRequest {
                delegation_id: "x".into(),
                ..Default::default()
            }
            .into(),
            "interaction_id",
        ),
        (
            InteractionResponse {
                delegation_id: "x".into(),
                interaction_id: "y".into(),
                reply: None,
            }
            .into(),
            "reply",
        ),
        (
            DelegationResult {
                delegation_id: "x".into(),
                outcome: None,
            }
            .into(),
            "outcome",
        ),
    ] {
        assert_eq!(
            sender.send(message).await,
            Err(ChannelError::MissingField(field))
        );
    }
    sender.close();
    assert_eq!(receiver.receive().await.unwrap(), None);
}
