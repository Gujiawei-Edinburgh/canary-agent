use crate::events::{Suspension, Thread, ToolResult, TurnId, TurnItemKind, TurnStatus};
use crate::model::ModelFunctionCall;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OperationStatus {
    Running,
    CancellationRequested,
    Suspended,
    Indeterminate,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActiveOperation {
    pub call_id: String,
    pub name: String,
    pub operation_id: String,
    pub status: OperationStatus,
    pub progress: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PendingSuspension {
    pub suspension: Suspension,
    pub turn_id: TurnId,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletedFunctionCall {
    pub call_id: String,
    pub name: String,
    pub output: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ChatMessage {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        continuation: Option<crate::model::ModelContinuation>,
        content: Option<String>,
        tool_calls: Vec<ModelFunctionCall>,
    },
    Tool {
        tool_call_id: String,
        name: String,
        content: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ThreadProjection {
    pub active_operations: BTreeMap<String, ActiveOperation>,
    pub conversation: Vec<ChatMessage>,
    pub pending_suspension: Option<PendingSuspension>,
    pub completed_function_results: Vec<CompletedFunctionCall>,
    pub last_assistant_message: Option<String>,
    pub latest_turn_id: Option<TurnId>,
    pub active_turn_id: Option<TurnId>,
}

impl ThreadProjection {
    pub fn from_thread(thread: &Thread) -> Self {
        let mut projection = Self {
            latest_turn_id: thread.turns.last().map(|turn| turn.id.clone()),
            active_turn_id: thread
                .turns
                .iter()
                .rev()
                .find(|turn| matches!(turn.status, TurnStatus::Running))
                .map(|turn| turn.id.clone()),
            ..Self::default()
        };

        for turn in &thread.turns {
            for item in &turn.items {
                match &item.kind {
                    TurnItemKind::InputTranscript { text, .. } => {
                        projection.conversation.push(ChatMessage::User {
                            content: text.clone(),
                        });
                    }
                    TurnItemKind::ModelSessionSuspended { suspension, .. } => {
                        projection.pending_suspension = Some(PendingSuspension {
                            suspension: suspension.clone(),
                            turn_id: turn.id.clone(),
                        });
                    }
                    TurnItemKind::ModelSessionOpened { .. } => {
                        if projection
                            .pending_suspension
                            .as_ref()
                            .is_some_and(|pending| {
                                pending.suspension.kind
                                    == crate::events::SuspensionKind::ModelConnection
                            })
                        {
                            projection.pending_suspension = None;
                        }
                    }
                    TurnItemKind::ToolAccepted {
                        call_id,
                        name,
                        operation_id,
                    } => {
                        projection.active_operations.insert(
                            operation_id.clone(),
                            ActiveOperation {
                                call_id: call_id.clone(),
                                name: name.clone(),
                                operation_id: operation_id.clone(),
                                status: OperationStatus::Running,
                                progress: None,
                            },
                        );
                        projection.conversation.push(ChatMessage::Tool {
                            tool_call_id: call_id.clone(), name: name.clone(),
                            content: serde_json::json!({"status":"accepted", "operation_id":operation_id}),
                        });
                    }
                    TurnItemKind::ToolProgress {
                        operation_id,
                        progress,
                    } => {
                        if let Some(operation) = projection.active_operations.get_mut(operation_id)
                        {
                            operation.progress = Some(progress.clone());
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::ToolCompleted {
                        call_id,
                        name,
                        operation_id,
                        result,
                    } => {
                        projection.active_operations.remove(operation_id);
                        if let ToolResult::Success { output } = result {
                            projection
                                .completed_function_results
                                .push(CompletedFunctionCall {
                                    call_id: call_id.clone(),
                                    name: name.clone(),
                                    output: output.clone(),
                                });
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::ToolCancellationRequested { operation_id } => {
                        if let Some(operation) = projection.active_operations.get_mut(operation_id)
                        {
                            operation.status = OperationStatus::CancellationRequested;
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::ToolIndeterminate { operation_id, .. } => {
                        if let Some(operation) = projection.active_operations.get_mut(operation_id)
                        {
                            operation.status = OperationStatus::Indeterminate;
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::ToolSuspended { operation_id, .. } => {
                        if let Some(operation) = projection.active_operations.get_mut(operation_id)
                        {
                            operation.status = OperationStatus::Suspended;
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::ToolResumed { operation_id } => {
                        if let Some(operation) = projection.active_operations.get_mut(operation_id)
                        {
                            operation.status = OperationStatus::Running;
                        }
                        projection.push_runtime_event(&item.kind);
                    }
                    TurnItemKind::TurnOpened
                    | TurnItemKind::MediaInputStarted { .. }
                    | TurnItemKind::ModelInputStarted { .. }
                    | TurnItemKind::ModelInputEnded { .. }
                    | TurnItemKind::ModelInputCommitted { .. }
                    | TurnItemKind::ModelResponseStarted { .. }
                    | TurnItemKind::ModelResponseFinished { .. }
                    | TurnItemKind::ModelItemReceived { .. }
                    | TurnItemKind::ModelUsageReported { .. }
                    | TurnItemKind::InferenceStarted { .. }
                    | TurnItemKind::InferenceInterrupted { .. } => {}
                    TurnItemKind::UserInput { text, response_to } => {
                        projection.conversation.push(ChatMessage::User {
                            content: text.clone(),
                        });
                        if let Some(response_to) = response_to {
                            if projection
                                .pending_suspension
                                .as_ref()
                                .is_some_and(|suspension| suspension.suspension.id == *response_to)
                            {
                                projection.pending_suspension = None;
                            }
                        } else if projection
                            .pending_suspension
                            .as_ref()
                            .is_none_or(|pending| {
                                pending.suspension.kind
                                    != crate::events::SuspensionKind::ModelConnection
                            })
                        {
                            projection.pending_suspension = None;
                        }
                    }
                    TurnItemKind::ExternalEvent { .. } => projection.push_runtime_event(&item.kind),
                    TurnItemKind::ModelResponse {
                        continuation,
                        text,
                        function_calls,
                    } => {
                        if let Some(text) = text {
                            projection.last_assistant_message = Some(text.clone());
                        }
                        projection.conversation.push(ChatMessage::Assistant {
                            continuation: continuation.clone(),
                            content: text.clone(),
                            tool_calls: function_calls.clone(),
                        });
                    }
                    TurnItemKind::ToolOutput {
                        call_id,
                        name,
                        result,
                    } => {
                        if projection
                            .pending_suspension
                            .as_ref()
                            .and_then(|pending| pending.suspension.payload.get("call_id"))
                            .and_then(Value::as_str)
                            == Some(call_id.as_str())
                        {
                            projection.pending_suspension = None;
                        }
                        match result {
                            ToolResult::Success { output } => {
                                projection
                                    .completed_function_results
                                    .push(CompletedFunctionCall {
                                        call_id: call_id.clone(),
                                        name: name.clone(),
                                        output: output.clone(),
                                    });
                                projection.conversation.push(ChatMessage::Tool {
                                    tool_call_id: call_id.clone(),
                                    name: name.clone(),
                                    content: output.clone(),
                                });
                            }
                            ToolResult::Error { error } => {
                                projection.conversation.push(ChatMessage::Tool {
                                    tool_call_id: call_id.clone(),
                                    name: name.clone(),
                                    content: Value::String(error.clone()),
                                });
                            }
                            ToolResult::Aborted { reason } => {
                                projection.conversation.push(ChatMessage::Tool {
                                    tool_call_id: call_id.clone(),
                                    name: name.clone(),
                                    content: Value::String(format!(
                                        "tool execution aborted: {reason}"
                                    )),
                                });
                            }
                        }
                    }
                    TurnItemKind::SuspensionCreated { suspension } => {
                        projection.pending_suspension = Some(PendingSuspension {
                            suspension: suspension.clone(),
                            turn_id: turn.id.clone(),
                        });
                    }
                    TurnItemKind::FunctionCallStarted { .. } => {}
                    TurnItemKind::TurnFailed { .. } | TurnItemKind::TurnAborted { .. } => {}
                }
            }
        }

        projection
    }

    fn push_runtime_event(&mut self, kind: &TurnItemKind) {
        self.conversation.push(ChatMessage::User {
            content: serde_json::json!({"source":"runtime", "event":kind}).to_string(),
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::events::{
        Thread, ToolResult, Turn, TurnItem, TurnItemKind, TurnItemSource, TurnStatus,
    };
    use crate::model::ModelFunctionCall;
    use serde_json::json;

    use super::{ChatMessage, ThreadProjection};

    #[test]
    fn tracks_pending_suspension() {
        let mut thread = Thread::new("t");
        let mut first_turn = Turn::new();
        first_turn.push_item(TurnItem::new(
            TurnItemSource::Runtime,
            TurnItemKind::SuspensionCreated {
                suspension: crate::events::Suspension {
                    id: "r1".to_string(),
                    kind: crate::events::SuspensionKind::UserInput,
                    payload: json!({ "prompt": "Which one?" }),
                },
            },
        ));
        thread.turns.push(first_turn);
        assert!(ThreadProjection::from_thread(&thread)
            .pending_suspension
            .is_some());

        let mut second_turn = Turn::new();
        second_turn.push_item(TurnItem::new(
            TurnItemSource::User,
            TurnItemKind::UserInput {
                text: "A".to_string(),
                response_to: Some("r1".to_string()),
            },
        ));
        thread.turns.push(second_turn);
        assert!(ThreadProjection::from_thread(&thread)
            .pending_suspension
            .is_none());
    }

    #[test]
    fn projects_function_call_and_tool_output_as_structured_messages() {
        let mut thread = Thread::new("t");
        let mut turn = Turn::new();
        turn.push_item(TurnItem::new(
            TurnItemSource::Model,
            TurnItemKind::ModelResponse {
                continuation: None,
                text: None,
                function_calls: vec![ModelFunctionCall {
                    call_id: "call_1".to_string(),
                    name: "exec_command".to_string(),
                    arguments: json!({ "cmd": "ls" }),
                }],
            },
        ));
        turn.push_item(TurnItem::new(
            TurnItemSource::Tool,
            TurnItemKind::ToolOutput {
                call_id: "call_1".to_string(),
                name: "exec_command".to_string(),
                result: ToolResult::Success {
                    output: json!({ "stdout": "src\n" }),
                },
            },
        ));
        thread.turns.push(turn);

        let projection = ThreadProjection::from_thread(&thread);
        assert!(matches!(
            &projection.conversation[0],
            ChatMessage::Assistant { tool_calls, .. }
                if tool_calls.len() == 1 && tool_calls[0].call_id == "call_1"
        ));
        assert!(matches!(
            &projection.conversation[1],
            ChatMessage::Tool { tool_call_id, content, .. }
                if tool_call_id == "call_1" && content == &json!({ "stdout": "src\n" })
        ));
    }

    #[test]
    fn projects_aborted_tool_output_as_a_tool_message() {
        let mut thread = Thread::new("t");
        let mut turn = Turn::new();
        turn.push_item(TurnItem::new(
            TurnItemSource::Model,
            TurnItemKind::ModelResponse {
                continuation: None,
                text: None,
                function_calls: vec![ModelFunctionCall {
                    call_id: "call_1".to_string(),
                    name: "exec_command".to_string(),
                    arguments: json!({ "cmd": "sleep 10" }),
                }],
            },
        ));
        turn.push_item(TurnItem::new(
            TurnItemSource::Tool,
            TurnItemKind::ToolOutput {
                call_id: "call_1".to_string(),
                name: "exec_command".to_string(),
                result: ToolResult::Aborted {
                    reason: "turn aborted by caller".to_string(),
                },
            },
        ));
        thread.turns.push(turn);

        let projection = ThreadProjection::from_thread(&thread);
        assert!(matches!(
            &projection.conversation[1],
            ChatMessage::Tool { content, .. }
                if content == &json!("tool execution aborted: turn aborted by caller")
        ));
    }

    #[test]
    fn groups_consecutive_function_calls_into_one_assistant_message() {
        let mut thread = Thread::new("t");
        let mut turn = Turn::new();
        turn.push_item(TurnItem::new(
            TurnItemSource::Model,
            TurnItemKind::ModelResponse {
                continuation: None,
                text: None,
                function_calls: ["call_1", "call_2"]
                    .into_iter()
                    .map(|call_id| ModelFunctionCall {
                        call_id: call_id.to_string(),
                        name: "exec_command".to_string(),
                        arguments: json!({ "cmd": "ls" }),
                    })
                    .collect(),
            },
        ));
        thread.turns.push(turn);

        let projection = ThreadProjection::from_thread(&thread);
        assert_eq!(projection.conversation.len(), 1);
        assert!(matches!(
            &projection.conversation[0],
            ChatMessage::Assistant { tool_calls, .. } if tool_calls.len() == 2
        ));
    }

    #[test]
    fn answered_suspended_turn_is_not_active() {
        let mut thread = Thread::new("t");
        let mut waiting_turn = Turn::new();
        waiting_turn.set_status(TurnStatus::Suspended);
        waiting_turn.push_item(TurnItem::new(
            TurnItemSource::Runtime,
            TurnItemKind::SuspensionCreated {
                suspension: crate::events::Suspension {
                    id: "r1".to_string(),
                    kind: crate::events::SuspensionKind::UserInput,
                    payload: json!({ "prompt": "Which one?" }),
                },
            },
        ));
        thread.turns.push(waiting_turn);

        let mut response_turn = Turn::new();
        response_turn.set_status(TurnStatus::Completed);
        response_turn.push_item(TurnItem::new(
            TurnItemSource::User,
            TurnItemKind::UserInput {
                text: "the first one".to_string(),
                response_to: Some("r1".to_string()),
            },
        ));
        thread.turns.push(response_turn);

        let projection = ThreadProjection::from_thread(&thread);
        assert_eq!(projection.active_turn_id, None);
    }
}
