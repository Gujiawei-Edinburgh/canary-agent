use crate::{
    agent_host_message::Body, delegation_result::Outcome, interaction_request::Prompt,
    interaction_response::Reply, AgentHostMessage, ChannelError,
};

// Keep the same send(payload.into()) API for each protobuf oneof variant.
macro_rules! host_messages {
    ($($name:ident),+ $(,)?) => {
        $(
            impl From<crate::$name> for AgentHostMessage {
                fn from(value: crate::$name) -> Self {
                    Self {
                        body: Some(Body::$name(value)),
                        ..Self::default()
                    }
                }
            }
        )+
    };
}

host_messages!(
    Transcript,
    Delegation,
    DelegationAccepted,
    DelegationProgress,
    CancelDelegation,
    DelegationResult,
    InteractionRequest,
    InteractionResponse,
    Notification,
);

fn required(value: &str, field: &'static str) -> Result<(), ChannelError> {
    if value.trim().is_empty() {
        return Err(ChannelError::MissingField(field));
    }
    Ok(())
}

impl AgentHostMessage {
    /// Address a message when several conversations share an endpoint.
    pub fn new(conversation_id: impl Into<String>, body: impl Into<Self>) -> Self {
        Self {
            conversation_id: conversation_id.into(),
            ..body.into()
        }
    }

    /// Correlate a task within this message's conversation.
    pub fn delegation_id(&self) -> Option<&str> {
        Some(match self.body.as_ref()? {
            Body::Transcript(_) | Body::Notification(_) => return None,
            Body::Delegation(m) => &m.delegation_id,
            Body::DelegationAccepted(m) => &m.delegation_id,
            Body::DelegationProgress(m) => &m.delegation_id,
            Body::CancelDelegation(m) => &m.delegation_id,
            Body::DelegationResult(m) => &m.delegation_id,
            Body::InteractionRequest(m) => &m.delegation_id,
            Body::InteractionResponse(m) => &m.delegation_id,
        })
    }

    /// Check one envelope, including required protobuf oneofs. The host
    /// tracks outstanding tasks and matches replies to pending prompts.
    pub fn validate(&self) -> Result<(), ChannelError> {
        if let Some(id) = self.delegation_id() {
            required(id, "delegation_id")?;
        }
        match self.body.as_ref().ok_or(ChannelError::MissingBody)? {
            Body::Transcript(_) | Body::DelegationAccepted(_) | Body::CancelDelegation(_) => Ok(()),
            Body::Delegation(m) => required(&m.task, "task"),
            Body::DelegationProgress(m) => required(&m.text, "progress.text"),
            Body::Notification(m) => required(&m.text, "notification.text"),
            Body::DelegationResult(m) => match m.outcome.as_ref() {
                Some(Outcome::Completed(output)) => {
                    for artifact in &output.artifacts {
                        required(&artifact.uri, "artifact.uri")?;
                    }
                    Ok(())
                }
                Some(Outcome::Failed(error)) => required(&error.code, "failure.code"),
                Some(Outcome::Rejected(reason)) => required(reason, "rejected"),
                Some(Outcome::Cancelled(_)) => Ok(()),
                None => Err(ChannelError::MissingField("outcome")),
            },
            Body::InteractionRequest(m) => {
                required(&m.interaction_id, "interaction_id")?;
                match m.prompt.as_ref() {
                    Some(Prompt::Question(text) | Prompt::ApprovalRequest(text)) => {
                        required(text, "prompt")
                    }
                    None => Err(ChannelError::MissingField("prompt")),
                }
            }
            Body::InteractionResponse(m) => {
                required(&m.interaction_id, "interaction_id")?;
                match m.reply.as_ref() {
                    Some(Reply::Answer(text)) => required(text, "answer"),
                    Some(Reply::Approved(_) | Reply::Dismissed(_)) => Ok(()),
                    None => Err(ChannelError::MissingField("reply")),
                }
            }
        }
    }
}
