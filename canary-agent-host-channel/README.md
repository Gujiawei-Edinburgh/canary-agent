# Canary Agent Host Channel

An `AgentHostChannel` connects two application hosts. Each host calls
`bind()` once and uses its own `AgentHostEndpoint` to send and receive
messages. Either host can initiate a delegation.

```rust
use canary_agent_host_channel::{
    agent_host_message::Body, AgentHostChannel, AgentHostMessage, Delegation,
    DelegationAccepted, InProcAgentHostChannel, Transcript,
};

# #[tokio::main(flavor = "current_thread")]
# async fn main() -> Result<(), canary_agent_host_channel::ChannelError> {
let channel = InProcAgentHostChannel::new(32);
let frontend = channel.bind()?;
let backend = channel.bind()?;

frontend.send(AgentHostMessage::new("chat-7", Transcript {
    text: "Prepare the report".into(),
    finalized: true,
})).await?;
frontend.send(AgentHostMessage::new("chat-7", Delegation {
    delegation_id: "job-1".into(),
    task: "Prepare a draft of the quarterly report".into(),
})).await?;

let update = backend.receive().await?.unwrap();
assert!(matches!(update.body, Some(Body::Transcript(_))));

let request = backend.receive().await?.unwrap();
if let Some(Body::Delegation(task)) = request.body {
    // The backend host has decided to take responsibility for this task.
    backend.send(AgentHostMessage::new(request.conversation_id, DelegationAccepted {
        delegation_id: task.delegation_id,
    })).await?;
}

let accepted = frontend.receive().await?.unwrap();
assert!(matches!(accepted.body, Some(Body::DelegationAccepted(_))));
assert_eq!(accepted.delegation_id(), Some("job-1"));
# Ok(())
# }
```

## Endpoint lifetime

- Each in-process channel represents one connection. The first endpoint can
  queue messages before the peer binds. A third bind returns `AlreadyBound`.
  Create a fresh channel for a new connection.
- After both binds the endpoints own the connection. Dropping the channel
  leaves them connected. Dropping a partially bound channel drops its unbound peer.
- `bind()` returns `Arc<dyn AgentHostEndpoint>`. Clone it for concurrent producers.
  Use one receive loop per host. Concurrent readers divide the messages among them.
- Each direction has its own bounded FIFO queue. Capacity counts messages.
  A full queue suspends the sender until space opens or the connection closes.
  Send success means local admission. The peer sends `DelegationAccepted` when
  it takes responsibility for a task.
- Calling `close()` on either endpoint stops new sends in both directions.
  Each receiver drains its queue and then returns `Ok(None)`. Dropping the last
  reference to an endpoint also lets its peer drain messages already sent.

## Host protocol

[channel.proto](proto/canary/agent/host/v1/channel.proto) defines the v1 envelope.
Use `AgentHostMessage::new(conversation_id, body)` for a named conversation or
`body.into()` for the default conversation. Each host maps the conversation to
its own local state.

| Message | Meaning |
| --- | --- |
| `Transcript` | Partial or final transcript. The backend host owns buffering and decides when to submit a batch for steering. |
| `Delegation` | Request work with a fresh delegation ID and task description. |
| `DelegationAccepted` | The receiving host has accepted the task. |
| `DelegationProgress` | A nonterminal update about an accepted task. |
| `InteractionRequest` | Ask a question or request approval for a specific action. |
| `InteractionResponse` | Supply an answer, approve, deny, or dismiss the prompt. |
| `CancelDelegation` | Request cancellation of one task while keeping the connection open. |
| `DelegationResult` | Report completion, failure, cancellation, or rejection. Completion can include text and artifact references. |
| `Notification` | Deliver an unsolicited update, such as a reminder, outside a task. |

### Correlation and ownership

The requesting host chooses a delegation ID unique within the conversation
across both peers. The receiving host can reject the task immediately or
accept it, send progress and ask for input. It owns the terminal result.
Cancellation can race completion. Wait for the result to learn which occurred.
Connection loss alone leaves the outcome unknown.

Each prompt has a fresh interaction ID within the task. A host should match
the conversation, delegation, interaction ID and expected reply type before
acting, and ignore stale or duplicate replies. Only an explicit positive
approval for a pending approval request expresses consent. A transcript or
free-text answer cannot grant approval. Authorization and access to artifact
references remain host responsibilities.

`AgentHostMessage::validate()` checks the shape of one message. In-process
endpoints call it before enqueueing. Hosts track task state, handle duplicate
requests and decide what to persist. The channel has no dependency on Agent,
its journal, tools, or execution core.

Cargo generates Rust types with Prost and a vendored protobuf compiler.
In-process endpoints move the generated values directly. Other languages
can generate bindings from the same schema. Preserve existing field numbers
when extending the protocol.
