# Canary Agent Host

`AgentHost<R>` owns an Agent, a role and one bound channel endpoint. The Agent
does the reasoning and executes tools. The role interprets peer messages.
The host applies the resulting actions and supervises the active threads.

```rust
use canary_agent_host::{AgentHost, AgentRole, HostAction, Result};
use canary_agent_host_channel::{
    agent_host_message::Body, AgentHostChannel, AgentHostMessage, InProcAgentHostChannel,
};
use canary_agent_runtime::Agent;

// A minimal policy for a trusted peer. The application supplies the local thread.
struct WorkerRole {
    thread_id: String,
}

impl AgentRole for WorkerRole {
    fn handle_message(&mut self, message: AgentHostMessage) -> Result<Vec<HostAction>> {
        let conversation_id = message.conversation_id;
        Ok(match message.body {
            Some(Body::Delegation(delegation)) => vec![HostAction::StartTask {
                thread_id: self.thread_id.clone(),
                conversation_id,
                delegation,
            }],
            Some(Body::CancelDelegation(cancel)) => vec![HostAction::CancelTask {
                conversation_id,
                delegation_id: cancel.delegation_id,
            }],
            _ => Vec::new(),
        })
    }
}

# async fn serve(agent: Agent) -> Result<()> {
let channel = InProcAgentHostChannel::new(32);
let peer = channel.bind()?;
let role = WorkerRole { thread_id: "worker".into() };
let host = AgentHost::new(agent, role, channel.bind()?);
let shutdown = host.shutdown_handle();
let running = tokio::spawn(host.run());

// The other host owns peer and can send delegations while this host runs.
# drop(peer);
shutdown.shutdown();
running.await.unwrap()?;
# Ok(())
# }
```

## Local user input

Prepare a handle for each local input thread before starting the host. The
application can then attach or remove sources while the host runs. Each source
sends `HostEvent` values, the host crate's name for the runtime's `UserInput`.

```rust
use canary_agent_host::{AgentHost, AgentRole, HostEvent};
use tokio::sync::mpsc;

# async fn serve<R: AgentRole + 'static>(mut host: AgentHost<R>) -> canary_agent_runtime::Result<()> {
let handle = host.handle("conversation");
let running = tokio::spawn(host.run());
let (interest_tx, interest_rx) = mpsc::channel(32);
let registration = handle.submit(interest_rx).await?;
interest_tx.send(HostEvent::Text("Hello".into())).await.unwrap();
# drop(interest_tx);
# drop(handle);
# Ok(())
# }
```

Clone the handle to share it between producers. Call
`handle.unregister(registration)` to stop listening to a source. Dropping
all handles lets the thread finish when its remaining sources close.
Registration and channel sends only confirm local queue admission.
The Agent journals text, including text received during a tool call at the
next iteration boundary. `HostEvent::Audio` and `HostEvent::Video` can open a
turn when the driver supports the modality. The first frame starts the live
session and the Agent waits for a provider response or another trigger such
as text. Frame bytes stay transient. Observe `TurnStateEvent::InputRejected`
for rejected input.
Local input stays on this thread. The channel endpoint carries peer messages.

## Message handling

The host calls `handle_message` sequentially. A role can retain state between
calls, such as a separate transcript buffer per conversation. Return an empty
vector while collecting updates. When a batch is ready, return
`HostAction::Steer { thread_id, text }`. The Agent records steering at its next
iteration boundary. The host continues processing messages while it waits for
the recording receipt. See the [integration tests](tests/host.rs) for an example.

The role chooses the local thread and authorizes any requested work. A peer
message alone cannot invoke an Agent API. Use `SendMessage` for policy replies
such as a rejected request or a notification. A role error terminates the host.

## Executing actions

- `RunTurn` runs one local input. `Run` registers application interests for an
  event-driven execution. Use `with_startup_action` to configure these before
  the first peer message. Local output stays with the application.
- `StartTask` accepts a delegation, runs its task text as a single input on
  the selected thread, and returns the final answer to the peer. The host
  rejects a busy thread and ignores duplicate active delegation IDs within a
  conversation. The role must check that the task and sharing its result are
  permitted. Raw execution errors stay local.
- `CancelTask` addresses a running task by conversation and delegation ID.
  `Abort` and `Steer` address an active local thread.
- `Resume` continues a suspended turn after the application has checked the
  interaction and authorized the resolution. A suspended delegation keeps its
  correlation until resumption. Cancellation of a running turn cannot resolve
  a suspended operation.
- `Recover` invokes the Agent's journal recovery. Task routing, role buffers and
  pending sends live in memory. An application needing recovery across host
  restarts must persist its own correlation and deduplication state.

Use `with_observer` to receive `HostObservation` values for local stream events, finished executions,
confirmed steering and rejected actions. Keep the observer and role callbacks
short. They run on the same task as the host loop.

## Lifecycle

Agent futures, steering receipts, endpoint receives and FIFO sends are polled
concurrently. No per-turn tasks are detached. A blocked send leaves input
and cancellation live. The host returns `HostError::OutboxFull` if 256 sends
are already pending and another is requested.

Signal `shutdown_handle().shutdown()` and await `run()` for cooperative shutdown.
Shutdown, a closed peer or a fatal host error closes the endpoint, aborts
active executions and drives them to completion so the Agent can commit the
outcomes. Unsent replies are dropped. Dropping the run future directly skips
this graceful cleanup.
