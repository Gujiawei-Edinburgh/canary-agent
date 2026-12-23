# Driving the agent with events

Use `run_turn` for one user message. It returns the final outcome once tool
calls and queued refinements have been processed.

Use `run` for dynamic interests or `run_events` for a single borrowed source. The first supported input opens a turn and
acquires the thread lease. An external event can start work without a user
message. The host chooses which events to deliver.

For example, a host can schedule a wake-up through `timer_tool`. When the
timer expires, the host sends an `AgentEvent::External` to the source.
The agent can then call `get_user_interests_tool` and
`find_interested_things_tool` to decide whether to notify the user.
The application supplies these tools and controls message delivery.

```text
wait for event -> journal input -> model <-> tools
       ^                               |
       +------ no work left -----------+
```

Tool results and queued refinements trigger another iteration immediately.
Once the turn runs out of work, it emits `WaitingForInput` and keeps its ID,
journal, and thread lease. Steering can also wake the idle turn.

## Migrating existing callers

Remove the `mode` field from agent configuration and runtime policy literals.
Older JSON specs still load. Serializing them again omits the field, so
recomputing a digest for a spec that explicitly stored it can change the digest.

If you previously used `run_events` for a single event, supply a source that
closes after that event or use `run_turn` for user text. An open source keeps
the call pending. Read responses through `on_event` because normal source
closure returns `TurnOutcome::CompletedWithoutMessage`.

## Registering interests

An Agent can execute multiple threads concurrently. Each active thread owns
one ExecutionCore with a private event registry, model session and cancellation
signal. The runtime reserves the thread ID before calling the configuration
closure. Calling `abort` while waiting for the first event releases that
reservation. Steering becomes available once the first input arrives.

```rust,ignore
let (user_tx, users) = tokio::sync::mpsc::channel::<UserInput>(32);
let (timer_tx, timers) = tokio::sync::mpsc::channel::<AgentEvent>(8);
// The application moves the senders into its producers.
let outcome = agent.run(
    "thread-id",
    serde_json::Value::Null,
    |interests| {
        interests.register_input(users)?;
        interests.register(timers)?;
        Ok(())
    },
    |event| println!("{event:?}"),
).await?;
```

Use `register_input` for text, audio and video. A supported frame can start
a live turn without a text prompt. The Agent waits for a generation trigger
after forwarding the frame. See [live input and output](model-drivers.md#live-input-and-output).

Both registration methods return a `Registration`. Transfer a clone of the
`InterestHandle` to another task to add sources or call
`interests.unregister(id)` while running. The owner processes changes
in FIFO order. Each call confirms local queue admission. A full control
queue (256 pending changes) or a closed execution returns an error. Removing
a stale ID has no effect. Removal cannot retract an already delivered event.

Each handle keeps the control interest open, including while there are no
other sources. Drop all handles to allow the execution to finish after the
last source closes. The configuration closure above drops its handle on return.

A recurring `AgentEventSource` waits again after each delivery. Returning
`Ok(None)` retires only that source. Cancellation takes priority. During
inference and tools the core drives runtime operations and registration
changes. User media continues to stream, and user text enters the steering
queue. Sources added through `register` wait until the turn is idle. Steering wins a tie with
an application input when the turn parks.

An event contains either user text or an external `source`, `name`, and JSON
`payload`. All events are routed to the thread passed to the execution.
External observations are journaled
and traced as external facts; the request adapter receives their structured
envelope in a user-role message because the chat protocol has no external
event role. The host decides which inputs are trusted or appropriate to send.

Events are handled sequentially. Execution limits reset when an idle turn
wakes, not on each tool result or on steering already queued during an active
pass. Token usage is committed when the turn parks and totals are emitted when
it ends.

Closing all input and control interests completes the turn. Explicit abort,
failure, or suspension can also end it. Closing before first input creates no turn.
With the channel adapter, drop all senders to drain queued source events and
then stop. Channel admission is in-memory, not a durability acknowledgment.
Recovery and suspension resolution remain explicit host actions.
