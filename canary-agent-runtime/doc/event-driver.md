# Driving the agent with events

Use `run_turn` for one user message. It returns the final outcome once tool
calls and queued refinements have been processed.

Use `run_events` to listen to a source. The first event opens a turn and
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

## Event Sources

Applications register their interests, then start `run_events` once for that
thread. For example, a user-input handler and a timer task can both send
`AgentEvent` values into a bounded Tokio channel. Its receiver implements
`AgentEventSource`; custom sources implement `wait()` instead. No caller
invokes the agent again for each event. There is no polling, built-in timer
scheduler, or automatic model invocation while idle.

```rust,ignore
let (tx, mut rx) = tokio::sync::mpsc::channel::<AgentEvent>(32);
// Move tx into the host's producers. The last sender dropping closes the source.
let outcome = agent
    .run_events("thread-id", serde_json::Value::Null, &mut rx, |event| {
        println!("{event:?}");
    })
    .await?;
```

An event contains either user text or an external `source`, `name`, and JSON
`payload`. All events are routed to the thread passed to `run_events`.
External observations are journaled
and traced as external facts; the request adapter receives their structured
envelope in a user-role message because the chat protocol has no external
event role. The host decides which inputs are trusted or appropriate to send.

Events are handled sequentially. Execution limits reset when an idle turn
wakes, not on each tool result or on steering already queued during an active
pass. Token usage is committed when the turn parks and totals are emitted when
it ends.

Source closure completes the turn; explicit abort, failure, or suspension
can also end it. A source that closes before the first event creates no turn.
With the channel adapter, drop all senders to drain queued source events and
then stop. Channel admission is in-memory, not a durability acknowledgment.
Recovery and suspension resolution remain explicit host actions.
