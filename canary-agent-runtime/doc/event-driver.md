# Reactive and Proactive Execution

Both modes use the same turn loop. The difference is what happens when no
internal work remains.

| Mode | Behavior |
| --- | --- |
| Reactive (default) | `run_turn` takes a user message directly and returns its outcome. `run_events` consumes at most one event from its source. |
| Proactive | `run_events` opens one turn on the first ready event. That turn stays open between events. `run_turn` remains a one-shot API with no event source. |

```text
wait for ready event -> journal input -> model <-> tools
        ^                                             |
        +------ no work left, same proactive turn ----+
```

In reactive mode, a response with no tool calls and no queued refinements
completes the turn. In proactive mode, the same condition parks the turn in
`wait()` and emits `WaitingForInput`. The turn keeps its ID, journal, and
thread lease while idle. The lease is first acquired after the initial event.
Tool results re-enter the model loop without waiting for an external event.
A queued refinement also wakes an idle turn, without cancelling work in flight.

## Event Sources

Applications register their interests, then start `run_events` once for that
thread. For example, a user-input handler and a timer task can both send
`AgentEvent` values into a bounded Tokio channel. Its receiver implements
`AgentEventSource`; custom sources implement `wait()` instead. No caller
invokes the agent again for each event. There is no polling, built-in timer
scheduler, or automatic model invocation while idle.

```rust,ignore
let config = AgentConfig {
    mode: AgentMode::Proactive,
    ..AgentConfig::default()
};
// Construct the agent with config and pass tx to the registered producers.
let (tx, mut rx) = tokio::sync::mpsc::channel::<AgentEvent>(32);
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
