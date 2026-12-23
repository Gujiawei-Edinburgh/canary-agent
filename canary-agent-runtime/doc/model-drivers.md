# Model drivers and turn execution

`Agent::new` wraps an existing `ModelClient` in a `RequestResponseDriver`.
Each generation calls `stream_complete`. To supply a persistent connection,
pass a `LiveSessionDriver` to `Agent::new_with_driver`.

```rust,ignore
let driver = Arc::new(LiveSessionDriver::new(client));
let agent = Agent::new_with_driver(
    config, store, driver, functions, coordinator,
);
```

The application implements `LiveSessionClient::connect` for its provider.
The returned `LiveSession` has independent `LiveSender` and `LiveReceiver`
halves. The driver polls them concurrently, so a stalled write still allows
audio output and cancellation. The adapter handles authentication, framing,
codecs, and provider IDs. See the [in-memory adapter and tests](../src/agent_loop/driver_tests.rs).

## Session lifetime

Each active thread owns one ExecutionCore and starts one driver future on admission. `run_turn` closes
the session on completion. `run` or `run_events` waits for the first source event,
then keeps the session open across tool calls and idle waits. Each active
thread gets independent channels and a fresh invocation of `ModelDriver::run`.
A long-lived connection can serve multiple generations in that execution.

The turn owner polls the driver, cancellation and pending tool futures.
Dropping the execution drops them together. Hooks, context construction and
storage commits are still awaited sequentially. A slow hook or commit can
delay transport progress. Application callbacks should return promptly.

## Driver contract

1. Read `ModelCommand::Generate { id, request }` from `ModelIo::commands`.
   Each request is a complete context projection, including committed tool
   results. Stateful providers should map it to the changes needed on the
   connection. Generation IDs are unique within the current execution.
2. Emit zero or more `ModelEvent::Stream` events followed by exactly one
   `ModelEvent::Completed` with the same ID. Only a completed response can
   request tools. A mismatched ID fails the turn. The executor admits one
   generation at a time and owns tool execution, limits, usage and persistence.
3. Keep the driver running between generations. Return an error on connection
   loss. An unexpected return closes the session. Buffered events drain first.
   A running tool can finish and record its result before the next generation
   fails. Recovery opens a new driver. There is no automatic transport replay.

## Live input and output

Register a bounded `mpsc::Receiver<UserInput>` through
`InterestHandle::register_input` during `Agent::run` or later using a cloned
handle. Send `UserInput::Text`, `UserInput::Audio` or `UserInput::Video` on
the corresponding sender. Text starts or wakes a turn. During a generation
or tool call, the Agent queues text for the next iteration boundary. In both
cases it commits text to the journal before generating from that input.

A supported audio or video frame can open a turn. The Agent commits a
`MediaInputStarted` marker with the modality, opens the live session and
queues the first frame once. It then waits for input. Frames alone do not
issue `Generate`. An autonomous driver can start generation zero with
`ModelEvent::Started { id: 0 }`. Other drivers wait for a trigger such as
text, steering or an external event. Keep the input source or registration
handle open while listening for a response.

The execution core checks media against the driver's `ModelCapabilities`.
An unsupported opening frame produces `TurnStateEvent::InputRejected` and
leaves the execution waiting without creating a turn. During an active turn,
frames can reach the driver during generation, tool execution and idle waits.
The adapter defines the encoding. Unsupported media and a full command
queue produce `InputRejected`. A successful channel send confirms local
queue admission only. The bounded command channel reserves space for
generation. The output channel applies backpressure to the driver. The
request adapter also buffers synchronous callbacks from a single provider poll.

The journal and trace contain only the opening modality for the media stream.
If recovery finds a running turn with just this marker, it records an abort.
The caller can then start a fresh turn. Once text, an external event or a
model response is committed, the usual recovery rules apply.

`ModelEvent::Output` forwards audio and transcripts as
`TurnModelEvent::SessionOutput`, including during tools and idle waits.
Applications with exhaustive matches on `TurnModelEvent` must handle this
variant. Session media and transcripts are transient. They neither append
journal items nor trigger a new generation automatically. Use a host event
or steering for a durable input, and avoid submitting the same utterance twice.

## Provider-initiated generations

A live driver advertising `autonomous` can emit `ModelEvent::Started { id }`
while the turn is idle. Both explicit and provider-initiated generations
share one counter, starting at zero. After `Generate { id: 0, .. }` completes,
the next provider start uses ID 1. The adapter maps native IDs into this
sequence. The runtime waits for matching stream and completion events without
sending a duplicate request. A concurrent, unsupported or out-of-sequence
start fails the turn. Tool calls, usage and completed responses follow the
usual journal path. Live input frames stay transient.

## Readiness

The execution core indexes interests in an intrusive red-black tree. Insertion
and removal cost O(log N). Each interest carries a second link for its FIFO
ready list. A wake coalesces duplicates and enqueues the link in O(1).
The owner checks a fixed number of eligible list heads and accesses the
operation by slot. Dormant interests need no polling. The owner yields after
a bounded number of polls without delivery.

Unregistering removes pending readiness and invalidates outstanding wakers.
The registry and live connection last for one execution. Recovery uses a
fresh core and the committed journal. Applications reestablish their sources.
