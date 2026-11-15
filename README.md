# Canary Agent

Canary Agent is a Rust library for building agents with tool-assisted workflows. It gives an application a durable conversation, a streaming agent loop, and clear places to add its own functions and policies.

It is intentionally business-agnostic. Your application owns the domain knowledge and user experience; Canary Agent coordinates the conversation and records what happened.

> This project is under active development. Public APIs may change before the first release.

## Core Idea

An application sends user input to an agent. The agent reads and updates a durable thread, talks to a model, and calls only the functions the application has registered.

```mermaid
flowchart LR
    App[Your application]
    Agent[Canary Agent]
    Thread[Durable thread]
    Model[Model]
    Functions[Your functions]

    App --> Agent
    Agent <--> Thread
    Agent <--> Model
    Agent <--> Functions
```

The library does not use skills or embed business logic in the loop. Functions are explicit and registered by the application.

## Durable Conversations

A thread is the durable conversation. It contains turns, and each turn contains append-only factual items from the user, model, tools, or runtime.

```mermaid
flowchart LR
    Thread[Thread]
    Turns[Turns]
    Facts[Factual items]

    Thread --> Turns
    Turns --> Facts
```

For example, user input, an assistant response, a tool call, and its output are all recorded as facts. The current conversation view is derived from this history, so it can be reconstructed, compacted for long-running threads, and traced without guessing.

## Quick Start

The REPL is a local example of using the library with an OpenAI-compatible Chat Completions endpoint. It is not a deployment model.

```bash
export CANARY_AGENT_API_KEY="your-api-key"

cargo run -p canary-agent-repl -- repl \
  --model your-model
```

For another OpenAI-compatible provider, set its endpoint explicitly:

```bash
export CANARY_AGENT_API_KEY="your-api-key"

cargo run -p canary-agent-repl -- repl \
  --base-url https://api.deepseek.com \
  --model deepseek-chat
```

Useful options include:

```text
--thread ID              Resume a specific thread
--state-dir PATH         Change the local state directory
--command-cwd PATH       Working directory for the example command function
--reasoning-effort VALUE Model reasoning-effort setting
```

The example also writes logs and per-thread traces to the state directory:

```text
.canary-agent/
  threads/<thread_id>.json
  traces/<thread_id>.jsonl
  canary-agent.log
```

## Turn Execution

To try an interaction that accepts new messages while the agent is working:

```bash
cargo run -p canary-agent-repl -- repl --model your-model
```

For library integrations, `Agent::open_turn` returns a live
`RunningTurn`. Its cloneable `handle()` accepts `append_input`,
`cancel_operation`, optional `report_progress`, and `resolve_operation` calls.
Use `next_event()` to receive streaming model output and committed history items,
then `wait()` to obtain the terminal outcome. Dropping the turn owner requests
abort; cloned handles alone do not keep an abandoned turn running.

New input supersedes inference while existing tools keep running. Tool acceptance
and completion are separate immutable records. A text response leaves the turn
open; the model closes it using the runtime-provided `end_turn` command once no
operations or unseen inputs remain. `cancel_operation` is also available to the
model and does not compete for ordinary tool capacity.

After a crash, use `Agent::recover_turn`. Started idempotent operations
can retry automatically; other unfinished operations require host reconciliation
through `resolve_operation`. A tool that suspends stays tracked and can be
resolved through the same handle. The REPL does not provide an approval service.
See the [runtime design](doc/agent-runtime.md) for lifecycle
and model-protocol details.

Bidirectional adapters implement `ModelClient::connect` and select
`ModelInteraction::Bidirectional`. Use `open_stream_turn`, feed audio/text through
`TurnHandle::send_input`, and consume `TurnEvent::Session` output. Capture and
playback stay in the host. See [bidirectional sessions](doc/bidirectional-model-sessions.md)
for adapter contracts and reconnect behavior.

The [voice example](examples/voice/README.md) connects its Python IPC bridge to a live
microphone and speaker, with the official Qwen Python SDK over IPC and sandboxed tools:

```bash
cargo run -p voice
```

## Library Usage

An application can assemble the runtime from the provided adapters:

```rust,no_run
use canary_agent_kernel::new_id;
use canary_agent_openai::{ChatCompletionsClient, ModelConfig};
use canary_agent_observability::JsonlTraceCollector;
use canary_agent_runtime::{Agent, AgentConfig, TurnConfig, FunctionRegistry, LocalSessionCoordinator};
use canary_agent_store_json::JsonFileThreadStore;
use std::sync::Arc;

#[tokio::main]
async fn main() -> canary_agent_runtime::Result<()> {
    let state_dir = ".canary-agent";
    let thread_id = new_id("thread");
    let store = Arc::new(JsonFileThreadStore::open(state_dir)?);
    let model = Arc::new(ChatCompletionsClient::new(ModelConfig {
        base_url: "https://api.openai.com/v1".to_string(),
        api_key: std::env::var("CANARY_AGENT_API_KEY").unwrap(),
        model: "your-model".to_string(),
        reasoning_effort: "medium".to_string(),
    }));
    let trace = JsonlTraceCollector::new(state_dir)?;

    let agent = Agent::new(
        AgentConfig::default(),
        store,
        model,
        FunctionRegistry::new(),
        Arc::new(LocalSessionCoordinator::default()),
    )
    .with_trace_collector(trace);

    let mut turn = agent
        .open_turn(&thread_id, "Hello", serde_json::json!({}), TurnConfig::default())
        .await?;
    // The host can append input through turn.handle() while work is running.
    while let Ok(event) = turn.next_event().await {
        let finished = matches!(&event, canary_agent_runtime::TurnEvent::Finished { .. });
        println!("{event:?}");
        if finished { break; }
    }
    let outcome = turn.wait().await?;
    println!("{outcome:?}");
    Ok(())
}
```

## Extension Points

Set `AgentConfig { allow_empty_response: true, ..AgentConfig::default() }` to
accept a completed model response without text or tool calls and leave the turn idle.
Only an accepted `end_turn()` call successfully completes the turn and emits
`TurnEvent::Finished { outcome: TurnOutcome::Completed }`.
The default is `false`. Applications remain responsible for validating task completion;
provider errors, malformed responses, and incomplete streams are still failures.

The runtime is designed to be assembled rather than subclassed.

Goal tracking is application-owned. Goals can remain implicit in conversation and
context history; applications needing structured goal tracking can provide a custom tool.

| Need | Extension point |
| --- | --- |
| Use another model provider | Implement `ModelClient` |
| Add application functions | Register an `AgentFunction` or `SimpleFunction` |
| Apply authorization or auditing around calls | Add `FunctionCallHook` implementations |
| Store threads elsewhere | Implement `ThreadStore` |
| Change context selection or compaction | Implement `ContextBuilder` and `ContextCompactor` |
| Collect trajectory data | Implement `TraceCollector` |
| Change UI or streaming presentation | Map `TurnEvent` in the host |

The built-in functions are deliberately small and scoped to the runtime. Applications add domain behavior through registered functions rather than through skills or hidden business logic in the loop.

## Trajectory Tracing

Tracing is optional. The runtime exposes a provider-neutral `TraceCollector` contract, while `canary-agent-observability` provides `JsonlTraceCollector`.

The JSONL collector writes one file per thread and records the logical trajectory:

- user input
- atomic model responses
- function calls
- committed tool outputs
- suspension and terminal turn status

Trace collection is best-effort and does not change turn correctness. Applications should call the collector's async `flush()` during shutdown so buffered records are written and synchronized to storage.

## Development

Run the workspace checks from the repository root:

```bash
cargo fmt --all
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
