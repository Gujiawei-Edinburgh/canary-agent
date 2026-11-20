use canary_agent_kernel::TurnStatus;
use canary_agent_runtime::{
    Agent, AgentError, Result, ThreadStore, TurnModelEvent, TurnOutcome, TurnStateEvent,
    TurnStreamEvent,
};
use canary_agent_store_json::JsonFileThreadStore;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use tokio::sync::mpsc;

pub async fn run(agent: Agent, store: Arc<JsonFileThreadStore>, thread_id: String) -> Result<()> {
    println!("thread: {thread_id}");
    println!(
        "Enter refinements while the agent is working. /quit exits; Ctrl+C aborts a running turn."
    );
    // A dedicated OS thread avoids Tokio stdin's uncancellable blocking read
    // keeping runtime shutdown alive after Ctrl+C.
    let (sender, mut input) = mpsc::channel(16);
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if sender.blocking_send(line).is_err() {
                break;
            }
        }
    });
    let result = run_interactions(&agent, &store, &thread_id, &mut input).await;
    if let Ok(thread) = store.load(&thread_id).await {
        println!("\nthread token usage: {}", thread.token_usage);
    }
    result
}

async fn run_interactions(
    agent: &Agent,
    store: &JsonFileThreadStore,
    thread_id: &str,
    input: &mut mpsc::Receiver<io::Result<String>>,
) -> Result<()> {
    let mut recovery = match store.load(thread_id).await {
        Ok(thread) => thread
            .turns
            .last()
            .is_some_and(|turn| turn.status == TurnStatus::Running),
        Err(AgentError::ThreadNotFound(_)) => false,
        Err(error) => return Err(error),
    };
    let mut pending_input = None;
    loop {
        let initial = if recovery {
            recovery = false;
            println!("[recovering turn]");
            None
        } else {
            print!("> ");
            io::stdout().flush()?;
            let line = if let Some(line) = pending_input.take() {
                line
            } else {
                tokio::select! {
                    signal = tokio::signal::ctrl_c() => { signal?; return Ok(()); }
                    line = input.recv() => match line { Some(line) => line?, None => return Ok(()) },
                }
            };
            if matches!(line.trim(), "/quit" | "/exit") {
                return Ok(());
            }
            if line.trim().is_empty() {
                continue;
            }
            Some(line)
        };
        let mut exit = false;
        let mut display = TurnDisplay::new(io::stdout());
        let mut display_error = None;
        let mut input_error = None;
        let outcome = {
            let turn = async {
                let on_event = |event| {
                    if display_error.is_none() {
                        display_error = display.render(event).err();
                    }
                };
                match initial {
                    Some(line) => {
                        agent
                            .run_turn(thread_id, line, serde_json::json!({}), on_event)
                            .await
                    }
                    None => agent.recover_turn(thread_id, on_event).await,
                }
            };
            tokio::pin!(turn);
            loop {
                tokio::select! {
                    // Poll the turn first so it registers before accepting steering.
                    biased;
                    result = &mut turn => break result,
                    signal = tokio::signal::ctrl_c() => {
                        input_error = signal.err();
                        abort_active_turn(agent, thread_id)?;
                        break turn.await;
                    }
                    line = input.recv(), if pending_input.is_none() => match line {
                        Some(Ok(line)) if matches!(line.trim(), "/quit" | "/exit") => {
                            exit = true;
                            abort_active_turn(agent, thread_id)?;
                            break turn.await;
                        }
                        Some(Ok(line)) if !line.trim().is_empty() => {
                            match agent.steer(thread_id, &line) {
                                Ok(_) => {}
                                Err(AgentError::SteeringClosed | AgentError::TurnNotActive(_)) => {
                                    pending_input = Some(line);
                                }
                                Err(error) => eprintln!("\n[refinement not queued] {error}"),
                            }
                        }
                        Some(Ok(_)) => {}
                        Some(Err(error)) => {
                            input_error = Some(error);
                            abort_active_turn(agent, thread_id)?;
                            break turn.await;
                        }
                        None => {
                            exit = true;
                            break turn.await;
                        }
                    },
                }
            }
        };
        if let Some(error) = display_error.or(input_error) {
            return Err(error.into());
        }
        display.finish_stream()?;
        match outcome? {
            TurnOutcome::Failed { error } => println!("[failed] {error}"),
            TurnOutcome::Aborted { reason } => println!("[aborted] {reason}"),
            TurnOutcome::Suspended { suspension } => {
                println!(
                    "[suspended] {}: {:?}; resume through the host API",
                    suspension.id, suspension.kind
                );
                return Ok(());
            }
            _ => {}
        }
        if exit {
            return Ok(());
        }
    }
}

fn abort_active_turn(agent: &Agent, thread_id: &str) -> Result<()> {
    match agent.abort(thread_id) {
        Err(AgentError::TurnNotActive(_)) => Ok(()),
        result => result,
    }
}

struct TurnDisplay<W> {
    output: W,
    streamed: bool,
}

impl<W: Write> TurnDisplay<W> {
    fn new(output: W) -> Self {
        Self {
            output,
            streamed: false,
        }
    }

    fn finish_stream(&mut self) -> io::Result<()> {
        if std::mem::take(&mut self.streamed) {
            writeln!(self.output)?;
        }
        Ok(())
    }

    fn render(&mut self, event: TurnStreamEvent) -> io::Result<()> {
        match event {
            TurnStreamEvent::Model(TurnModelEvent::RequestStarted { .. }) => {
                self.finish_stream()?
            }
            TurnStreamEvent::Model(TurnModelEvent::AssistantDelta { text }) if !text.is_empty() => {
                self.streamed = true;
                write!(self.output, "{text}")?;
                self.output.flush()?;
            }
            TurnStreamEvent::Model(TurnModelEvent::AssistantResponse { text, .. }) => {
                if self.streamed {
                    self.finish_stream()?;
                } else if let Some(text) = text.filter(|text| !text.is_empty()) {
                    writeln!(self.output, "{text}")?;
                }
            }
            TurnStreamEvent::State(TurnStateEvent::FunctionStarted { name, call_id }) => {
                writeln!(self.output, "[started] {name}: {call_id}")?;
            }
            TurnStreamEvent::State(TurnStateEvent::FunctionCompleted { name, call_id }) => {
                writeln!(self.output, "[completed] {name}: {call_id}")?;
            }
            TurnStreamEvent::State(TurnStateEvent::FunctionFailed { name, error, .. }) => {
                writeln!(self.output, "[function failed] {name}: {error}")?;
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_streamed_and_unstreamed_responses_once() {
        let mut display = TurnDisplay::new(Vec::new());
        for event in [
            TurnModelEvent::RequestStarted { iteration: 0 },
            TurnModelEvent::AssistantDelta {
                text: "First".into(),
            },
            TurnModelEvent::AssistantDelta {
                text: " response".into(),
            },
            TurnModelEvent::AssistantResponse {
                text: Some("First response".into()),
                function_calls: vec![],
            },
            TurnModelEvent::RequestStarted { iteration: 1 },
            TurnModelEvent::AssistantResponse {
                text: Some("Second response".into()),
                function_calls: vec![],
            },
        ] {
            display.render(TurnStreamEvent::Model(event)).unwrap();
        }
        assert_eq!(display.output, b"First response\nSecond response\n");
    }
}
