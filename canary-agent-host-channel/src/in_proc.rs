use crate::{AgentHostChannel, AgentHostEndpoint, AgentHostMessage, ChannelError};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;

/// A pair of hosts in one process exchange generated protobuf values directly.
/// Each direction has independent capacity and requires no forwarding task.
pub struct InProcAgentHostChannel {
    unbound: Mutex<std::array::IntoIter<InProcEndpoint, 2>>,
}

impl InProcAgentHostChannel {
    /// Create two connected endpoints with `capacity` messages per direction.
    ///
    /// # Panics
    /// Panics if capacity is zero or exceeds Tokio's semaphore limit.
    pub fn new(capacity: usize) -> Self {
        let (a_tx, a_rx) = mpsc::channel(capacity);
        let (b_tx, b_rx) = mpsc::channel(capacity);
        let closed = CancellationToken::new();
        let endpoints = [
            InProcEndpoint {
                outbound: a_tx,
                inbound: AsyncMutex::new(b_rx),
                closed: closed.clone(),
            },
            InProcEndpoint {
                outbound: b_tx,
                inbound: AsyncMutex::new(a_rx),
                closed,
            },
        ];
        Self {
            unbound: Mutex::new(endpoints.into_iter()),
        }
    }
}

impl AgentHostChannel for InProcAgentHostChannel {
    fn bind(&self) -> Result<Arc<dyn AgentHostEndpoint>, ChannelError> {
        let endpoint = self
            .unbound
            .lock()
            .unwrap()
            .next()
            .ok_or(ChannelError::AlreadyBound)?;
        Ok(Arc::new(endpoint))
    }
}

struct InProcEndpoint {
    outbound: mpsc::Sender<AgentHostMessage>,
    inbound: AsyncMutex<mpsc::Receiver<AgentHostMessage>>,
    closed: CancellationToken,
}

#[async_trait::async_trait]
impl AgentHostEndpoint for InProcEndpoint {
    async fn send(&self, message: AgentHostMessage) -> Result<(), ChannelError> {
        message.validate()?;
        tokio::select! {
            biased;
            _ = self.closed.cancelled() => Err(ChannelError::Closed),
            result = self.outbound.send(message) => result.map_err(|_| ChannelError::Closed),
        }
    }

    async fn receive(&self) -> Result<Option<AgentHostMessage>, ChannelError> {
        let mut inbound = self.inbound.lock().await;
        tokio::select! {
            biased;
            _ = self.closed.cancelled() => {
                inbound.close();
                Ok(inbound.recv().await)
            }
            message = inbound.recv() => Ok(message),
        }
    }

    fn close(&self) {
        self.closed.cancel();
    }
}
