//! Agent handle for external interaction

use crate::actor::inbox::{AgentMessage, InboxSender, QueryKind, QueryResponse};
use crate::error::{QueryError, RuntimeError};
use popgen_core::AgentId;
use std::time::Duration;
use tokio::sync::oneshot;

/// Handle for sending messages to an agent
#[derive(Clone)]
pub struct AgentHandle {
    /// Agent ID
    pub id: AgentId,
    /// Sender to agent's inbox
    sender: InboxSender,
}

impl AgentHandle {
    /// Create a new agent handle
    pub fn new(id: AgentId, sender: InboxSender) -> Self {
        Self { id, sender }
    }

    /// Send a message without blocking
    pub fn try_send(&self, msg: AgentMessage) -> Result<(), RuntimeError> {
        self.sender.try_send(msg)?;
        Ok(())
    }

    /// Send a message, waiting if inbox is full
    pub async fn send(&self, msg: AgentMessage) -> Result<(), RuntimeError> {
        self.sender.send(msg).await?;
        Ok(())
    }

    /// Query agent state with timeout
    pub async fn query(&self, kind: QueryKind) -> Result<QueryResponse, QueryError> {
        self.query_with_timeout(kind, Duration::from_secs(5)).await
    }

    /// Query agent state with custom timeout
    pub async fn query_with_timeout(
        &self,
        kind: QueryKind,
        timeout: Duration,
    ) -> Result<QueryResponse, QueryError> {
        let (tx, rx) = oneshot::channel();

        self.sender
            .send(AgentMessage::Query(kind, tx))
            .await
            .map_err(|_| QueryError::ChannelError("Failed to send query".into()))?;

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(_)) => Err(QueryError::ChannelError("Response channel closed".into())),
            Err(_) => Err(QueryError::Timeout),
        }
    }

    /// Check if inbox is full
    pub fn is_inbox_full(&self) -> bool {
        self.sender.is_full()
    }

    /// Get inbox message count
    pub fn inbox_len(&self) -> usize {
        self.sender.len()
    }

    /// Send shutdown signal
    pub async fn shutdown(&self) -> Result<(), RuntimeError> {
        self.send(AgentMessage::Shutdown).await
    }
}

impl std::fmt::Debug for AgentHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentHandle")
            .field("id", &self.id)
            .field("inbox_len", &self.sender.len())
            .finish()
    }
}
