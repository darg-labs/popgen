//! Error types for the runtime

use thiserror::Error;

/// Runtime errors
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// Failed to spawn agent
    #[error("Failed to spawn agent: {0}")]
    SpawnFailed(String),

    /// Agent not found
    #[error("Agent not found: {0}")]
    AgentNotFound(popgen_core::AgentId),

    /// Inbox full (backpressure)
    #[error("Agent inbox full")]
    InboxFull,

    /// Channel closed
    #[error("Channel closed")]
    ChannelClosed,

    /// Tick execution failed
    #[error("Tick execution failed: {0}")]
    TickFailed(String),

    /// State sync failed
    #[error("State sync failed: {0}")]
    SyncFailed(String),

    /// LLM service error
    #[error("LLM service error: {0}")]
    LlmError(String),

    /// Plugin error
    #[error("Plugin error ({plugin}): {message}")]
    PluginError {
        /// Plugin (condition system) that failed
        plugin: popgen_core::ConditionId,
        /// Error message
        message: String,
    },

    /// Shutdown requested
    #[error("Shutdown requested")]
    Shutdown,

    /// Invalid state
    #[error("Invalid state: {0}")]
    InvalidState(String),
}

/// Control errors
#[derive(Debug, Error)]
pub enum ControlError {
    /// Runtime not running
    #[error("Runtime not running")]
    NotRunning,

    /// Runtime already running
    #[error("Runtime already running")]
    AlreadyRunning,

    /// Command send failed
    #[error("Failed to send command: {0}")]
    SendFailed(String),

    /// Response receive failed
    #[error("Failed to receive response: {0}")]
    ReceiveFailed(String),

    /// Channel closed
    #[error("Control channel closed")]
    ChannelClosed,

    /// Runtime error
    #[error("Runtime error: {0}")]
    RuntimeError(String),
}

/// Query errors
#[derive(Debug, Error)]
pub enum QueryError {
    /// Agent not found
    #[error("Agent not found: {0}")]
    NotFound(popgen_core::AgentId),

    /// Query timed out
    #[error("Query timed out")]
    Timeout,

    /// Channel error
    #[error("Channel error: {0}")]
    ChannelError(String),

    /// Unexpected response type
    #[error("Unexpected response type")]
    UnexpectedResponse,
}

impl<T> From<async_channel::SendError<T>> for RuntimeError {
    fn from(_: async_channel::SendError<T>) -> Self {
        RuntimeError::ChannelClosed
    }
}

impl<T> From<async_channel::TrySendError<T>> for RuntimeError {
    fn from(err: async_channel::TrySendError<T>) -> Self {
        match err {
            async_channel::TrySendError::Full(_) => RuntimeError::InboxFull,
            async_channel::TrySendError::Closed(_) => RuntimeError::ChannelClosed,
        }
    }
}
