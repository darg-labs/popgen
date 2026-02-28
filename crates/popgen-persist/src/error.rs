//! Error types for the persist crate

use thiserror::Error;

/// Errors that can occur in persistence operations
#[derive(Debug, Error)]
pub enum PersistError {
    /// Sled database error
    #[error("Sled error: {0}")]
    Sled(#[from] sled::Error),

    /// Serialization error
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Write-ahead log error
    #[error("WAL error: {0}")]
    Wal(String),

    /// Snapshot error
    #[error("Snapshot error: {0}")]
    Snapshot(String),

    /// Recovery error
    #[error("Recovery error: {0}")]
    Recovery(String),

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Agent not found
    #[error("Agent not found: {0}")]
    AgentNotFound(String),

    /// Invalid data
    #[error("Invalid data: {0}")]
    InvalidData(String),
}

/// Result type for persistence operations
pub type PersistResult<T> = Result<T, PersistError>;
