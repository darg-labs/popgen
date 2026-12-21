//! Error types for the cluster crate

use thiserror::Error;

/// Errors that can occur in cluster operations
#[derive(Debug, Error)]
pub enum ClusterError {
    /// NNG socket error
    #[error("NNG error: {0}")]
    Nng(String),

    /// Serialization error
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Worker not found
    #[error("Worker not found: {0}")]
    WorkerNotFound(u64),

    /// Region not found
    #[error("Region not found: {0}")]
    RegionNotFound(u32),

    /// Migration failed
    #[error("Migration failed: {0}")]
    MigrationFailed(String),

    /// Connection error
    #[error("Connection error: {0}")]
    Connection(String),

    /// Timeout
    #[error("Operation timed out")]
    Timeout,

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid message
    #[error("Invalid message: {0}")]
    InvalidMessage(String),

    /// Coordinator not available
    #[error("Coordinator not available")]
    CoordinatorUnavailable,
}

/// Result type for cluster operations
pub type ClusterResult<T> = Result<T, ClusterError>;

impl From<nng::Error> for ClusterError {
    fn from(e: nng::Error) -> Self {
        ClusterError::Nng(e.to_string())
    }
}
