//! Error types for the persist crate

use thiserror::Error;

/// Errors that can occur in persistence operations
#[derive(Debug, Error)]
pub enum PersistError {
    /// Embedded database (redb) error
    #[error("Database error: {0}")]
    Database(#[from] redb::Error),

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

macro_rules! from_redb_error {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for PersistError {
                fn from(e: $ty) -> Self {
                    PersistError::Database(redb::Error::from(e))
                }
            }
        )*
    };
}

from_redb_error!(
    redb::DatabaseError,
    redb::TransactionError,
    redb::TableError,
    redb::StorageError,
    redb::CommitError,
    redb::SetDurabilityError,
);

/// Result type for persistence operations
pub type PersistResult<T> = Result<T, PersistError>;
