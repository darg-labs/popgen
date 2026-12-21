//! Error types for condition systems

use popgen_core::AgentId;
use thiserror::Error;

/// Errors that can occur in condition systems
#[derive(Debug, Error)]
pub enum SystemsError {
    /// Invalid probability value (must be 0.0-1.0)
    #[error("Invalid probability: {0} (must be 0.0-1.0)")]
    InvalidProbability(f32),

    /// Agent not found
    #[error("Agent not found: {0:?}")]
    AgentNotFound(AgentId),

    /// System configuration error
    #[error("System configuration error: {0}")]
    ConfigError(String),

    /// Missing required property
    #[error("Missing required property: {0}")]
    MissingProperty(String),

    /// Invalid property value
    #[error("Invalid property value for '{0}': {1}")]
    InvalidProperty(String, String),
}

/// Result type for systems operations
pub type SystemsResult<T> = Result<T, SystemsError>;
