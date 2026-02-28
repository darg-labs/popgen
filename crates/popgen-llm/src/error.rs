//! Error types for LLM operations

use thiserror::Error;

/// Errors that can occur in LLM operations
#[derive(Debug, Error)]
pub enum LlmError {
    /// HTTP request failed
    #[error("HTTP request failed: {0}")]
    HttpError(#[from] reqwest::Error),

    /// API returned an error
    #[error("API error: {message} (code: {code})")]
    ApiError {
        /// Error code from API
        code: String,
        /// Error message
        message: String,
    },

    /// Failed to parse response
    #[error("Failed to parse response: {0}")]
    ParseError(String),

    /// Rate limited by API
    #[error("Rate limited, retry after {retry_after_ms}ms")]
    RateLimited {
        /// Milliseconds to wait before retry
        retry_after_ms: u64,
    },

    /// Request timed out
    #[error("Request timed out after {timeout_ms}ms")]
    Timeout {
        /// Timeout in milliseconds
        timeout_ms: u64,
    },

    /// Service unavailable
    #[error("Service unavailable: {0}")]
    Unavailable(String),

    /// Invalid configuration
    #[error("Invalid configuration: {0}")]
    ConfigError(String),

    /// Token limit exceeded
    #[error("Token limit exceeded: {used} > {limit}")]
    TokenLimitExceeded {
        /// Tokens used
        used: usize,
        /// Token limit
        limit: usize,
    },

    /// Batch processing failed
    #[error("Batch processing failed: {0}")]
    BatchError(String),

    /// Cache error
    #[error("Cache error: {0}")]
    CacheError(String),
}

/// Result type for LLM operations
pub type LlmResult<T> = Result<T, LlmError>;

impl From<LlmError> for popgen_runtime::integration::LlmError {
    fn from(err: LlmError) -> Self {
        match err {
            LlmError::RateLimited { .. } => popgen_runtime::integration::LlmError::RateLimited,
            LlmError::Timeout { .. } => popgen_runtime::integration::LlmError::Timeout,
            LlmError::Unavailable(_) => popgen_runtime::integration::LlmError::Unavailable,
            LlmError::ParseError(msg) => popgen_runtime::integration::LlmError::ParseError(msg),
            _ => popgen_runtime::integration::LlmError::RequestFailed(err.to_string()),
        }
    }
}
