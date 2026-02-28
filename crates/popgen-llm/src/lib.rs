//! PopGen LLM - LLM integration for agent decision-making
//!
//! This crate provides LLM integration for agent decision-making:
//! - OpenAI-compatible API client with retries
//! - Response caching with LRU eviction
//! - Rate limiting (RPM and TPM)
//! - Prompt templates for decision requests
//! - LlmService trait implementation

#![warn(missing_docs)]

mod cache;
mod client;
mod config;
mod error;
mod prompt;
mod rate_limiter;
mod service;

// Re-export main types
pub use cache::{CacheStats, DecisionCache};
pub use client::{ChatResponse, Choice, LlmClient, ResponseMessage, Usage};
pub use config::LlmConfig;
pub use error::{LlmError, LlmResult};
pub use prompt::{Message, DEFAULT_SYSTEM_PROMPT};
pub use rate_limiter::{RateLimiter, RateLimiterStats};
pub use service::{MockLlmService, OpenAiLlmService};

// Re-export runtime integration types for convenience
pub use popgen_runtime::integration::{Decision, DecisionRequest, LlmService};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exports() {
        // Verify all public types are accessible
        let _: fn() -> LlmConfig = LlmConfig::default;
    }
}
