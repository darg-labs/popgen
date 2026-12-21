//! PopGen LLM - LLM integration for agent decision-making
//!
//! This crate provides LLM integration for agent decision-making:
//! - Pluggable provider system (OpenAI, Ollama, Anthropic, Mock)
//! - Response caching with LRU eviction
//! - Rate limiting (RPM and TPM)
//! - Prompt templates for decision requests
//! - LlmService trait implementation
//!
//! ## Provider Selection
//!
//! ```rust,ignore
//! use popgen_llm::{LlmConfig, ProviderConfig, DecisionCache};
//!
//! let config = LlmConfig::with_ollama(
//!     "https://api.ollama.com",
//!     "minimax-text-01-v2",
//! );
//! ```

#![warn(missing_docs)]

mod archetype;
mod cache;
mod client;
mod config;
mod error;
mod prompt;
mod rate_limiter;
mod routing;
mod service;

/// LLM provider implementations
pub mod provider;

// Re-export main types
pub use archetype::{ArchetypeClusterer, KMeansClusterer};
pub use cache::{CacheStats, DecisionCache};
pub use client::LlmClient;
pub use config::{LlmConfig, ProviderConfig};
pub use error::{LlmError, LlmResult};
pub use popgen_runtime::integration::{
    Decision, DecisionRequest, DecisionRouter, LlmService, RoutedDecision, Tier,
};
pub use prompt::{Message, DEFAULT_SYSTEM_PROMPT};
pub use provider::{ChatResponse, Choice, ResponseMessage, Usage};
pub use rate_limiter::{RateLimiter, RateLimiterStats};
pub use routing::{
    feature_vector, Budget, LearnedPolicy, RouteContext, RoutingPolicy, StaticPolicy,
    ThresholdPolicy, TieredRouter, FEATURE_DIM,
};
pub use service::{GenericLlmService, LlmMetrics, MockLlmService, OpenAiLlmService};

/// Create a provider from configuration
pub fn create_provider(config: &LlmConfig) -> LlmResult<Box<dyn provider::LlmProvider>> {
    match &config.provider {
        ProviderConfig::OpenAi {
            api_base,
            api_key,
            model,
        } => {
            let openai_config = provider::OpenAiConfig {
                api_base: api_base.clone(),
                api_key: api_key.clone(),
                model: model.clone(),
                max_tokens: config.max_tokens,
                temperature: config.temperature,
                timeout: config.timeout,
                max_retries: config.max_retries,
                retry_delay: config.retry_delay,
                rate_limit_rpm: config.rate_limit_rpm,
                rate_limit_tpm: config.rate_limit_tpm,
            };
            let provider = provider::OpenAiProvider::new(openai_config)?;
            Ok(Box::new(provider))
        }
        ProviderConfig::Ollama {
            host,
            model,
            api_key,
        } => {
            let ollama_config = provider::OllamaConfig {
                host: host.clone(),
                model: model.clone(),
                api_key: api_key.clone(),
                max_tokens: config.max_tokens,
                temperature: config.temperature,
                timeout: config.timeout,
                max_retries: config.max_retries,
                retry_delay: config.retry_delay,
                ..provider::OllamaConfig::default()
            };
            let provider = provider::OllamaProvider::new(ollama_config)?;
            Ok(Box::new(provider))
        }
        ProviderConfig::Mock => {
            let provider = provider::MockProvider::new();
            Ok(Box::new(provider))
        }
        _ => Err(LlmError::ConfigError("Unsupported provider".to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_provider_openai() {
        let config = LlmConfig::with_openai("test-key");
        let result = create_provider(&config);
        // Should succeed since validation happens at creation time
        assert!(result.is_ok());
    }

    #[test]
    fn test_create_provider_ollama() {
        let config = LlmConfig::with_ollama("https://api.ollama.com", "minimax-text-01-v2");
        let result = create_provider(&config);
        assert!(result.is_ok());
    }
}
