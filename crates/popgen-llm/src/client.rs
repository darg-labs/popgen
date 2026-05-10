//! OpenAI-compatible HTTP client (legacy wrapper around OpenAiProvider)
//!
//! This module is kept for backward compatibility. New code should use
//! the `provider` module directly.

use crate::config::{LlmConfig, ProviderConfig};
use crate::error::{LlmError, LlmResult};
use crate::provider::openai::{OpenAiConfig, OpenAiProvider};
use crate::provider::{ChatResponse, LlmProvider, Message as ProviderMessage};
use crate::rate_limiter::RateLimiter;
use std::sync::Arc;
use tracing::debug;

/// OpenAI-compatible API client
///
/// This is a legacy wrapper that delegates to `OpenAiProvider`.
/// For new code, use `OpenAiProvider` directly.
pub struct LlmClient {
    provider: OpenAiProvider,
    rate_limiter: Arc<RateLimiter>,
}

impl LlmClient {
    /// Create a new client from legacy LlmConfig
    pub fn new(config: LlmConfig) -> LlmResult<Self> {
        config.validate().map_err(LlmError::ConfigError)?;

        let (api_base, api_key, model) = match &config.provider {
            ProviderConfig::OpenAi { api_base, api_key, model } => {
                (api_base.clone(), api_key.clone(), model.clone())
            }
            _ => {
                return Err(LlmError::ConfigError(
                    "LlmClient requires OpenAI provider config".to_string(),
                ));
            }
        };

        let openai_config = OpenAiConfig {
            api_base,
            api_key,
            model,
            max_tokens: config.max_tokens,
            temperature: config.temperature,
            timeout: config.timeout,
            max_retries: config.max_retries,
            retry_delay: config.retry_delay,
            rate_limit_rpm: config.rate_limit_rpm,
            rate_limit_tpm: config.rate_limit_tpm,
        };

        let provider = OpenAiProvider::new(openai_config)?;

        let rate_limiter = Arc::new(RateLimiter::new(
            config.rate_limit_rpm,
            config.rate_limit_tpm,
        ));

        Ok(Self {
            provider,
            rate_limiter,
        })
    }

    /// Send a chat completion request
    pub async fn chat_completion(
        &self,
        messages: Vec<ProviderMessage>,
    ) -> LlmResult<ChatResponse> {
        let prompt_messages: Vec<crate::prompt::Message> = messages
            .iter()
            .map(|m| crate::prompt::Message {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect();
        let estimated_tokens = crate::prompt::estimate_messages_tokens(&prompt_messages) + 256;

        // Check rate limits
        if let Err(wait_time) = self.rate_limiter.try_acquire(estimated_tokens) {
            return Err(LlmError::RateLimited {
                retry_after_ms: wait_time.as_millis() as u64,
            });
        }

        let request = crate::provider::ChatRequest {
            model: "default".to_string(),
            messages,
            max_tokens: Some(256),
            temperature: Some(0.7),
            response_format: Some(crate::provider::ResponseFormat {
                format_type: "json_object".to_string(),
            }),
        };

        let response = self.provider.chat(request).await?;

        // Record successful request
        let tokens_used = response.usage.as_ref().map(|u| u.total_tokens).unwrap_or(0);
        self.rate_limiter.record_request(tokens_used);

        Ok(response)
    }

    /// Get rate limiter statistics
    pub fn rate_limiter_stats(&self) -> crate::rate_limiter::RateLimiterStats {
        self.rate_limiter.stats()
    }
}
