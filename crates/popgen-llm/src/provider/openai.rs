//! OpenAI-compatible API provider
//!
//! This module provides an LLM provider that speaks the OpenAI HTTP API,
//! compatible with OpenAI, Azure OpenAI, and other OpenAI-compatible endpoints.

use crate::error::{LlmError, LlmResult};
use crate::provider::{ChatRequest, ChatResponse, HealthStatus, LlmProvider};
use crate::rate_limiter::RateLimiter;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, warn};

/// OpenAI-compatible provider configuration
#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    /// API base URL (e.g., "https://api.openai.com/v1")
    pub api_base: String,
    /// API key for authentication
    pub api_key: String,
    /// Model to use (e.g., "gpt-4", "gpt-3.5-turbo")
    pub model: String,
    /// Maximum tokens in response
    pub max_tokens: usize,
    /// Temperature for sampling (0.0-2.0)
    pub temperature: f32,
    /// Request timeout
    pub timeout: Duration,
    /// Maximum retries on failure
    pub max_retries: u32,
    /// Retry delay base (exponential backoff)
    pub retry_delay: Duration,
    /// Maximum requests per minute
    pub rate_limit_rpm: u32,
    /// Maximum tokens per minute
    pub rate_limit_tpm: u32,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            api_base: "https://api.openai.com/v1".to_string(),
            api_key: String::new(),
            model: "gpt-3.5-turbo".to_string(),
            max_tokens: 256,
            temperature: 0.7,
            timeout: Duration::from_secs(30),
            max_retries: 3,
            retry_delay: Duration::from_millis(1000),
            rate_limit_rpm: 60,
            rate_limit_tpm: 90000,
        }
    }
}

/// OpenAI-compatible API client implementing LlmProvider
pub struct OpenAiProvider {
    /// HTTP client
    client: Client,
    /// Configuration
    config: OpenAiConfig,
    /// Rate limiter
    rate_limiter: Arc<RateLimiter>,
}

impl OpenAiProvider {
    /// Create a new OpenAI provider
    pub fn new(config: OpenAiConfig) -> LlmResult<Self> {
        Self::validate_config(&config)?;

        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LlmError::ConfigError(e.to_string()))?;

        let rate_limiter = Arc::new(RateLimiter::new(
            config.rate_limit_rpm,
            config.rate_limit_tpm,
        ));

        Ok(Self {
            client,
            config,
            rate_limiter,
        })
    }

    /// Validate configuration
    fn validate_config(config: &OpenAiConfig) -> LlmResult<()> {
        if config.api_key.is_empty() {
            return Err(LlmError::ConfigError("API key is required".to_string()));
        }
        if config.api_base.is_empty() {
            return Err(LlmError::ConfigError(
                "API base URL is required".to_string(),
            ));
        }
        if config.model.is_empty() {
            return Err(LlmError::ConfigError("Model name is required".to_string()));
        }
        if config.max_tokens == 0 {
            return Err(LlmError::ConfigError("Max tokens must be > 0".to_string()));
        }
        Ok(())
    }

    /// Estimate tokens in messages
    fn estimate_tokens(&self, messages: &[crate::provider::Message]) -> usize {
        let prompt_messages: Vec<crate::prompt::Message> = messages
            .iter()
            .map(|m| crate::prompt::Message {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect();
        crate::prompt::estimate_messages_tokens(&prompt_messages) + self.config.max_tokens
    }

    /// Send the HTTP request
    async fn send_request(
        &self,
        url: &str,
        request: &OpenAiChatRequest,
    ) -> LlmResult<ChatResponse> {
        let response = self
            .client
            .post(url)
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .header("Content-Type", "application/json")
            .json(request)
            .send()
            .await
            .map_err(LlmError::from)?;

        let status = response.status();

        if status.is_success() {
            let chat_response: OpenAiChatResponse = response.json().await.map_err(LlmError::from)?;
            Ok(chat_response.into())
        } else if status.as_u16() == 429 {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|h| h.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(60);

            Err(LlmError::RateLimited {
                retry_after_ms: retry_after * 1000,
            })
        } else if status.is_server_error() {
            Err(LlmError::Unavailable(format!("Server error: {}", status)))
        } else {
            let error_text = response.text().await.unwrap_or_default();
            if let Ok(error_response) = serde_json::from_str::<ErrorResponse>(&error_text) {
                Err(LlmError::ApiError {
                    code: error_response.error.error_type.unwrap_or_default(),
                    message: error_response.error.message,
                })
            } else {
                Err(LlmError::ApiError {
                    code: status.to_string(),
                    message: error_text,
                })
            }
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for OpenAiProvider {
    async fn chat(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        let estimated_tokens = self.estimate_tokens(&request.messages);

        // Check rate limits
        if let Err(wait_time) = self.rate_limiter.try_acquire(estimated_tokens) {
            return Err(LlmError::RateLimited {
                retry_after_ms: wait_time.as_millis() as u64,
            });
        }

        let openai_request = OpenAiChatRequest {
            model: self.config.model.clone(),
            messages: request
                .messages
                .into_iter()
                .map(|m| OpenAiMessage {
                    role: m.role,
                    content: m.content,
                })
                .collect(),
            max_tokens: Some(request.max_tokens.unwrap_or(self.config.max_tokens)),
            temperature: Some(request.temperature.unwrap_or(self.config.temperature)),
            response_format: request
                .response_format
                .map(|rf| OpenAiResponseFormat {
                    format_type: rf.format_type,
                }),
        };

        let url = format!("{}/chat/completions", self.config.api_base);

        let mut last_error = None;
        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let delay = self.config.retry_delay * 2u32.pow(attempt - 1);
                debug!(attempt, delay_ms = delay.as_millis(), "Retrying request");
                tokio::time::sleep(delay).await;
            }

            match self.send_request(&url, &openai_request).await {
                Ok(response) => {
                    let tokens_used = response
                        .usage
                        .as_ref()
                        .map(|u| u.total_tokens)
                        .unwrap_or(0);
                    self.rate_limiter.record_request(tokens_used);
                    return Ok(response);
                }
                Err(e) => {
                    warn!(attempt, error = %e, "Request failed");
                    last_error = Some(e);

                    if let Some(ref err) = last_error {
                        match err {
                            LlmError::ConfigError(_) | LlmError::ParseError(_) => break,
                            _ => {}
                        }
                    }
                }
            }
        }

        Err(last_error.unwrap_or(LlmError::Unavailable(
            "Unknown error".to_string(),
        )))
    }

    async fn health_check(&self) -> HealthStatus {
        // Try a minimal request to check health
        let url = format!("{}/models", self.config.api_base);
        match self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .send()
            .await
        {
            Ok(response) => {
                if response.status().is_success() {
                    HealthStatus::Healthy
                } else {
                    HealthStatus::Degraded {
                        reason: format!("API returned status {}", response.status()),
                    }
                }
            }
            Err(e) => HealthStatus::Unhealthy {
                reason: format!("Connection failed: {}", e),
            },
        }
    }

    fn name(&self) -> &str {
        "openai"
    }
}

// --- OpenAI-specific request/response types ---

#[derive(Debug, Serialize)]
struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAiResponseFormat>,
}

#[derive(Debug, Serialize)]
struct OpenAiMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatResponse {
    id: String,
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

impl From<OpenAiChatResponse> for ChatResponse {
    fn from(response: OpenAiChatResponse) -> Self {
        Self {
            id: response.id,
            choices: response
                .choices
                .into_iter()
                .map(|c| crate::provider::Choice {
                    index: c.index,
                    message: crate::provider::ResponseMessage {
                        role: c.message.role,
                        content: c.message.content,
                    },
                    finish_reason: c.finish_reason,
                })
                .collect(),
            usage: response.usage.map(|u| crate::provider::Usage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
            }),
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiChoice {
    index: usize,
    message: OpenAiResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseMessage {
    role: String,
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct ErrorResponse {
    error: ApiErrorDetail,
}

#[derive(Debug, Deserialize)]
struct ApiErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: Option<String>,
    #[allow(dead_code)]
    code: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_config() {
        let mut config = OpenAiConfig::default();
        config.api_key = "test".to_string();
        assert!(OpenAiProvider::validate_config(&config).is_ok());

        config.api_key = String::new();
        assert!(OpenAiProvider::validate_config(&config).is_err());
    }
}
