//! OpenAI-compatible HTTP client

use crate::config::LlmConfig;
use crate::error::{LlmError, LlmResult};
use crate::prompt::Message;
use crate::rate_limiter::RateLimiter;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tracing::{debug, warn};

/// OpenAI-compatible API client
pub struct LlmClient {
    /// HTTP client
    client: Client,
    /// Configuration
    config: LlmConfig,
    /// Rate limiter
    rate_limiter: Arc<RateLimiter>,
}

impl LlmClient {
    /// Create a new client
    pub fn new(config: LlmConfig) -> LlmResult<Self> {
        config
            .validate()
            .map_err(|e| LlmError::ConfigError(e))?;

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

    /// Send a chat completion request
    pub async fn chat_completion(&self, messages: Vec<Message>) -> LlmResult<ChatResponse> {
        let estimated_tokens = crate::prompt::estimate_messages_tokens(&messages) + self.config.max_tokens;

        // Check rate limits
        if let Err(wait_time) = self.rate_limiter.try_acquire(estimated_tokens) {
            return Err(LlmError::RateLimited {
                retry_after_ms: wait_time.as_millis() as u64,
            });
        }

        let request = ChatRequest {
            model: self.config.model.clone(),
            messages,
            max_tokens: Some(self.config.max_tokens),
            temperature: Some(self.config.temperature),
            response_format: Some(ResponseFormat {
                format_type: "json_object".to_string(),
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

            match self.send_request(&url, &request).await {
                Ok(response) => {
                    // Record successful request
                    let tokens_used = response.usage.as_ref().map(|u| u.total_tokens).unwrap_or(0);
                    self.rate_limiter.record_request(tokens_used);
                    return Ok(response);
                }
                Err(e) => {
                    warn!(attempt, error = %e, "Request failed");
                    last_error = Some(e);

                    // Don't retry on certain errors
                    if let Some(ref err) = last_error {
                        match err {
                            LlmError::ConfigError(_) | LlmError::ParseError(_) => break,
                            _ => {}
                        }
                    }
                }
            }
        }

        Err(last_error.unwrap_or(LlmError::Unavailable("Unknown error".to_string())))
    }

    /// Send the HTTP request
    async fn send_request(&self, url: &str, request: &ChatRequest) -> LlmResult<ChatResponse> {
        let response = self
            .client
            .post(url)
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .header("Content-Type", "application/json")
            .json(request)
            .send()
            .await?;

        let status = response.status();

        if status.is_success() {
            let chat_response: ChatResponse = response.json().await?;
            Ok(chat_response)
        } else if status.as_u16() == 429 {
            // Rate limited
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
            // Try to parse error response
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

    /// Get rate limiter statistics
    pub fn rate_limiter_stats(&self) -> crate::rate_limiter::RateLimiterStats {
        self.rate_limiter.stats()
    }
}

/// Chat completion request
#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
}

/// Response format specification
#[derive(Debug, Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
}

/// Chat completion response
#[derive(Debug, Deserialize)]
pub struct ChatResponse {
    /// Response ID
    pub id: String,
    /// Choices
    pub choices: Vec<Choice>,
    /// Usage statistics
    pub usage: Option<Usage>,
}

impl ChatResponse {
    /// Get the first choice content
    pub fn content(&self) -> Option<&str> {
        self.choices
            .first()
            .and_then(|c| c.message.content.as_deref())
    }
}

/// A response choice
#[derive(Debug, Deserialize)]
pub struct Choice {
    /// Choice index
    pub index: usize,
    /// Message
    pub message: ResponseMessage,
    /// Finish reason
    pub finish_reason: Option<String>,
}

/// Response message
#[derive(Debug, Deserialize)]
pub struct ResponseMessage {
    /// Role
    pub role: String,
    /// Content
    pub content: Option<String>,
}

/// Token usage
#[derive(Debug, Deserialize)]
pub struct Usage {
    /// Prompt tokens
    pub prompt_tokens: usize,
    /// Completion tokens
    pub completion_tokens: usize,
    /// Total tokens
    pub total_tokens: usize,
}

/// Error response from API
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
    fn test_chat_response_parsing() {
        let json = r#"{
            "id": "chatcmpl-123",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "{\"action\": \"greet\"}"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }"#;

        let response: ChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(response.id, "chatcmpl-123");
        assert_eq!(response.choices.len(), 1);
        assert!(response.content().is_some());
        assert!(response.content().unwrap().contains("greet"));
    }
}
