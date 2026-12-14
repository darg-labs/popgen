//! LLM Provider trait and shared types
//!
//! This module defines the `LlmProvider` trait that all LLM backends must implement,
//! along with provider-agnostic request/response types.

use crate::error::LlmResult;
use serde::{Deserialize, Serialize};

/// Trait for LLM providers (OpenAI, Ollama, Anthropic, etc.)
#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    /// Send a chat completion request
    async fn chat(&self, request: ChatRequest) -> LlmResult<ChatResponse>;

    /// Check if the provider is healthy
    async fn health_check(&self) -> HealthStatus;

    /// Get the provider name
    fn name(&self) -> &str;
}

/// Generic chat request (provider-agnostic)
#[derive(Debug, Clone, Serialize)]
pub struct ChatRequest {
    /// Model identifier
    pub model: String,
    /// Messages
    pub messages: Vec<Message>,
    /// Maximum tokens to generate
    pub max_tokens: Option<usize>,
    /// Temperature (0.0-2.0)
    pub temperature: Option<f32>,
    /// Response format
    pub response_format: Option<ResponseFormat>,
}

/// A message in the conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// Role (system, user, assistant)
    pub role: String,
    /// Message content
    pub content: String,
}

/// Response format specification
#[derive(Debug, Clone, Serialize)]
pub struct ResponseFormat {
    /// Format type sent as `type`, e.g. `"json_object"`
    #[serde(rename = "type")]
    pub format_type: String,
}

/// Generic chat response (provider-agnostic)
#[derive(Debug, Clone, Deserialize)]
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
#[derive(Debug, Clone, Deserialize)]
pub struct Choice {
    /// Choice index
    pub index: usize,
    /// Message
    pub message: ResponseMessage,
    /// Finish reason
    pub finish_reason: Option<String>,
}

/// Response message
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseMessage {
    /// Role
    pub role: String,
    /// Content
    pub content: Option<String>,
}

/// Token usage
#[derive(Debug, Clone, Deserialize)]
pub struct Usage {
    /// Prompt tokens
    pub prompt_tokens: usize,
    /// Completion tokens
    pub completion_tokens: usize,
    /// Total tokens
    pub total_tokens: usize,
}

/// Provider health status
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealthStatus {
    /// Provider is healthy
    Healthy,
    /// Provider is degraded
    Degraded {
        /// Why the provider is degraded
        reason: String,
    },
    /// Provider is unhealthy
    Unhealthy {
        /// Why the provider is unhealthy
        reason: String,
    },
}

/// OpenAI-compatible provider
pub mod openai;

/// Ollama Cloud provider
pub mod ollama;

/// Mock provider for testing
pub mod mock;

// Re-export provider types for convenience
pub use mock::MockProvider;
pub use ollama::{OllamaConfig, OllamaProvider};
pub use openai::{OpenAiConfig, OpenAiProvider};
