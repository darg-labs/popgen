//! Mock provider for testing
//!
//! Returns pre-configured responses without making any network calls.

use crate::error::{LlmError, LlmResult};
use crate::provider::{ChatRequest, ChatResponse, Choice, HealthStatus, LlmProvider, ResponseMessage, Usage};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Mock LLM provider for testing
pub struct MockProvider {
    response: Mutex<ChatResponse>,
    call_count: AtomicUsize,
    fail_next: AtomicUsize,
}

impl MockProvider {
    /// Create a new mock provider with a default response
    pub fn new() -> Self {
        Self {
            response: Mutex::new(ChatResponse {
                id: "mock-123".to_string(),
                choices: vec![Choice {
                    index: 0,
                    message: ResponseMessage {
                        role: "assistant".to_string(),
                        content: Some(r#"{"action": "idle"}"#.to_string()),
                    },
                    finish_reason: Some("stop".to_string()),
                }],
                usage: Some(Usage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                }),
            }),
            call_count: AtomicUsize::new(0),
            fail_next: AtomicUsize::new(0),
        }
    }

    /// Set the response to return
    pub fn with_response(self, response: ChatResponse) -> Self {
        *self.response.lock().unwrap() = response;
        self
    }

    /// Set the response content directly
    pub fn with_content(&self,
        content: impl Into<String>,
    ) {
        let mut response = self.response.lock().unwrap();
        if let Some(ref mut choice) = response.choices.first_mut() {
            choice.message.content = Some(content.into());
        }
    }

    /// Configure the next N calls to fail
    pub fn fail_next_n(&self, n: usize) {
        self.fail_next.store(n, Ordering::SeqCst);
    }

    /// Get the number of calls made
    pub fn call_count(&self) -> usize {
        self.call_count.load(Ordering::Relaxed)
    }
}

#[async_trait::async_trait]
impl LlmProvider for MockProvider {
    async fn chat(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
        let remaining_failures = self.fail_next.fetch_sub(1, Ordering::SeqCst);
        if remaining_failures > 0 {
            return Err(LlmError::Unavailable("Mock failure".to_string()));
        }

        self.call_count.fetch_add(1, Ordering::Relaxed);
        let response = self.response.lock().unwrap().clone();
        Ok(response)
    }

    async fn health_check(&self) -> HealthStatus {
        HealthStatus::Healthy
    }

    fn name(&self) -> &str {
        "mock"
    }
}

impl Default for MockProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_mock_provider() {
        let provider = MockProvider::new();
        let request = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            response_format: None,
        };

        let response = provider.chat(request).await.unwrap();
        assert_eq!(provider.call_count(), 1);
        assert!(response.content().is_some());
    }

    #[tokio::test]
    async fn test_mock_provider_failure() {
        let provider = MockProvider::new();
        provider.fail_next_n(2);

        let request = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            response_format: None,
        };

        assert!(provider.chat(request.clone()).await.is_err());
        assert!(provider.chat(request.clone()).await.is_err());
        assert!(provider.chat(request).await.is_ok());
    }
}
