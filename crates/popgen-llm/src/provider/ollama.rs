//! Ollama Cloud provider
//!
//! This module provides an LLM provider that speaks the Ollama HTTP API,
//! compatible with Ollama Cloud, self-hosted Ollama, and other Ollama-compatible endpoints.

use crate::error::{LlmError, LlmResult};
use crate::provider::{ChatRequest, ChatResponse, Choice, HealthStatus, LlmProvider, Message, ResponseMessage, Usage};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tracing::{debug, warn};

/// Ollama provider configuration
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    /// Ollama host URL (e.g., "https://api.ollama.com" or "http://localhost:11434")
    pub host: String,
    /// Model to use (e.g., "minimax-text-01-v2", "llama3.2", "qwen2.5")
    pub model: String,
    /// API key for hosted endpoints (Ollama Cloud). `None` for local Ollama,
    /// which needs no authentication. Sent as `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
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
    /// Maximum concurrent in-flight requests against the endpoint. Hosted
    /// endpoints (Ollama Cloud) rate-limit by RPM and don't handle large
    /// bursts well; capping concurrency here means a 16-agent simulation
    /// won't fire 16 requests in lockstep. Local Ollama can go higher.
    pub max_concurrent: usize,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            host: "https://api.ollama.com".to_string(),
            model: "minimax-text-01-v2".to_string(),
            api_key: None,
            max_tokens: 256,
            temperature: 0.7,
            timeout: Duration::from_secs(120),
            max_retries: 2,
            retry_delay: Duration::from_millis(1000),
            // 2 in-flight requests + at most 2 retries per call: a deliberate
            // tradeoff after empirically characterising gpt-oss:20b on Ollama
            // Cloud at this account tier. The model returns HTTP 200 with
            // empty `content` ~20% of calls (it burns its budget in
            // `thinking`). At higher concurrency the rate climbs and the
            // per-minute window throws 429s; with too many retries the
            // wallclock balloons (we saw 2h+ for one 1280-call run). This
            // setting lets a 16-agent / 40-tick experiment complete in well
            // under an hour; agents whose calls fail past 2 retries fall
            // through to the heuristic and the fallback rate is reported as
            // a measurement caveat. Local Ollama can override upward.
            max_concurrent: 2,
        }
    }
}

/// Ollama LLM provider
pub struct OllamaProvider {
    client: Client,
    config: OllamaConfig,
    /// Semaphore bounding concurrent requests against the endpoint.
    inflight: Arc<Semaphore>,
}

impl OllamaProvider {
    /// Create a new Ollama provider
    pub fn new(config: OllamaConfig) -> LlmResult<Self> {
        Self::validate_config(&config)?;

        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LlmError::ConfigError(e.to_string()))?;

        let inflight = Arc::new(Semaphore::new(config.max_concurrent.max(1)));
        Ok(Self {
            client,
            config,
            inflight,
        })
    }

    /// Validate configuration
    fn validate_config(config: &OllamaConfig) -> LlmResult<()> {
        if config.host.is_empty() {
            return Err(LlmError::ConfigError(
                "Ollama host is required".to_string(),
            ));
        }
        if config.model.is_empty() {
            return Err(LlmError::ConfigError(
                "Ollama model is required".to_string(),
            ));
        }
        if config.max_tokens == 0 {
            return Err(LlmError::ConfigError(
                "Max tokens must be > 0".to_string(),
            ));
        }
        Ok(())
    }

    /// Convert generic messages to Ollama format
    fn convert_messages(&self,
        messages: Vec<Message>,
    ) -> (Option<String>, Vec<OllamaMessage>) {
        let mut system = None;
        let mut ollama_messages = Vec::new();

        for msg in messages {
            if msg.role == "system" {
                system = Some(msg.content);
            } else {
                ollama_messages.push(OllamaMessage {
                    role: msg.role,
                    content: msg.content,
                });
            }
        }

        (system, ollama_messages)
    }

    /// Attach the `Authorization: Bearer` header for hosted endpoints
    /// (Ollama Cloud) when an API key is configured. Local Ollama needs none.
    fn auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.config.api_key {
            Some(key) => builder.header("Authorization", format!("Bearer {}", key)),
            None => builder,
        }
    }

    /// Send a chat request to Ollama
    async fn send_chat(
        &self,
        request: &OllamaChatRequest,
    ) -> LlmResult<OllamaChatResponse> {
        let url = format!("{}/api/chat", self.config.host);

        let response = self
            .auth(
                self.client
                    .post(&url)
                    .header("Content-Type", "application/json"),
            )
            .json(request)
            .send()
            .await
            .map_err(LlmError::from)?;

        let status = response.status();

        if status.is_success() {
            // Read the body as text first so we can surface it in any parse
            // error (the diagnostic dies as "EOF at line 1 column 0" otherwise,
            // and we can't tell empty-body from malformed-JSON from
            // unexpected-shape).
            let body = response.text().await.map_err(LlmError::from)?;
            match serde_json::from_str::<OllamaChatResponse>(&body) {
                Ok(parsed) => {
                    // Under burst load, Ollama Cloud sometimes returns a
                    // well-formed envelope (done=true, eval_count>0, even
                    // a non-empty `thinking` field) but with `content`
                    // empty — a soft-rate-limit signature. Treat that as
                    // a retryable transient failure so the retry loop's
                    // 60-second backoff has a chance to recover.
                    if parsed.message.content.trim().is_empty() {
                        return Err(LlmError::Unavailable(
                            "Empty content from upstream (likely soft rate-limit)"
                                .to_string(),
                        ));
                    }
                    Ok(parsed)
                }
                Err(e) => {
                    let preview: String =
                        body.chars().take(200).collect();
                    Err(LlmError::ParseError(format!(
                        "{} | body[{}]={:?}",
                        e,
                        body.len(),
                        preview
                    )))
                }
            }
        } else if status.as_u16() == 429 {
            Err(LlmError::RateLimited {
                retry_after_ms: 60000,
            })
        } else if status.is_server_error() {
            let body = response.text().await.unwrap_or_default();
            Err(LlmError::Unavailable(format!(
                "Server error ({}): {}",
                status, body
            )))
        } else {
            let body = response.text().await.unwrap_or_default();
            Err(LlmError::ApiError {
                code: status.to_string(),
                message: body,
            })
        }
    }

    /// Send a generate request to Ollama (fallback for single-prompt)
    async fn send_generate(
        &self,
        request: &OllamaGenerateRequest,
    ) -> LlmResult<OllamaGenerateResponse> {
        let url = format!("{}/api/generate", self.config.host);

        let response = self
            .auth(
                self.client
                    .post(&url)
                    .header("Content-Type", "application/json"),
            )
            .json(request)
            .send()
            .await
            .map_err(LlmError::from)?;

        let status = response.status();

        if status.is_success() {
            let gen_response: OllamaGenerateResponse =
                response.json().await.map_err(LlmError::from)?;
            Ok(gen_response)
        } else if status.as_u16() == 429 {
            Err(LlmError::RateLimited {
                retry_after_ms: 60000,
            })
        } else if status.is_server_error() {
            let body = response.text().await.unwrap_or_default();
            Err(LlmError::Unavailable(format!(
                "Server error ({}): {}",
                status, body
            )))
        } else {
            let body = response.text().await.unwrap_or_default();
            Err(LlmError::ApiError {
                code: status.to_string(),
                message: body,
            })
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for OllamaProvider {
    async fn chat(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        let (system, messages) = self.convert_messages(request.messages);

        let ollama_request = OllamaChatRequest {
            model: self.config.model.clone(),
            messages,
            system,
            stream: false,
            // Ask Ollama to constrain output to JSON when the caller wants it.
            format: request.response_format.as_ref().map(|_| "json".to_string()),
            options: OllamaOptions {
                temperature: request.temperature.unwrap_or(self.config.temperature),
                num_predict: request.max_tokens.unwrap_or(self.config.max_tokens),
            },
        };

        let mut last_error = None;
        // Compute the next-retry delay from the *kind* of failure: rate-limit
        // responses ship a server-suggested wait (typically 60s on Ollama
        // Cloud); generic transient failures and HTTP-200-with-empty-body
        // (parse errors — symptoms of soft rate-limiting from a saturated
        // hosted endpoint) get a jittered linear backoff that's long enough
        // to let the upstream RPM window roll over.
        let mut next_delay = |attempt: u32, err: &LlmError| -> Duration {
            match err {
                LlmError::RateLimited { retry_after_ms } => {
                    Duration::from_millis(*retry_after_ms)
                }
                LlmError::ParseError(_) | LlmError::Unavailable(_) | LlmError::ApiError { .. } => {
                    // 10s, 15s, 20s, … — slow enough to let the per-minute
                    // RPM/TPM window drain on bursty Ollama Cloud loads.
                    Duration::from_millis(10_000 + 5_000 * attempt as u64)
                }
                _ => self.config.retry_delay * 2u32.pow(attempt.min(6)),
            }
        };
        for attempt in 0..=self.config.max_retries {
            // Hold the semaphore for the HTTP send only; release before the
            // retry sleep so other agents in flight can make progress while
            // this agent waits out a 60s rate-limit backoff.
            let result = {
                let _permit = self
                    .inflight
                    .acquire()
                    .await
                    .map_err(|e| LlmError::Unavailable(format!("semaphore closed: {}", e)))?;
                self.send_chat(&ollama_request).await
                // _permit dropped here, before we possibly sleep below
            };
            match result {
                Ok(response) => {
                    return Ok(ChatResponse {
                        id: response.created_at,
                        choices: vec![Choice {
                            index: 0,
                            message: ResponseMessage {
                                role: response.message.role,
                                content: Some(response.message.content),
                            },
                            finish_reason: response.done_reason,
                        }],
                        usage: Some(Usage {
                            prompt_tokens: response.prompt_eval_count.unwrap_or(0),
                            completion_tokens: response.eval_count.unwrap_or(0),
                            total_tokens: response
                                .prompt_eval_count
                                .unwrap_or(0)
                                + response.eval_count.unwrap_or(0),
                        }),
                    });
                }
                Err(e) => {
                    if matches!(e, LlmError::ConfigError(_)) {
                        // Non-recoverable.
                        return Err(e);
                    }
                    warn!(attempt, error = %e, "Ollama request failed");
                    let delay = next_delay(attempt, &e);
                    last_error = Some(e);
                    if attempt < self.config.max_retries {
                        debug!(attempt, delay_ms = delay.as_millis(), "Retrying Ollama request");
                        tokio::time::sleep(delay).await;
                    }
                }
            }
        }

        Err(last_error.unwrap_or(LlmError::Unavailable(
            "Unknown error".to_string(),
        )))
    }

    async fn health_check(&self) -> HealthStatus {
        let url = format!("{}/api/tags", self.config.host);
        match self.client.get(&url).send().await {
            Ok(response) => {
                if response.status().is_success() {
                    HealthStatus::Healthy
                } else {
                    HealthStatus::Degraded {
                        reason: format!("Ollama returned status {}", response.status()),
                    }
                }
            }
            Err(e) => HealthStatus::Unhealthy {
                reason: format!("Connection failed: {}", e),
            },
        }
    }

    fn name(&self) -> &str {
        "ollama"
    }
}

// --- Ollama-specific request/response types ---

#[derive(Debug, Serialize)]
struct OllamaChatRequest {
    model: String,
    messages: Vec<OllamaMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<String>,
    options: OllamaOptions,
}

#[derive(Debug, Serialize)]
struct OllamaMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct OllamaOptions {
    temperature: f32,
    num_predict: usize,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    model: String,
    created_at: String,
    message: OllamaResponseMessage,
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<usize>,
    #[serde(default)]
    eval_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct OllamaResponseMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct OllamaGenerateRequest {
    model: String,
    prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    stream: bool,
    options: OllamaOptions,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateResponse {
    model: String,
    created_at: String,
    response: String,
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<usize>,
    #[serde(default)]
    eval_count: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_config() {
        let mut config = OllamaConfig::default();
        assert!(OllamaProvider::validate_config(&config).is_ok());

        config.host = String::new();
        assert!(OllamaProvider::validate_config(&config).is_err());
    }

    #[test]
    fn test_convert_messages() {
        let provider = OllamaProvider::new(OllamaConfig::default()).unwrap();
        let messages = vec![
            Message {
                role: "system".to_string(),
                content: "You are helpful".to_string(),
            },
            Message {
                role: "user".to_string(),
                content: "Hello".to_string(),
            },
        ];

        let (system, ollama_msgs) = provider.convert_messages(messages);
        assert_eq!(system, Some("You are helpful".to_string()));
        assert_eq!(ollama_msgs.len(), 1);
        assert_eq!(ollama_msgs[0].role, "user");
    }
}
