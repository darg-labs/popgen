//! LLM service configuration

use std::time::Duration;

/// Configuration for the LLM service
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Provider configuration
    pub provider: ProviderConfig,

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

    /// Rate limit requests per minute
    pub rate_limit_rpm: u32,

    /// Rate limit tokens per minute
    pub rate_limit_tpm: u32,

    /// Cache capacity (number of entries)
    pub cache_capacity: usize,

    /// Cache TTL (time-to-live)
    pub cache_ttl: Duration,

    /// Maximum batch size
    pub max_batch_size: usize,

    /// Batch timeout (how long to wait for more requests)
    pub batch_timeout: Duration,
}

/// Provider-specific configuration
#[derive(Debug, Clone)]
pub enum ProviderConfig {
    /// OpenAI-compatible provider
    OpenAi {
        /// API base URL (e.g., "https://api.openai.com/v1")
        api_base: String,
        /// API key for authentication
        api_key: String,
        /// Model to use (e.g., "gpt-4", "gpt-3.5-turbo")
        model: String,
    },
    /// Ollama provider
    Ollama {
        /// Ollama host URL (e.g., "https://api.ollama.com")
        host: String,
        /// Model to use (e.g., "minimax-text-01-v2", "llama3.2")
        model: String,
        /// API key for hosted endpoints (Ollama Cloud); `None` for local Ollama.
        api_key: Option<String>,
    },
    /// Anthropic provider
    Anthropic {
        /// API key for authentication
        api_key: String,
        /// Model to use (e.g., "claude-3-5-sonnet")
        model: String,
    },
    /// Mock provider for testing
    Mock,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: ProviderConfig::Ollama {
                host: "https://api.ollama.com".to_string(),
                model: "minimax-text-01-v2".to_string(),
                api_key: None,
            },
            max_tokens: 256,
            temperature: 0.7,
            timeout: Duration::from_secs(60),
            // Fail-fast: 2 retries (3 total attempts) per call. Beyond that
            // the agent falls back to the heuristic for that tick. See
            // OllamaConfig docs for the empirical reasoning.
            max_retries: 2,
            retry_delay: Duration::from_millis(1000),
            rate_limit_rpm: 60,
            rate_limit_tpm: 90000,
            cache_capacity: 10000,
            cache_ttl: Duration::from_secs(3600), // 1 hour
            max_batch_size: 20,
            batch_timeout: Duration::from_millis(100),
        }
    }
}

impl LlmConfig {
    /// Create a new config with an OpenAI provider
    pub fn with_openai(api_key: impl Into<String>) -> Self {
        Self {
            provider: ProviderConfig::OpenAi {
                api_base: "https://api.openai.com/v1".to_string(),
                api_key: api_key.into(),
                model: "gpt-3.5-turbo".to_string(),
            },
            ..Default::default()
        }
    }

    /// Create a new config with an Ollama provider
    pub fn with_ollama(host: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: ProviderConfig::Ollama {
                host: host.into(),
                model: model.into(),
                api_key: None,
            },
            ..Default::default()
        }
    }

    /// Create a new config with an Ollama Cloud provider (hosted, authenticated).
    pub fn with_ollama_cloud(
        host: impl Into<String>,
        model: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            provider: ProviderConfig::Ollama {
                host: host.into(),
                model: model.into(),
                api_key: Some(api_key.into()),
            },
            ..Default::default()
        }
    }

    /// Create a new config from environment variables
    pub fn from_env() -> Result<Self, String> {
        let provider = std::env::var("LLM_PROVIDER").unwrap_or_else(|_| "ollama".to_string());

        let provider_config = match provider.as_str() {
            "openai" => {
                let api_key = std::env::var("OPENAI_API_KEY")
                    .map_err(|_| "OPENAI_API_KEY is required".to_string())?;
                let api_base = std::env::var("OPENAI_API_BASE")
                    .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
                let model =
                    std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-3.5-turbo".to_string());
                ProviderConfig::OpenAi {
                    api_base,
                    api_key,
                    model,
                }
            }
            _ => {
                // "ollama" and the default
                let host = std::env::var("OLLAMA_HOST")
                    .unwrap_or_else(|_| "https://api.ollama.com".to_string());
                let model = std::env::var("OLLAMA_MODEL")
                    .unwrap_or_else(|_| "minimax-text-01-v2".to_string());
                let api_key = std::env::var("OLLAMA_API_KEY").ok();
                ProviderConfig::Ollama {
                    host,
                    model,
                    api_key,
                }
            }
        };

        Ok(Self {
            provider: provider_config,
            ..Default::default()
        })
    }

    /// Set max tokens
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set temperature
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature.clamp(0.0, 2.0);
        self
    }

    /// Set timeout
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set rate limits
    pub fn with_rate_limits(mut self, rpm: u32, tpm: u32) -> Self {
        self.rate_limit_rpm = rpm;
        self.rate_limit_tpm = tpm;
        self
    }

    /// Set cache settings
    pub fn with_cache(mut self, capacity: usize, ttl: Duration) -> Self {
        self.cache_capacity = capacity;
        self.cache_ttl = ttl;
        self
    }

    /// Set batch settings
    pub fn with_batch(mut self, max_size: usize, timeout: Duration) -> Self {
        self.max_batch_size = max_size;
        self.batch_timeout = timeout;
        self
    }

    /// Validate the configuration
    pub fn validate(&self) -> Result<(), String> {
        match &self.provider {
            ProviderConfig::OpenAi {
                api_key,
                api_base,
                model,
            } => {
                if api_key.is_empty() {
                    return Err("API key is required".to_string());
                }
                if api_base.is_empty() {
                    return Err("API base URL is required".to_string());
                }
                if model.is_empty() {
                    return Err("Model name is required".to_string());
                }
            }
            ProviderConfig::Ollama { host, model, .. } => {
                if host.is_empty() {
                    return Err("Ollama host is required".to_string());
                }
                if model.is_empty() {
                    return Err("Ollama model is required".to_string());
                }
            }
            ProviderConfig::Anthropic { api_key, model } => {
                if api_key.is_empty() {
                    return Err("API key is required".to_string());
                }
                if model.is_empty() {
                    return Err("Model name is required".to_string());
                }
            }
            ProviderConfig::Mock => {}
        }
        if self.max_tokens == 0 {
            return Err("Max tokens must be > 0".to_string());
        }
        Ok(())
    }
}
