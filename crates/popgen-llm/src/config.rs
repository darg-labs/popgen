//! LLM service configuration

use std::time::Duration;

/// Configuration for the LLM service
#[derive(Debug, Clone)]
pub struct LlmConfig {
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

    /// Cache capacity (number of entries)
    pub cache_capacity: usize,

    /// Cache TTL (time-to-live)
    pub cache_ttl: Duration,

    /// Maximum batch size
    pub max_batch_size: usize,

    /// Batch timeout (how long to wait for more requests)
    pub batch_timeout: Duration,
}

impl Default for LlmConfig {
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
            cache_capacity: 10000,
            cache_ttl: Duration::from_secs(3600), // 1 hour
            max_batch_size: 20,
            batch_timeout: Duration::from_millis(100),
        }
    }
}

impl LlmConfig {
    /// Create a new config with API key
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            ..Default::default()
        }
    }

    /// Set the API base URL
    pub fn with_api_base(mut self, base: impl Into<String>) -> Self {
        self.api_base = base.into();
        self
    }

    /// Set the model
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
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
        if self.api_key.is_empty() {
            return Err("API key is required".to_string());
        }
        if self.api_base.is_empty() {
            return Err("API base URL is required".to_string());
        }
        if self.model.is_empty() {
            return Err("Model name is required".to_string());
        }
        if self.max_tokens == 0 {
            return Err("Max tokens must be > 0".to_string());
        }
        Ok(())
    }
}
