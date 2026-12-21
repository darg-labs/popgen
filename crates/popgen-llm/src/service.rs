//! LlmService implementation

use crate::cache::DecisionCache;
use crate::config::LlmConfig;
use crate::error::{LlmError, LlmResult};
use crate::prompt;
use crate::provider::{ChatRequest, LlmProvider, Message};
use async_trait::async_trait;
use popgen_core::{AgentId, ArchetypeId};
use popgen_runtime::integration::{
    Decision, DecisionRequest, LlmError as RuntimeLlmError, LlmService,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

/// Cumulative cost metrics for an LLM service.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlmMetrics {
    /// Real provider API calls made (cache hits excluded).
    pub calls: usize,
    /// Total prompt tokens across calls.
    pub prompt_tokens: usize,
    /// Total completion tokens across calls.
    pub completion_tokens: usize,
}

impl LlmMetrics {
    /// Total tokens (prompt + completion).
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens + self.completion_tokens
    }
}

/// Generic LLM service that uses a provider trait
pub struct GenericLlmService {
    provider: Box<dyn LlmProvider>,
    cache: Arc<DecisionCache>,
    pending: AtomicUsize,
    semaphore: Arc<Semaphore>,
    // Cost counters (real API calls only).
    calls: AtomicUsize,
    prompt_tokens: AtomicUsize,
    completion_tokens: AtomicUsize,
}

impl GenericLlmService {
    /// Create a new generic LLM service
    pub fn new(
        provider: Box<dyn LlmProvider>,
        cache: Arc<DecisionCache>,
        max_concurrent: usize,
    ) -> Self {
        info!(
            "Generic LLM service initialized with {} max concurrent requests",
            max_concurrent
        );
        Self {
            provider,
            cache,
            pending: AtomicUsize::new(0),
            semaphore: Arc::new(Semaphore::new(max_concurrent)),
            calls: AtomicUsize::new(0),
            prompt_tokens: AtomicUsize::new(0),
            completion_tokens: AtomicUsize::new(0),
        }
    }

    /// Snapshot the cumulative cost metrics (real API calls only).
    pub fn metrics(&self) -> LlmMetrics {
        LlmMetrics {
            calls: self.calls.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
        }
    }

    /// Create with provider and config
    pub fn from_config(provider: Box<dyn LlmProvider>, config: &LlmConfig) -> LlmResult<Self> {
        let cache = Arc::new(DecisionCache::new(config.cache_capacity, config.cache_ttl));
        Ok(Self::new(provider, cache, config.max_batch_size))
    }

    /// Make a decision request (internal implementation)
    async fn make_decision(&self, request: &DecisionRequest) -> LlmResult<Decision> {
        let messages = prompt::format_messages(request);

        let chat_request = ChatRequest {
            model: "default".to_string(),
            messages: messages
                .into_iter()
                .map(|m| Message {
                    role: m.role,
                    content: m.content,
                })
                .collect(),
            max_tokens: Some(256),
            temperature: Some(0.7),
            response_format: Some(crate::provider::ResponseFormat {
                format_type: "json_object".to_string(),
            }),
        };

        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|e| LlmError::Unavailable(e.to_string()))?;

        let response = self.provider.chat(chat_request).await?;

        // Record real cost (this path is only reached on a cache miss).
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(usage) = &response.usage {
            self.prompt_tokens
                .fetch_add(usage.prompt_tokens, Ordering::Relaxed);
            self.completion_tokens
                .fetch_add(usage.completion_tokens, Ordering::Relaxed);
        }

        let content = response
            .content()
            .ok_or_else(|| LlmError::ParseError("No content in response".to_string()))?;

        parse_decision(content)
    }
}

#[async_trait]
impl LlmService for GenericLlmService {
    async fn decide(&self, request: DecisionRequest) -> Result<Decision, RuntimeLlmError> {
        let cache_key = DecisionCache::make_key(
            &request.system_prompt,
            &request.situation,
            &request.needs_summary,
            &request.emotions_summary,
            &request.available_actions,
        );

        if let Some(cached) = self.cache.get(&cache_key) {
            debug!(agent_id = ?request.agent_id, "Cache hit");
            return Ok(cached);
        }

        self.pending.fetch_add(1, Ordering::Relaxed);
        let result = self.make_decision(&request).await;
        self.pending.fetch_sub(1, Ordering::Relaxed);

        match result {
            Ok(decision) => {
                self.cache.put(cache_key, decision.clone());
                debug!(agent_id = ?request.agent_id, action = %decision.action, "Decision made");
                Ok(decision)
            }
            Err(e) => {
                warn!(agent_id = ?request.agent_id, error = %e, "Decision failed");
                Err(e.into())
            }
        }
    }

    async fn batch_decide(
        &self,
        archetype: ArchetypeId,
        requests: Vec<DecisionRequest>,
    ) -> Result<Vec<(AgentId, Decision)>, RuntimeLlmError> {
        let mut results = Vec::with_capacity(requests.len());

        for request in requests {
            let agent_id = request.agent_id;
            match self.decide(request).await {
                Ok(decision) => {
                    results.push((agent_id, decision));
                }
                Err(e) => {
                    warn!(agent_id = ?agent_id, error = %e, "Batch request failed, using default");
                    results.push((agent_id, Decision::default()));
                }
            }
        }

        debug!(archetype = ?archetype, count = results.len(), "Batch completed");
        Ok(results)
    }

    fn check_cache(&self, request: &DecisionRequest) -> Option<Decision> {
        let cache_key = DecisionCache::make_key(
            &request.system_prompt,
            &request.situation,
            &request.needs_summary,
            &request.emotions_summary,
            &request.available_actions,
        );
        self.cache.get(&cache_key)
    }

    fn cache_hit_rate(&self) -> f64 {
        self.cache.hit_rate()
    }

    fn pending_requests(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }
}

/// OpenAI-compatible LLM service (legacy, delegates to GenericLlmService)
pub struct OpenAiLlmService {
    inner: GenericLlmService,
}

impl OpenAiLlmService {
    /// Create a new service with configuration
    pub fn new(config: LlmConfig) -> LlmResult<Self> {
        let provider = crate::create_provider(&config)?;
        let cache = Arc::new(DecisionCache::new(config.cache_capacity, config.cache_ttl));
        let inner = GenericLlmService::new(provider, cache, config.max_batch_size);
        Ok(Self { inner })
    }

    /// Create with custom cache
    pub fn with_cache(config: LlmConfig, cache: Arc<DecisionCache>) -> LlmResult<Self> {
        let provider = crate::create_provider(&config)?;
        let inner = GenericLlmService::new(provider, cache, config.max_batch_size);
        Ok(Self { inner })
    }

    /// Get rate limiter statistics (legacy compatibility)
    pub fn rate_limiter_stats(&self) -> crate::rate_limiter::RateLimiterStats {
        crate::rate_limiter::RateLimiterStats {
            requests_in_window: self.inner.pending_requests(),
            tokens_in_window: 0,
            rpm_limit: 60,
            tpm_limit: 90000,
            rpm_remaining: 60,
            tpm_remaining: 90000,
        }
    }
}

#[async_trait]
impl LlmService for OpenAiLlmService {
    async fn decide(&self, request: DecisionRequest) -> Result<Decision, RuntimeLlmError> {
        self.inner.decide(request).await
    }

    async fn batch_decide(
        &self,
        archetype: ArchetypeId,
        requests: Vec<DecisionRequest>,
    ) -> Result<Vec<(AgentId, Decision)>, RuntimeLlmError> {
        self.inner.batch_decide(archetype, requests).await
    }

    fn check_cache(&self, request: &DecisionRequest) -> Option<Decision> {
        self.inner.check_cache(request)
    }

    fn cache_hit_rate(&self) -> f64 {
        self.inner.cache_hit_rate()
    }

    fn pending_requests(&self) -> usize {
        self.inner.pending_requests()
    }
}

/// Parse a decision from JSON response.
///
/// Reasoning models (notably `gpt-oss:20b` on Ollama Cloud) often wrap the
/// JSON object in a markdown code fence (```json … ```), even when the system
/// prompt explicitly asks for raw JSON. Rather than fail those responses
/// (which silently demote agents to the heuristic and contaminates LLM-vs-
/// heuristic comparisons), we strip the fence first.
fn parse_decision(content: &str) -> LlmResult<Decision> {
    let cleaned = extract_json_object(content);
    let value: serde_json::Value = serde_json::from_str(cleaned)
        .map_err(|e| LlmError::ParseError(format!("Invalid JSON: {}", e)))?;

    let action = value
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("idle")
        .to_string();

    let parameters: HashMap<String, String> = value
        .get("parameters")
        .and_then(|v| v.as_object())
        .map(|obj| {
            obj.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();

    let reasoning = value
        .get("reasoning")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let internal_thought = value
        .get("internal_thought")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let dialogue = value
        .get("dialogue")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let confidence = value
        .get("confidence")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(1.0);

    Ok(Decision {
        action,
        parameters,
        reasoning,
        internal_thought,
        dialogue,
        confidence,
    })
}

/// Strip a possible markdown code fence and return the JSON object substring.
///
/// Handles three common cases:
/// 1. Raw JSON object — returned as-is (after trim).
/// 2. ```json … ``` fenced — strip the fence; the model's thinking-trail
///    sometimes precedes the fence, so we anchor on the first `{` after the
///    fence opener.
/// 3. Free text with an embedded JSON object — locate the first `{` and the
///    matching last `}` (last byte-aligned slice that parses as JSON).
fn extract_json_object(s: &str) -> &str {
    let trimmed = s.trim();
    if trimmed.starts_with('{') {
        return trimmed;
    }
    // Find a JSON-ish window between the first '{' and the last '}'.
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            return &trimmed[start..=end];
        }
    }
    trimmed
}

/// Mock LLM service for testing
pub struct MockLlmService {
    response: Decision,
    cache: Arc<DecisionCache>,
    call_count: AtomicUsize,
}

impl MockLlmService {
    /// Create a new mock service
    pub fn new() -> Self {
        Self {
            response: Decision::default(),
            cache: Arc::new(DecisionCache::default()),
            call_count: AtomicUsize::new(0),
        }
    }

    /// Set the response to return
    pub fn with_response(mut self, response: Decision) -> Self {
        self.response = response;
        self
    }

    /// Get call count
    pub fn call_count(&self) -> usize {
        self.call_count.load(Ordering::Relaxed)
    }
}

impl Default for MockLlmService {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmService for MockLlmService {
    async fn decide(&self, _request: DecisionRequest) -> Result<Decision, RuntimeLlmError> {
        self.call_count.fetch_add(1, Ordering::Relaxed);
        Ok(self.response.clone())
    }

    async fn batch_decide(
        &self,
        _archetype: ArchetypeId,
        requests: Vec<DecisionRequest>,
    ) -> Result<Vec<(AgentId, Decision)>, RuntimeLlmError> {
        Ok(requests
            .into_iter()
            .map(|r| {
                self.call_count.fetch_add(1, Ordering::Relaxed);
                (r.agent_id, self.response.clone())
            })
            .collect())
    }

    fn check_cache(&self, request: &DecisionRequest) -> Option<Decision> {
        let key = DecisionCache::make_key(
            &request.system_prompt,
            &request.situation,
            &request.needs_summary,
            &request.emotions_summary,
            &request.available_actions,
        );
        self.cache.get(&key)
    }

    fn cache_hit_rate(&self) -> f64 {
        self.cache.hit_rate()
    }

    fn pending_requests(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn test_parse_decision() {
        let json = r#"{
            "action": "greet",
            "parameters": {"target": "customer"},
            "reasoning": "Customer walked in",
            "internal_thought": "Should be friendly",
            "dialogue": "Welcome!",
            "confidence": 0.9
        }"#;

        let decision = parse_decision(json).unwrap();
        assert_eq!(decision.action, "greet");
        assert_eq!(
            decision.parameters.get("target"),
            Some(&"customer".to_string())
        );
        assert_eq!(decision.reasoning, Some("Customer walked in".to_string()));
        assert_eq!(decision.dialogue, Some("Welcome!".to_string()));
        assert!((decision.confidence - 0.9).abs() < 0.001);
    }

    #[test]
    fn test_parse_minimal_decision() {
        let json = r#"{"action": "idle"}"#;
        let decision = parse_decision(json).unwrap();
        assert_eq!(decision.action, "idle");
        assert!(decision.parameters.is_empty());
    }

    #[tokio::test]
    async fn test_mock_service() {
        let response = Decision {
            action: "test_action".to_string(),
            ..Default::default()
        };
        let service = MockLlmService::new().with_response(response);

        let request = DecisionRequest {
            agent_id: AgentId(Uuid::new_v4()),
            archetype: ArchetypeId(1),
            features: popgen_runtime::integration::AgentFeatures::default(),
            system_prompt: "test".to_string(),
            situation: "test".to_string(),
            memories: vec![],
            needs_summary: "ok".to_string(),
            emotions_summary: "neutral".to_string(),
            available_actions: vec![],
            context: HashMap::new(),
        };

        let decision = service.decide(request).await.unwrap();
        assert_eq!(decision.action, "test_action");
        assert_eq!(service.call_count(), 1);
    }
}
