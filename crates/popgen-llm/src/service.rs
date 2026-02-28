//! LlmService implementation

use crate::cache::DecisionCache;
use crate::client::LlmClient;
use crate::config::LlmConfig;
use crate::error::{LlmError, LlmResult};
use crate::prompt;
use async_trait::async_trait;
use popgen_core::{AgentId, ArchetypeId};
use popgen_runtime::integration::{
    Decision, DecisionRequest, LlmError as RuntimeLlmError, LlmService,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// OpenAI-compatible LLM service
pub struct OpenAiLlmService {
    /// HTTP client
    client: Arc<LlmClient>,
    /// Response cache
    cache: Arc<DecisionCache>,
    /// Pending request counter
    pending: AtomicUsize,
}

impl OpenAiLlmService {
    /// Create a new service with configuration
    pub fn new(config: LlmConfig) -> LlmResult<Self> {
        let cache = Arc::new(DecisionCache::new(config.cache_capacity, config.cache_ttl));
        let client = Arc::new(LlmClient::new(config)?);

        info!("OpenAI LLM service initialized");

        Ok(Self {
            client,
            cache,
            pending: AtomicUsize::new(0),
        })
    }

    /// Create with custom cache
    pub fn with_cache(config: LlmConfig, cache: Arc<DecisionCache>) -> LlmResult<Self> {
        let client = Arc::new(LlmClient::new(config)?);

        Ok(Self {
            client,
            cache,
            pending: AtomicUsize::new(0),
        })
    }

    /// Make a decision request (internal implementation)
    async fn make_decision(&self, request: &DecisionRequest) -> LlmResult<Decision> {
        // Format messages
        let messages = prompt::format_messages(request);

        // Send to API
        let response = self.client.chat_completion(messages).await?;

        // Parse response
        let content = response
            .content()
            .ok_or_else(|| LlmError::ParseError("No content in response".to_string()))?;

        parse_decision(content)
    }
}

#[async_trait]
impl LlmService for OpenAiLlmService {
    async fn decide(&self, request: DecisionRequest) -> Result<Decision, RuntimeLlmError> {
        // Generate cache key
        let cache_key = DecisionCache::make_key(
            &request.system_prompt,
            &request.situation,
            &request.needs_summary,
            &request.emotions_summary,
            &request.available_actions,
        );

        // Check cache
        if let Some(cached) = self.cache.get(&cache_key) {
            debug!(agent_id = ?request.agent_id, "Cache hit");
            return Ok(cached);
        }

        // Make request
        self.pending.fetch_add(1, Ordering::Relaxed);
        let result = self.make_decision(&request).await;
        self.pending.fetch_sub(1, Ordering::Relaxed);

        match result {
            Ok(decision) => {
                // Store in cache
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
        // For now, process sequentially with caching
        // Future improvement: Use batching API if available
        let mut results = Vec::with_capacity(requests.len());

        for request in requests {
            let agent_id = request.agent_id;
            match self.decide(request).await {
                Ok(decision) => {
                    results.push((agent_id, decision));
                }
                Err(e) => {
                    // Return default decision on error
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

/// Parse a decision from JSON response
fn parse_decision(content: &str) -> LlmResult<Decision> {
    // Try to parse as JSON
    let value: serde_json::Value = serde_json::from_str(content)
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

/// Mock LLM service for testing
pub struct MockLlmService {
    /// Response to return
    response: Decision,
    /// Cache
    cache: Arc<DecisionCache>,
    /// Call count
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
        assert_eq!(decision.parameters.get("target"), Some(&"customer".to_string()));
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
