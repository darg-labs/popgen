//! LLM service trait for agent decision making

use async_trait::async_trait;
use popgen_core::{AgentId, ArchetypeId};
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;

/// LLM service errors
#[derive(Debug, Error)]
pub enum LlmError {
    /// The request to the LLM failed
    #[error("LLM request failed: {0}")]
    RequestFailed(String),

    /// The LLM response could not be parsed
    #[error("LLM response parse error: {0}")]
    ParseError(String),

    /// The provider rate-limited the request
    #[error("Rate limited")]
    RateLimited,

    /// The request timed out
    #[error("Timeout")]
    Timeout,

    /// The LLM service is unavailable
    #[error("Service unavailable")]
    Unavailable,
}

/// Compact structured features used for archetype clustering.
///
/// Carried alongside the formatted prompt strings so routers can cluster agents
/// on numeric state without parsing prose. All values are the agent's raw
/// cognitive state at request time.
#[derive(Debug, Clone, Default)]
pub struct AgentFeatures {
    /// Maslow needs `[physiological, safety, social, esteem, financial]`, each 0..1.
    pub needs: [f32; 5],
    /// PAD pleasure, -1..1.
    pub pleasure: f32,
    /// PAD arousal, -1..1.
    pub arousal: f32,
    /// Big-Five extraversion, 0..1.
    pub extraversion: f32,
}

/// Decision request sent to LLM
#[derive(Debug, Clone)]
pub struct DecisionRequest {
    /// Agent making the decision
    pub agent_id: AgentId,

    /// Agent archetype (for batching)
    pub archetype: ArchetypeId,

    /// Structured features for clustering (not sent to the LLM directly).
    pub features: AgentFeatures,

    /// System prompt (agent persona)
    pub system_prompt: String,

    /// Current situation description
    pub situation: String,

    /// Recent memories (formatted)
    pub memories: Vec<String>,

    /// Current needs (formatted)
    pub needs_summary: String,

    /// Current emotions (formatted)
    pub emotions_summary: String,

    /// Available actions
    pub available_actions: Vec<String>,

    /// Additional context
    pub context: HashMap<String, String>,
}

/// Decision response from LLM
#[derive(Debug, Clone)]
pub struct Decision {
    /// Chosen action
    pub action: String,

    /// Action parameters
    pub parameters: HashMap<String, String>,

    /// Reasoning (for debugging)
    pub reasoning: Option<String>,

    /// Internal thoughts (memory formation)
    pub internal_thought: Option<String>,

    /// Dialogue (if speaking)
    pub dialogue: Option<String>,

    /// Confidence (0.0-1.0)
    pub confidence: f32,
}

impl Default for Decision {
    fn default() -> Self {
        Self {
            action: "idle".to_string(),
            parameters: HashMap::new(),
            reasoning: None,
            internal_thought: None,
            dialogue: None,
            confidence: 1.0,
        }
    }
}

/// Trait for LLM service implementations
#[async_trait]
pub trait LlmService: Send + Sync {
    /// Make a single decision
    async fn decide(&self, request: DecisionRequest) -> Result<Decision, LlmError>;

    /// Batch decisions for agents of the same archetype
    async fn batch_decide(
        &self,
        archetype: ArchetypeId,
        requests: Vec<DecisionRequest>,
    ) -> Result<Vec<(AgentId, Decision)>, LlmError>;

    /// Check decision cache
    fn check_cache(&self, request: &DecisionRequest) -> Option<Decision>;

    /// Get cache hit rate
    fn cache_hit_rate(&self) -> f64;

    /// Get pending request count
    fn pending_requests(&self) -> usize;
}

/// No-op LLM service (returns default decisions)
pub struct NoOpLlmService {
    /// Cache hit rate (always 1.0 for no-op)
    cache_hit_rate: f64,
}

impl NoOpLlmService {
    /// Create a no-op service that never calls an LLM
    pub fn new() -> Self {
        Self {
            cache_hit_rate: 1.0,
        }
    }
}

impl Default for NoOpLlmService {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmService for NoOpLlmService {
    async fn decide(&self, request: DecisionRequest) -> Result<Decision, LlmError> {
        // Return a default decision based on needs
        let action = if request.needs_summary.contains("hungry") {
            "eat"
        } else if request.needs_summary.contains("tired") {
            "sleep"
        } else if request.needs_summary.contains("lonely") {
            "socialize"
        } else {
            // Random action from available
            request
                .available_actions
                .first()
                .map(|s| s.as_str())
                .unwrap_or("idle")
        };

        Ok(Decision {
            action: action.to_string(),
            parameters: HashMap::new(),
            reasoning: Some("NoOp decision based on needs".to_string()),
            internal_thought: None,
            dialogue: None,
            confidence: 1.0,
        })
    }

    async fn batch_decide(
        &self,
        _archetype: ArchetypeId,
        requests: Vec<DecisionRequest>,
    ) -> Result<Vec<(AgentId, Decision)>, LlmError> {
        let mut results = Vec::with_capacity(requests.len());

        for request in requests {
            let agent_id = request.agent_id;
            let decision = self.decide(request).await?;
            results.push((agent_id, decision));
        }

        Ok(results)
    }

    fn check_cache(&self, _request: &DecisionRequest) -> Option<Decision> {
        // No caching in no-op service
        None
    }

    fn cache_hit_rate(&self) -> f64 {
        self.cache_hit_rate
    }

    fn pending_requests(&self) -> usize {
        0
    }
}

/// Shared LLM service handle
pub type SharedLlmService = Arc<dyn LlmService>;

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[tokio::test]
    async fn test_noop_llm_service() {
        let service = NoOpLlmService::new();

        let request = DecisionRequest {
            agent_id: AgentId(Uuid::new_v4()),
            archetype: ArchetypeId(1),
            features: AgentFeatures::default(),
            system_prompt: "Test agent".to_string(),
            situation: "At home".to_string(),
            memories: vec![],
            needs_summary: "hungry".to_string(),
            emotions_summary: "neutral".to_string(),
            available_actions: vec!["eat".to_string(), "sleep".to_string()],
            context: HashMap::new(),
        };

        let decision = service.decide(request).await.unwrap();
        assert_eq!(decision.action, "eat");
    }

    #[tokio::test]
    async fn test_noop_batch_decide() {
        let service = NoOpLlmService::new();

        let requests: Vec<DecisionRequest> = (0..3)
            .map(|_| DecisionRequest {
                agent_id: AgentId(Uuid::new_v4()),
                archetype: ArchetypeId(1),
                features: AgentFeatures::default(),
                system_prompt: "Test".to_string(),
                situation: "Home".to_string(),
                memories: vec![],
                needs_summary: "ok".to_string(),
                emotions_summary: "neutral".to_string(),
                available_actions: vec!["idle".to_string()],
                context: HashMap::new(),
            })
            .collect();

        let results = service
            .batch_decide(ArchetypeId(1), requests)
            .await
            .unwrap();
        assert_eq!(results.len(), 3);
    }
}
