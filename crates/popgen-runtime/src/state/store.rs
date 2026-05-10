//! Agent store for state queries

use crate::actor::{AgentBriefState, AgentFullState, AgentHandle, AgentPool, QueryKind};
use crate::error::QueryError;
use popgen_core::{AgentId, Memory, Relationship};
use std::sync::Arc;
use std::time::Duration;
use tracing::trace;

/// Agent store provides query interface over the agent pool
pub struct AgentStore {
    /// Agent pool
    pool: Arc<AgentPool>,

    /// Default query timeout
    timeout: Duration,
}

impl AgentStore {
    /// Create a new agent store
    pub fn new(pool: Arc<AgentPool>) -> Self {
        Self {
            pool,
            timeout: Duration::from_secs(5),
        }
    }

    /// Create with custom timeout
    pub fn with_timeout(pool: Arc<AgentPool>, timeout: Duration) -> Self {
        Self { pool, timeout }
    }

    /// Get full state of an agent
    pub async fn get_full_state(&self, id: &AgentId) -> Result<AgentFullState, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::FullState, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::FullState(state) => Ok(*state),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get brief state of an agent (for viewport)
    pub async fn get_brief_state(&self, id: &AgentId) -> Result<AgentBriefState, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::Brief, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::Brief(state) => Ok(state),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get agent position
    pub async fn get_position(&self, id: &AgentId) -> Result<(f32, f32, u8), QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::Position, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::Position { x, y, direction } => Ok((x, y, direction)),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get agent memories
    pub async fn get_memories(&self, id: &AgentId, limit: usize) -> Result<Vec<Memory>, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::Memories { limit }, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::Memories(memories) => Ok(memories),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get agent relationships
    pub async fn get_relationships(&self, id: &AgentId) -> Result<Vec<Relationship>, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::Relationships, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::Relationships(rels) => Ok(rels),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get agent current activity
    pub async fn get_activity(&self, id: &AgentId) -> Result<Option<String>, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::CurrentActivity, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::CurrentActivity(activity) => Ok(activity),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get agent core state (for persistence)
    pub async fn get_core_state(&self, id: &AgentId) -> Result<popgen_core::agent::CoreState, QueryError> {
        let handle = self
            .pool
            .get(id)
            .ok_or_else(|| QueryError::NotFound(*id))?;

        let response = handle
            .query_with_timeout(QueryKind::CoreState, self.timeout)
            .await?;

        match response {
            crate::actor::QueryResponse::CoreState(core) => Ok(*core),
            _ => Err(QueryError::UnexpectedResponse),
        }
    }

    /// Get all agent IDs
    pub fn all_ids(&self) -> Vec<AgentId> {
        self.pool.ids()
    }

    /// Get agent count
    pub fn count(&self) -> usize {
        self.pool.len()
    }

    /// Check if agent exists
    pub fn exists(&self, id: &AgentId) -> bool {
        self.pool.contains(id)
    }

    /// Collect brief states for all agents in a shard (for parallel collection)
    pub async fn collect_brief_states_shard(&self, shard_idx: usize) -> Vec<AgentBriefState> {
        let mut states = Vec::new();

        for handle in self.pool.shard_iter(shard_idx) {
            if let Ok(response) = handle.query_with_timeout(QueryKind::Brief, self.timeout).await {
                if let crate::actor::QueryResponse::Brief(state) = response {
                    states.push(state);
                }
            }
        }

        states
    }

    /// Collect all brief states (parallel across shards)
    pub async fn collect_all_brief_states(&self) -> Vec<AgentBriefState> {
        let shard_count = self.pool.shard_count();
        let mut handles = Vec::with_capacity(shard_count);

        let store = Arc::new(self.pool.clone());
        let timeout = self.timeout;

        for shard_idx in 0..shard_count {
            let pool = store.clone();

            handles.push(tokio::spawn(async move {
                let mut states = Vec::new();

                for handle in pool.shard_iter(shard_idx) {
                    if let Ok(response) = handle.query_with_timeout(QueryKind::Brief, timeout).await {
                        if let crate::actor::QueryResponse::Brief(state) = response {
                            states.push(state);
                        }
                    }
                }

                states
            }));
        }

        let mut all_states = Vec::with_capacity(self.pool.len());

        for handle in handles {
            if let Ok(states) = handle.await {
                all_states.extend(states);
            }
        }

        all_states
    }
}

/// Shared agent store
pub type SharedAgentStore = Arc<AgentStore>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::create_inbox;
    use uuid::Uuid;

    #[test]
    fn test_store_exists() {
        let pool = Arc::new(AgentPool::new(4));
        let store = AgentStore::new(pool.clone());

        let id = AgentId(Uuid::new_v4());
        let (sender, _receiver) = create_inbox(64);
        let handle = AgentHandle::new(id, sender);

        pool.insert(handle);

        assert!(store.exists(&id));
        assert!(!store.exists(&AgentId(Uuid::new_v4())));
    }

    #[test]
    fn test_store_count() {
        let pool = Arc::new(AgentPool::new(4));
        let store = AgentStore::new(pool.clone());

        assert_eq!(store.count(), 0);

        for _ in 0..5 {
            let id = AgentId(Uuid::new_v4());
            let (sender, _receiver) = create_inbox(64);
            pool.insert(AgentHandle::new(id, sender));
        }

        assert_eq!(store.count(), 5);
    }
}
