//! Sharded agent pool for scalable access

use crate::actor::AgentHandle;
use dashmap::DashMap;
use popgen_core::AgentId;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Sharded agent pool for scalable concurrent access
pub struct AgentPool {
    /// Number of shards
    shard_count: usize,

    /// Sharded agent handle storage
    shards: Vec<DashMap<AgentId, AgentHandle>>,

    /// Total agent count (cached for fast access)
    count: AtomicUsize,
}

impl AgentPool {
    /// Create a new agent pool with the specified number of shards
    pub fn new(shard_count: usize) -> Self {
        let shard_count = shard_count.max(1);
        let shards = (0..shard_count)
            .map(|_| DashMap::with_capacity(10000 / shard_count))
            .collect();

        Self {
            shard_count,
            shards,
            count: AtomicUsize::new(0),
        }
    }

    /// Get shard index for an agent ID
    fn shard_for(&self, id: &AgentId) -> usize {
        // Use UUID bytes for consistent hashing
        let bytes = id.0.as_bytes();
        let hash = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        (hash as usize) % self.shard_count
    }

    /// Insert an agent handle
    pub fn insert(&self, handle: AgentHandle) {
        let shard = self.shard_for(&handle.id);
        let existed = self.shards[shard].insert(handle.id, handle).is_some();
        if !existed {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Get an agent handle by ID
    pub fn get(&self, id: &AgentId) -> Option<AgentHandle> {
        let shard = self.shard_for(id);
        self.shards[shard].get(id).map(|h| h.clone())
    }

    /// Remove an agent
    pub fn remove(&self, id: &AgentId) -> Option<AgentHandle> {
        let shard = self.shard_for(id);
        let removed = self.shards[shard].remove(id).map(|(_, h)| h);
        if removed.is_some() {
            self.count.fetch_sub(1, Ordering::Relaxed);
        }
        removed
    }

    /// Check if an agent exists
    pub fn contains(&self, id: &AgentId) -> bool {
        let shard = self.shard_for(id);
        self.shards[shard].contains_key(id)
    }

    /// Get total agent count
    pub fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    /// Check if pool is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get number of shards
    pub fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Iterate over all agents in a specific shard
    pub fn shard_iter(&self, shard_idx: usize) -> impl Iterator<Item = AgentHandle> + '_ {
        self.shards[shard_idx % self.shard_count]
            .iter()
            .map(|entry| entry.value().clone())
    }

    /// Iterate over all agent IDs
    pub fn ids(&self) -> Vec<AgentId> {
        let mut ids = Vec::with_capacity(self.len());
        for shard in &self.shards {
            for entry in shard.iter() {
                ids.push(*entry.key());
            }
        }
        ids
    }

    /// Get all handles (expensive - use for small populations or debugging)
    pub fn all_handles(&self) -> Vec<AgentHandle> {
        let mut handles = Vec::with_capacity(self.len());
        for shard in &self.shards {
            for entry in shard.iter() {
                handles.push(entry.value().clone());
            }
        }
        handles
    }

    /// Clear all agents
    pub fn clear(&self) {
        for shard in &self.shards {
            shard.clear();
        }
        self.count.store(0, Ordering::Relaxed);
    }
}

impl Default for AgentPool {
    fn default() -> Self {
        Self::new(num_cpus::get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::create_inbox;
    use uuid::Uuid;

    #[test]
    fn test_pool_insert_get() {
        let pool = AgentPool::new(4);
        let id = AgentId(Uuid::new_v4());
        let (sender, _receiver) = create_inbox(64);
        let handle = AgentHandle::new(id, sender);

        pool.insert(handle);
        assert_eq!(pool.len(), 1);
        assert!(pool.contains(&id));

        let retrieved = pool.get(&id);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().id, id);
    }

    #[test]
    fn test_pool_remove() {
        let pool = AgentPool::new(4);
        let id = AgentId(Uuid::new_v4());
        let (sender, _receiver) = create_inbox(64);
        let handle = AgentHandle::new(id, sender);

        pool.insert(handle);
        assert_eq!(pool.len(), 1);

        let removed = pool.remove(&id);
        assert!(removed.is_some());
        assert_eq!(pool.len(), 0);
        assert!(!pool.contains(&id));
    }
}
