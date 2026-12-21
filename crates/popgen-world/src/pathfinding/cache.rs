//! Path caching with LRU eviction

use super::WorldPath;
use lru::LruCache;
use parking_lot::Mutex;
use popgen_core::NodeId;
use std::num::NonZeroUsize;
use std::time::Instant;

/// Cached path entry
struct CachedPath {
    /// The computed path
    path: WorldPath,
    /// When the path was computed
    created_at: Instant,
}

/// LRU cache for paths
pub struct PathCache {
    /// The cache itself
    cache: Mutex<LruCache<(NodeId, NodeId), CachedPath>>,
    /// Maximum age for cache entries (in seconds)
    max_age_secs: u64,
    /// Cache hit counter
    hits: std::sync::atomic::AtomicU64,
    /// Cache miss counter
    misses: std::sync::atomic::AtomicU64,
}

impl PathCache {
    /// Create a new path cache with the given capacity
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity).unwrap_or(NonZeroUsize::new(1000).unwrap());
        Self {
            cache: Mutex::new(LruCache::new(cap)),
            max_age_secs: 300, // 5 minutes default
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Create a new path cache with custom max age
    pub fn with_max_age(capacity: usize, max_age_secs: u64) -> Self {
        let mut cache = Self::new(capacity);
        cache.max_age_secs = max_age_secs;
        cache
    }

    /// Try to get a cached path
    pub fn get(&self, from: NodeId, to: NodeId) -> Option<WorldPath> {
        let mut cache = self.cache.lock();
        let key = (from, to);

        if let Some(entry) = cache.get(&key) {
            // Check if entry is still fresh
            if entry.created_at.elapsed().as_secs() < self.max_age_secs {
                self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(entry.path.clone());
            }
            // Entry is stale, remove it
            cache.pop(&key);
        }

        self.misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        None
    }

    /// Insert a path into the cache
    pub fn insert(&self, from: NodeId, to: NodeId, path: WorldPath) {
        let mut cache = self.cache.lock();
        cache.put(
            (from, to),
            CachedPath {
                path,
                created_at: Instant::now(),
            },
        );
    }

    /// Invalidate all paths that include a specific node
    ///
    /// Call this when a node's connections change.
    pub fn invalidate(&self, node: NodeId) {
        let mut cache = self.cache.lock();

        // Collect keys to remove (paths that include this node)
        let keys_to_remove: Vec<_> = cache
            .iter()
            .filter(|((from, to), entry)| {
                *from == node || *to == node || entry.path.nodes.contains(&node)
            })
            .map(|(k, _)| *k)
            .collect();

        for key in keys_to_remove {
            cache.pop(&key);
        }
    }

    /// Clear the entire cache
    pub fn clear(&self) {
        self.cache.lock().clear();
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        let cache = self.cache.lock();
        let hits = self.hits.load(std::sync::atomic::Ordering::Relaxed);
        let misses = self.misses.load(std::sync::atomic::Ordering::Relaxed);
        let total = hits + misses;

        CacheStats {
            size: cache.len(),
            capacity: cache.cap().get(),
            hits,
            misses,
            hit_rate: if total > 0 {
                hits as f64 / total as f64
            } else {
                0.0
            },
        }
    }
}

impl Default for PathCache {
    fn default() -> Self {
        Self::new(10000)
    }
}

/// Cache statistics
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Current number of entries
    pub size: usize,
    /// Maximum capacity
    pub capacity: usize,
    /// Number of cache hits
    pub hits: u64,
    /// Number of cache misses
    pub misses: u64,
    /// Hit rate (0.0 to 1.0)
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_path(from: NodeId, to: NodeId) -> WorldPath {
        WorldPath {
            nodes: vec![from, NodeId(99), to],
            segments: vec![],
            total_cost: 1.0,
            total_time: 60.0,
        }
    }

    #[test]
    fn test_insert_and_get() {
        let cache = PathCache::new(100);
        let path = create_test_path(NodeId(1), NodeId(5));

        cache.insert(NodeId(1), NodeId(5), path.clone());

        let retrieved = cache.get(NodeId(1), NodeId(5));
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().nodes.len(), path.nodes.len());
    }

    #[test]
    fn test_cache_miss() {
        let cache = PathCache::new(100);

        let result = cache.get(NodeId(1), NodeId(5));
        assert!(result.is_none());
    }

    #[test]
    fn test_invalidate() {
        let cache = PathCache::new(100);

        // Insert paths that include node 99
        cache.insert(NodeId(1), NodeId(5), create_test_path(NodeId(1), NodeId(5)));
        cache.insert(NodeId(2), NodeId(6), create_test_path(NodeId(2), NodeId(6)));

        // Invalidate node 99 (which is in both paths)
        cache.invalidate(NodeId(99));

        // Both should be gone
        assert!(cache.get(NodeId(1), NodeId(5)).is_none());
        assert!(cache.get(NodeId(2), NodeId(6)).is_none());
    }

    #[test]
    fn test_lru_eviction() {
        let cache = PathCache::new(2);

        cache.insert(NodeId(1), NodeId(2), create_test_path(NodeId(1), NodeId(2)));
        cache.insert(NodeId(3), NodeId(4), create_test_path(NodeId(3), NodeId(4)));
        cache.insert(NodeId(5), NodeId(6), create_test_path(NodeId(5), NodeId(6)));

        // First entry should be evicted
        assert!(cache.get(NodeId(1), NodeId(2)).is_none());
        // Last two should still be there
        assert!(cache.get(NodeId(3), NodeId(4)).is_some());
        assert!(cache.get(NodeId(5), NodeId(6)).is_some());
    }

    #[test]
    fn test_stats() {
        let cache = PathCache::new(100);
        cache.insert(NodeId(1), NodeId(2), create_test_path(NodeId(1), NodeId(2)));

        cache.get(NodeId(1), NodeId(2)); // hit
        cache.get(NodeId(1), NodeId(2)); // hit
        cache.get(NodeId(3), NodeId(4)); // miss

        let stats = cache.stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!((stats.hit_rate - 0.666).abs() < 0.01);
    }
}
