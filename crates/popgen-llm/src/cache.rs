//! Response caching for LLM decisions

use lru::LruCache;
use parking_lot::Mutex;
use popgen_runtime::integration::Decision;
use sha2::{Digest, Sha256};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// Cached decision entry
struct CachedDecision {
    /// The cached decision
    decision: Decision,
    /// When the entry was created
    created_at: Instant,
}

/// LRU cache for LLM decisions
pub struct DecisionCache {
    /// The cache itself
    cache: Mutex<LruCache<String, CachedDecision>>,
    /// Time-to-live for entries
    ttl: Duration,
    /// Hit counter
    hits: std::sync::atomic::AtomicU64,
    /// Miss counter
    misses: std::sync::atomic::AtomicU64,
}

impl DecisionCache {
    /// Create a new cache
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        let cap = NonZeroUsize::new(capacity).unwrap_or(NonZeroUsize::new(1000).unwrap());
        Self {
            cache: Mutex::new(LruCache::new(cap)),
            ttl,
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Generate a cache key from request components
    pub fn make_key(
        system_prompt: &str,
        situation: &str,
        needs: &str,
        emotions: &str,
        actions: &[String],
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(system_prompt.as_bytes());
        hasher.update(b"|");
        hasher.update(situation.as_bytes());
        hasher.update(b"|");
        hasher.update(needs.as_bytes());
        hasher.update(b"|");
        hasher.update(emotions.as_bytes());
        hasher.update(b"|");
        for action in actions {
            hasher.update(action.as_bytes());
            hasher.update(b",");
        }
        hex::encode(hasher.finalize())
    }

    /// Try to get a cached decision
    pub fn get(&self, key: &str) -> Option<Decision> {
        let mut cache = self.cache.lock();

        if let Some(entry) = cache.get(key) {
            // Check if entry is still valid
            if entry.created_at.elapsed() < self.ttl {
                self.hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(entry.decision.clone());
            }
            // Entry expired, remove it
            cache.pop(key);
        }

        self.misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        None
    }

    /// Store a decision in the cache
    pub fn put(&self, key: String, decision: Decision) {
        let mut cache = self.cache.lock();
        cache.put(
            key,
            CachedDecision {
                decision,
                created_at: Instant::now(),
            },
        );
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

    /// Get hit rate
    pub fn hit_rate(&self) -> f64 {
        let hits = self.hits.load(std::sync::atomic::Ordering::Relaxed);
        let misses = self.misses.load(std::sync::atomic::Ordering::Relaxed);
        let total = hits + misses;
        if total > 0 {
            hits as f64 / total as f64
        } else {
            0.0
        }
    }

    /// Clear the cache
    pub fn clear(&self) {
        self.cache.lock().clear();
    }
}

impl Default for DecisionCache {
    fn default() -> Self {
        Self::new(10000, Duration::from_secs(3600))
    }
}

/// Cache statistics
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Current entries
    pub size: usize,
    /// Maximum capacity
    pub capacity: usize,
    /// Total hits
    pub hits: u64,
    /// Total misses
    pub misses: u64,
    /// Hit rate (0.0-1.0)
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn test_decision() -> Decision {
        Decision {
            action: "test".to_string(),
            parameters: HashMap::new(),
            reasoning: None,
            internal_thought: None,
            dialogue: None,
            confidence: 1.0,
        }
    }

    #[test]
    fn test_cache_put_get() {
        let cache = DecisionCache::new(100, Duration::from_secs(60));
        let key = DecisionCache::make_key("sys", "sit", "needs", "emotions", &["a".to_string()]);

        cache.put(key.clone(), test_decision());

        let result = cache.get(&key);
        assert!(result.is_some());
        assert_eq!(result.unwrap().action, "test");
    }

    #[test]
    fn test_cache_miss() {
        let cache = DecisionCache::new(100, Duration::from_secs(60));
        let result = cache.get("nonexistent");
        assert!(result.is_none());
    }

    #[test]
    fn test_cache_stats() {
        let cache = DecisionCache::new(100, Duration::from_secs(60));
        let key = DecisionCache::make_key("sys", "sit", "needs", "emotions", &[]);

        cache.put(key.clone(), test_decision());

        cache.get(&key); // hit
        cache.get(&key); // hit
        cache.get("miss"); // miss

        let stats = cache.stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
    }

    #[test]
    fn test_key_generation() {
        let key1 = DecisionCache::make_key("sys", "sit", "needs", "emotions", &["a".to_string()]);
        let key2 = DecisionCache::make_key("sys", "sit", "needs", "emotions", &["a".to_string()]);
        let key3 = DecisionCache::make_key("sys", "sit", "needs", "emotions", &["b".to_string()]);

        assert_eq!(key1, key2);
        assert_ne!(key1, key3);
    }
}
