//! Configuration for storage and persistence

use std::path::PathBuf;

/// Storage configuration
#[derive(Debug, Clone)]
pub struct StorageConfig {
    /// Path to storage directory
    pub path: PathBuf,
    /// WAL segment size in bytes
    pub wal_segment_size: usize,
    /// Snapshot interval in ticks
    pub snapshot_interval: u64,
    /// Maximum WAL segments to keep
    pub max_wal_segments: usize,
    /// Enable fsync for durability
    pub fsync: bool,
    /// Database page-cache size in bytes
    pub cache_capacity: u64,
    /// Interval in milliseconds at which database writes are made durable
    /// in the background (0 = make every write durable before it returns)
    pub flush_interval_ms: u64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            path: PathBuf::from("./data"),
            wal_segment_size: 64 * 1024 * 1024, // 64MB
            snapshot_interval: 10000,           // Every 10K ticks
            max_wal_segments: 10,
            fsync: true,
            cache_capacity: 256 * 1024 * 1024, // 256MB cache
            flush_interval_ms: 1000,           // 1 second
        }
    }
}

impl StorageConfig {
    /// Create config with specified path
    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            ..Default::default()
        }
    }

    /// Get the database directory (the database file is
    /// [`crate::db::DB_FILE_NAME`] inside it)
    pub fn db_path(&self) -> PathBuf {
        self.path.join("db")
    }

    /// Get the WAL directory path
    pub fn wal_path(&self) -> PathBuf {
        self.path.join("wal")
    }

    /// Get the snapshots directory path
    pub fn snapshots_path(&self) -> PathBuf {
        self.path.join("snapshots")
    }
}
