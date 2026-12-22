//! PopGen Persist - Storage and persistence
//!
//! This crate provides persistence infrastructure:
//! - Write-ahead log (WAL) for crash recovery
//! - Embedded database ([redb](https://crates.io/crates/redb)) for durable storage
//! - Snapshot and recovery for state checkpointing
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                       Storage                                   │
//! ├─────────────────────────────────────────────────────────────────┤
//! │  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐   │
//! │  │     WAL      │────▶│   Database   │────▶│  Snapshots   │   │
//! │  │  (append)    │     │  (queries)   │     │  (periodic)  │   │
//! │  └──────────────┘     └──────────────┘     └──────────────┘   │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Example
//!
//! ```ignore
//! use popgen_persist::{Storage, StorageConfig};
//!
//! let config = StorageConfig::with_path("./data");
//! let storage = Storage::open(config)?;
//!
//! // Save agent state
//! storage.save_agent(tick, agent_id, &state_bytes)?;
//!
//! // Create periodic snapshots
//! storage.maybe_snapshot(tick)?;
//! ```

#![warn(missing_docs)]

pub mod config;
pub mod db;
pub mod error;
pub mod snapshot;
pub mod wal;

pub use config::StorageConfig;
pub use db::Database;
pub use error::{PersistError, PersistResult};
#[allow(deprecated)]
pub use sled::SledDatabase;
pub use snapshot::{Snapshot, SnapshotInfo, SnapshotManager};
pub use wal::{WalEntry, WriteAheadLog};

use popgen_core::AgentId;
use std::sync::Arc;

/// Earlier name of the storage layer's database, kept so existing code
/// keeps compiling.
pub mod sled {
    /// The database type under its earlier name. The store is now backed by
    /// redb; databases written by sled are not readable by it.
    #[deprecated(note = "renamed to `popgen_persist::Database` (now backed by redb)")]
    pub type SledDatabase = crate::db::Database;
}

/// Main storage interface combining WAL, the database, and snapshots
pub struct Storage {
    config: StorageConfig,
    db: Arc<Database>,
    wal: WriteAheadLog,
    snapshots: SnapshotManager,
    last_snapshot_tick: std::sync::atomic::AtomicU64,
}

impl Storage {
    /// Open storage at the configured path
    pub fn open(config: StorageConfig) -> PersistResult<Self> {
        std::fs::create_dir_all(&config.path)?;

        let db = Arc::new(Database::open(&config)?);
        let wal = WriteAheadLog::open(config.clone())?;
        let snapshots = SnapshotManager::new(config.clone(), db.clone());

        // Get last snapshot tick for recovery tracking
        let last_snapshot_tick = snapshots
            .list_snapshots()?
            .first()
            .map(|s| s.tick)
            .unwrap_or(0);

        Ok(Self {
            config,
            db,
            wal,
            snapshots,
            last_snapshot_tick: std::sync::atomic::AtomicU64::new(last_snapshot_tick),
        })
    }

    /// Save agent state (writes to both WAL and the database)
    pub fn save_agent(&self, tick: u64, id: AgentId, state: &[u8]) -> PersistResult<()> {
        // Write to WAL first
        self.wal.append(WalEntry::AgentUpdate {
            tick,
            agent_id: id,
            state: state.to_vec(),
        })?;

        // Then to the database
        self.db.save_agent(id, state)?;
        Ok(())
    }

    /// Create a new agent
    pub fn create_agent(&self, tick: u64, id: AgentId, state: &[u8]) -> PersistResult<()> {
        // Write to WAL
        self.wal.append(WalEntry::AgentCreate {
            tick,
            agent_id: id,
            state: state.to_vec(),
        })?;

        // Then to the database
        self.db.save_agent(id, state)?;
        Ok(())
    }

    /// Delete an agent
    pub fn delete_agent(&self, tick: u64, id: AgentId) -> PersistResult<()> {
        // Write to WAL
        self.wal
            .append(WalEntry::AgentDelete { tick, agent_id: id })?;

        // Then from the database
        self.db.delete_agent(id)?;
        Ok(())
    }

    /// Load agent state
    pub fn load_agent(&self, id: AgentId) -> PersistResult<Option<Vec<u8>>> {
        self.db.load_agent(id)
    }

    /// List all agent IDs
    pub fn list_agents(&self) -> PersistResult<Vec<AgentId>> {
        self.db.list_agents()
    }

    /// Get agent count
    pub fn agent_count(&self) -> usize {
        self.db.agent_count()
    }

    /// Save metadata
    pub fn save_metadata(&self, key: &str, value: &[u8]) -> PersistResult<()> {
        self.db.save_metadata(key, value)
    }

    /// Load metadata
    pub fn load_metadata(&self, key: &str) -> PersistResult<Option<Vec<u8>>> {
        self.db.load_metadata(key)
    }

    /// Create snapshot if interval reached
    pub fn maybe_snapshot(&self, tick: u64) -> PersistResult<Option<u64>> {
        let last = self
            .last_snapshot_tick
            .load(std::sync::atomic::Ordering::Relaxed);

        if tick - last >= self.config.snapshot_interval {
            // Sync WAL first
            self.wal.sync()?;

            // Create snapshot
            let snapshot_id = self.snapshots.create_snapshot(tick)?;

            // Write checkpoint to WAL
            self.wal
                .append(WalEntry::Checkpoint { tick, snapshot_id })?;

            // Truncate old WAL entries
            self.wal.truncate_before(tick)?;

            // Cleanup old snapshots
            self.snapshots.cleanup_old_snapshots(3)?;

            // Update last snapshot tick
            self.last_snapshot_tick
                .store(tick, std::sync::atomic::Ordering::Relaxed);

            Ok(Some(snapshot_id))
        } else {
            Ok(None)
        }
    }

    /// Force create a snapshot
    pub fn create_snapshot(&self, tick: u64) -> PersistResult<u64> {
        self.wal.sync()?;
        let snapshot_id = self.snapshots.create_snapshot(tick)?;
        self.wal
            .append(WalEntry::Checkpoint { tick, snapshot_id })?;
        self.last_snapshot_tick
            .store(tick, std::sync::atomic::Ordering::Relaxed);
        Ok(snapshot_id)
    }

    /// Recover from storage (load latest snapshot + replay WAL)
    pub fn recover(&self) -> PersistResult<RecoveryState> {
        // Load latest snapshot
        let snapshot = self.snapshots.load_latest_snapshot()?;
        let start_tick = snapshot.as_ref().map(|s| s.info.tick).unwrap_or(0);

        // Apply snapshot to database if needed
        if let Some(ref snap) = snapshot {
            for (uuid_bytes, data) in &snap.agents {
                let agent_id = AgentId(uuid::Uuid::from_bytes(*uuid_bytes));
                self.db.save_agent(agent_id, data)?;
            }
        }

        // Get WAL entries since snapshot
        let wal_entries = self.wal.entries_since(start_tick)?;

        // Replay WAL entries
        for entry in &wal_entries {
            match entry {
                WalEntry::AgentCreate {
                    agent_id, state, ..
                }
                | WalEntry::AgentUpdate {
                    agent_id, state, ..
                } => {
                    self.db.save_agent(*agent_id, state)?;
                }
                WalEntry::AgentDelete { agent_id, .. } => {
                    self.db.delete_agent(*agent_id)?;
                }
                _ => {}
            }
        }

        // Find the latest tick
        let latest_tick = wal_entries
            .iter()
            .map(|e| e.tick())
            .max()
            .unwrap_or(start_tick);

        Ok(RecoveryState {
            latest_tick,
            agent_count: self.db.agent_count(),
            snapshot_tick: start_tick,
            wal_entries_replayed: wal_entries.len(),
        })
    }

    /// Flush all pending writes
    pub fn flush(&self) -> PersistResult<()> {
        self.wal.sync()?;
        self.db.flush()?;
        Ok(())
    }

    /// Get storage statistics
    pub fn stats(&self) -> StorageStats {
        StorageStats {
            agent_count: self.db.agent_count(),
            db_size: self.db.size_on_disk(),
            last_snapshot_tick: self
                .last_snapshot_tick
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// State after recovery
#[derive(Debug)]
pub struct RecoveryState {
    /// Latest tick found in storage
    pub latest_tick: u64,
    /// Number of agents recovered
    pub agent_count: usize,
    /// Tick of the snapshot used
    pub snapshot_tick: u64,
    /// Number of WAL entries replayed
    pub wal_entries_replayed: usize,
}

/// Storage statistics
#[derive(Debug)]
pub struct StorageStats {
    /// Number of agents stored
    pub agent_count: usize,
    /// Database size on disk
    pub db_size: u64,
    /// Tick of last snapshot
    pub last_snapshot_tick: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_storage_basic() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let storage = Storage::open(config).unwrap();

        let agent_id = AgentId::new();
        let state = vec![1, 2, 3, 4, 5];

        // Create agent
        storage.create_agent(1, agent_id, &state).unwrap();

        // Load agent
        let loaded = storage.load_agent(agent_id).unwrap();
        assert_eq!(loaded, Some(state.clone()));

        // Update agent
        let new_state = vec![6, 7, 8];
        storage.save_agent(2, agent_id, &new_state).unwrap();

        let loaded = storage.load_agent(agent_id).unwrap();
        assert_eq!(loaded, Some(new_state));

        // Delete agent
        storage.delete_agent(3, agent_id).unwrap();

        let loaded = storage.load_agent(agent_id).unwrap();
        assert!(loaded.is_none());
    }

    #[test]
    fn test_storage_recovery() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());

        let agent_id = AgentId::new();
        let state = vec![1, 2, 3, 4, 5];

        // Create and save
        {
            let storage = Storage::open(config.clone()).unwrap();
            storage.create_agent(1, agent_id, &state).unwrap();
            storage.flush().unwrap();
        }

        // Reopen and recover
        {
            let storage = Storage::open(config).unwrap();
            let recovery = storage.recover().unwrap();

            assert!(recovery.agent_count >= 1);

            let loaded = storage.load_agent(agent_id).unwrap();
            assert_eq!(loaded, Some(state));
        }
    }
}
