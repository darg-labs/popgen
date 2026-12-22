//! Embedded key-value database (redb) with typed tables
//!
//! Three tables hold the durable state: `agents` (agent ID bytes → state),
//! `metadata` (UTF-8 key → value) and `events` (tick and event ID, both
//! big-endian → payload). Keys sort as raw bytes, so events come back in
//! (tick, event ID) order.
//!
//! Writes are committed one transaction per call. Like the earlier sled
//! store, a write is visible to readers at once but reaches the disk lazily:
//! a background thread makes everything written so far durable every
//! [`StorageConfig::flush_interval_ms`] milliseconds, [`Database::flush`]
//! does so on demand and dropping the database does so on close. Crash
//! recovery of the most recent writes is the write-ahead log's job. With
//! `flush_interval_ms = 0` every write is durable before it returns.

use crate::config::StorageConfig;
use crate::error::{PersistError, PersistResult};
use popgen_core::AgentId;
use redb::{
    Durability, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
    WriteTransaction,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

const AGENTS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("agents");
const METADATA: TableDefinition<&[u8], &[u8]> = TableDefinition::new("metadata");
const EVENTS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("events");

/// File name of the database inside [`StorageConfig::db_path`].
pub const DB_FILE_NAME: &str = "popgen.redb";

struct Inner {
    db: redb::Database,
    /// Commits made since the last durable commit.
    dirty: AtomicBool,
    /// Commit every write durably (`flush_interval_ms == 0`).
    write_through: bool,
}

impl Inner {
    /// Run `f` in one write transaction and commit it.
    fn write<T>(&self, f: impl FnOnce(&WriteTransaction) -> PersistResult<T>) -> PersistResult<T> {
        let mut txn = self.db.begin_write()?;
        if !self.write_through {
            txn.set_durability(Durability::None)?;
        }
        let out = f(&txn)?;
        txn.commit()?;
        if !self.write_through {
            self.dirty.store(true, Ordering::Release);
        }
        Ok(out)
    }

    /// Make every commit so far durable.
    fn sync(&self) -> PersistResult<()> {
        if self.dirty.swap(false, Ordering::AcqRel) {
            let result = self
                .db
                .begin_write()
                .map_err(PersistError::from)
                .and_then(|txn| txn.commit().map_err(PersistError::from));
            if result.is_err() {
                self.dirty.store(true, Ordering::Release);
            }
            result?;
        }
        Ok(())
    }
}

/// Background thread that calls [`Inner::sync`] on a fixed interval.
struct Flusher {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl Flusher {
    fn spawn(inner: Arc<Inner>, interval: Duration) -> std::io::Result<Self> {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let thread_stop = stop.clone();
        let handle = std::thread::Builder::new()
            .name("popgen-persist-flush".to_string())
            .spawn(move || {
                let (lock, cvar) = &*thread_stop;
                let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*stopped {
                    let (guard, timeout) = cvar
                        .wait_timeout(stopped, interval)
                        .unwrap_or_else(|e| e.into_inner());
                    stopped = guard;
                    if !*stopped && timeout.timed_out() {
                        if let Err(e) = inner.sync() {
                            tracing::warn!(error = %e, "Periodic database flush failed");
                        }
                    }
                }
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    fn shutdown(&mut self) {
        let (lock, cvar) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Embedded database with typed tables for agents, metadata and events.
///
/// Backed by [redb](https://crates.io/crates/redb), a single file at
/// `<path>/db/popgen.redb`. Databases written by the sled-based store of
/// earlier PopGen versions (`<path>/db/conf`, `<path>/db/db`, ...) are not
/// readable by this backend; [`Database::open`] refuses such a directory
/// instead of silently starting empty.
pub struct Database {
    inner: Arc<Inner>,
    flusher: Option<Flusher>,
    file: PathBuf,
}

impl Database {
    /// Open (or create) the database at [`StorageConfig::db_path`].
    pub fn open(config: &StorageConfig) -> PersistResult<Self> {
        let db_path = config.db_path();
        std::fs::create_dir_all(&db_path)?;
        let file = db_path.join(DB_FILE_NAME);

        if !file.exists() && is_sled_directory(&db_path) {
            return Err(PersistError::InvalidData(format!(
                "{} holds a sled database from an earlier PopGen version; \
                 it cannot be read by the redb backend. Move it away or \
                 use a new storage path",
                db_path.display()
            )));
        }

        let db = redb::Database::builder()
            .set_cache_size(usize::try_from(config.cache_capacity).unwrap_or(usize::MAX))
            .create(&file)?;

        // Create the tables up front so read transactions always find them.
        let txn = db.begin_write()?;
        txn.open_table(AGENTS)?;
        txn.open_table(METADATA)?;
        txn.open_table(EVENTS)?;
        txn.commit()?;

        let write_through = config.flush_interval_ms == 0;
        let inner = Arc::new(Inner {
            db,
            dirty: AtomicBool::new(false),
            write_through,
        });
        let flusher = if write_through {
            None
        } else {
            Some(Flusher::spawn(
                inner.clone(),
                Duration::from_millis(config.flush_interval_ms),
            )?)
        };

        Ok(Self {
            inner,
            flusher,
            file,
        })
    }

    /// Path of the database file.
    pub fn path(&self) -> &Path {
        &self.file
    }

    fn get(
        &self,
        table: TableDefinition<&[u8], &[u8]>,
        key: &[u8],
    ) -> PersistResult<Option<Vec<u8>>> {
        let txn = self.inner.db.begin_read()?;
        let table = txn.open_table(table)?;
        let value = table.get(key)?.map(|v| v.value().to_vec());
        Ok(value)
    }

    fn put(
        &self,
        table: TableDefinition<&[u8], &[u8]>,
        key: &[u8],
        value: &[u8],
    ) -> PersistResult<()> {
        self.inner.write(|txn| {
            txn.open_table(table)?.insert(key, value)?;
            Ok(())
        })
    }

    /// Save agent state
    pub fn save_agent(&self, id: AgentId, data: &[u8]) -> PersistResult<()> {
        self.put(AGENTS, id.0.as_bytes(), data)
    }

    /// Load agent state
    pub fn load_agent(&self, id: AgentId) -> PersistResult<Option<Vec<u8>>> {
        self.get(AGENTS, id.0.as_bytes())
    }

    /// Delete agent
    pub fn delete_agent(&self, id: AgentId) -> PersistResult<()> {
        self.inner.write(|txn| {
            txn.open_table(AGENTS)?.remove(id.0.as_bytes().as_slice())?;
            Ok(())
        })
    }

    /// List all agent IDs
    pub fn list_agents(&self) -> PersistResult<Vec<AgentId>> {
        let txn = self.inner.db.begin_read()?;
        let table = txn.open_table(AGENTS)?;
        let mut agents = Vec::new();
        for entry in table.iter()? {
            let (key, _) = entry?;
            let key = key.value();
            if key.len() == 16 {
                let bytes: [u8; 16] = key.try_into().map_err(|_| {
                    PersistError::InvalidData("Invalid agent ID length".to_string())
                })?;
                agents.push(AgentId(uuid::Uuid::from_bytes(bytes)));
            }
        }
        Ok(agents)
    }

    /// Get agent count
    pub fn agent_count(&self) -> usize {
        let count = || -> PersistResult<u64> {
            let txn = self.inner.db.begin_read()?;
            Ok(txn.open_table(AGENTS)?.len()?)
        };
        count().map(|n| n as usize).unwrap_or(0)
    }

    /// Save metadata value
    pub fn save_metadata(&self, key: &str, value: &[u8]) -> PersistResult<()> {
        self.put(METADATA, key.as_bytes(), value)
    }

    /// Load metadata value
    pub fn load_metadata(&self, key: &str) -> PersistResult<Option<Vec<u8>>> {
        self.get(METADATA, key.as_bytes())
    }

    /// Save event
    pub fn save_event(&self, tick: u64, event_id: u64, data: &[u8]) -> PersistResult<()> {
        self.put(EVENTS, &event_key(tick, event_id), data)
    }

    /// Load events in tick range
    pub fn load_events(
        &self,
        start_tick: u64,
        end_tick: u64,
    ) -> PersistResult<Vec<(u64, Vec<u8>)>> {
        let start_key = event_key(start_tick, 0);
        let end_key = event_key(end_tick + 1, 0);

        let txn = self.inner.db.begin_read()?;
        let table = txn.open_table(EVENTS)?;
        let mut events = Vec::new();
        for entry in table.range(start_key.as_slice()..end_key.as_slice())? {
            let (key, value) = entry?;
            let key = key.value();
            if key.len() >= 8 {
                let tick = u64::from_be_bytes(key[..8].try_into().unwrap());
                events.push((tick, value.value().to_vec()));
            }
        }
        Ok(events)
    }

    /// Flush all pending writes to disk
    pub fn flush(&self) -> PersistResult<()> {
        self.inner.sync()
    }

    /// Get database size estimate (size of the database file in bytes)
    pub fn size_on_disk(&self) -> u64 {
        std::fs::metadata(&self.file).map(|m| m.len()).unwrap_or(0)
    }

    /// Clear all data
    pub fn clear(&self) -> PersistResult<()> {
        self.inner.write(|txn| {
            for table in [AGENTS, METADATA, EVENTS] {
                txn.open_table(table)?.retain(|_, _| false)?;
            }
            Ok(())
        })
    }
}

impl Drop for Database {
    fn drop(&mut self) {
        if let Some(mut flusher) = self.flusher.take() {
            flusher.shutdown();
        }
        if let Err(e) = self.inner.sync() {
            tracing::warn!(error = %e, "Final database flush failed");
        }
    }
}

/// A directory written by sled 0.34 contains a `conf` file and a `db` file.
fn is_sled_directory(dir: &Path) -> bool {
    dir.join("conf").is_file() && dir.join("db").is_file()
}

/// Create event key from tick and event ID
fn event_key(tick: u64, event_id: u64) -> [u8; 16] {
    let mut key = [0u8; 16];
    key[..8].copy_from_slice(&tick.to_be_bytes());
    key[8..].copy_from_slice(&event_id.to_be_bytes());
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_agent_storage() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = Database::open(&config).unwrap();

        let agent_id = AgentId::new();
        let data = b"test data".to_vec();

        // Save
        db.save_agent(agent_id, &data).unwrap();

        // Load
        let loaded = db.load_agent(agent_id).unwrap();
        assert_eq!(loaded, Some(data));
        assert_eq!(db.list_agents().unwrap(), vec![agent_id]);
        assert_eq!(db.agent_count(), 1);

        // Delete
        db.delete_agent(agent_id).unwrap();
        let loaded = db.load_agent(agent_id).unwrap();
        assert!(loaded.is_none());
        assert_eq!(db.agent_count(), 0);
    }

    #[test]
    fn test_metadata() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = Database::open(&config).unwrap();

        db.save_metadata("tick", &1000u64.to_le_bytes()).unwrap();
        let loaded = db.load_metadata("tick").unwrap();
        assert_eq!(loaded, Some(1000u64.to_le_bytes().to_vec()));
        assert!(db.load_metadata("missing").unwrap().is_none());
    }

    #[test]
    fn test_events_range_is_ordered_and_inclusive() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = Database::open(&config).unwrap();

        for (tick, id) in [(5u64, 1u64), (3, 2), (3, 1), (4, 0), (256, 0), (7, 0)] {
            db.save_event(tick, id, format!("{tick}/{id}").as_bytes())
                .unwrap();
        }
        let events = db.load_events(3, 5).unwrap();
        let got: Vec<(u64, String)> = events
            .into_iter()
            .map(|(t, v)| (t, String::from_utf8(v).unwrap()))
            .collect();
        assert_eq!(
            got,
            vec![
                (3, "3/1".to_string()),
                (3, "3/2".to_string()),
                (4, "4/0".to_string()),
                (5, "5/1".to_string()),
            ]
        );
        assert_eq!(db.load_events(256, 256).unwrap().len(), 1);
    }

    #[test]
    fn test_clear() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = Database::open(&config).unwrap();
        db.save_agent(AgentId::new(), b"a").unwrap();
        db.save_metadata("k", b"v").unwrap();
        db.save_event(1, 1, b"e").unwrap();
        db.clear().unwrap();
        assert_eq!(db.agent_count(), 0);
        assert!(db.load_metadata("k").unwrap().is_none());
        assert!(db.load_events(0, 10).unwrap().is_empty());
    }

    #[test]
    fn test_writes_survive_reopen() {
        let dir = tempdir().unwrap();
        let id = AgentId::new();
        for interval in [0u64, 1000] {
            let mut config = StorageConfig::with_path(dir.path().join(interval.to_string()));
            config.flush_interval_ms = interval;
            {
                let db = Database::open(&config).unwrap();
                db.save_agent(id, b"state").unwrap();
                db.save_metadata("k", b"v").unwrap();
                // No explicit flush: closing the database makes it durable.
            }
            let db = Database::open(&config).unwrap();
            assert_eq!(db.load_agent(id).unwrap(), Some(b"state".to_vec()));
            assert_eq!(db.load_metadata("k").unwrap(), Some(b"v".to_vec()));
            assert!(db.size_on_disk() > 0);
        }
    }

    #[test]
    fn test_periodic_flush() {
        let dir = tempdir().unwrap();
        let mut config = StorageConfig::with_path(dir.path());
        config.flush_interval_ms = 10;
        let db = Database::open(&config).unwrap();
        db.save_metadata("k", b"v").unwrap();
        let start = std::time::Instant::now();
        while db.inner.dirty.load(Ordering::Acquire) {
            assert!(start.elapsed() < Duration::from_secs(10), "never flushed");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn test_refuses_sled_directory() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db_path = config.db_path();
        std::fs::create_dir_all(&db_path).unwrap();
        std::fs::write(db_path.join("conf"), b"segment_size: 524288\n").unwrap();
        std::fs::write(db_path.join("db"), b"").unwrap();
        match Database::open(&config) {
            Err(PersistError::InvalidData(msg)) => assert!(msg.contains("sled")),
            Err(e) => panic!("unexpected error: {e}"),
            Ok(_) => panic!("opened a sled directory"),
        }
    }
}
