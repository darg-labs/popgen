//! Sled database wrapper

use crate::config::StorageConfig;
use crate::error::{PersistError, PersistResult};
use popgen_core::AgentId;

/// Wrapper around Sled database with typed trees
pub struct SledDatabase {
    db: sled::Db,
    agents: sled::Tree,
    metadata: sled::Tree,
    events: sled::Tree,
}

impl SledDatabase {
    /// Open database at the specified path
    pub fn open(config: &StorageConfig) -> PersistResult<Self> {
        let db_path = config.db_path();
        std::fs::create_dir_all(&db_path)?;

        let db = sled::Config::new()
            .path(&db_path)
            .cache_capacity(config.cache_capacity)
            .flush_every_ms(Some(config.flush_interval_ms))
            .open()?;

        let agents = db.open_tree("agents")?;
        let metadata = db.open_tree("metadata")?;
        let events = db.open_tree("events")?;

        Ok(Self {
            db,
            agents,
            metadata,
            events,
        })
    }

    /// Save agent state
    pub fn save_agent(&self, id: AgentId, data: &[u8]) -> PersistResult<()> {
        let key = id.0.as_bytes();
        self.agents.insert(key, data)?;
        Ok(())
    }

    /// Load agent state
    pub fn load_agent(&self, id: AgentId) -> PersistResult<Option<Vec<u8>>> {
        let key = id.0.as_bytes();
        match self.agents.get(key)? {
            Some(data) => Ok(Some(data.to_vec())),
            None => Ok(None),
        }
    }

    /// Delete agent
    pub fn delete_agent(&self, id: AgentId) -> PersistResult<()> {
        let key = id.0.as_bytes();
        self.agents.remove(key)?;
        Ok(())
    }

    /// List all agent IDs
    pub fn list_agents(&self) -> PersistResult<Vec<AgentId>> {
        let mut agents = Vec::new();
        for entry in self.agents.iter() {
            let (key, _) = entry?;
            if key.len() == 16 {
                let bytes: [u8; 16] = key.as_ref().try_into().map_err(|_| {
                    PersistError::InvalidData("Invalid agent ID length".to_string())
                })?;
                agents.push(AgentId(uuid::Uuid::from_bytes(bytes)));
            }
        }
        Ok(agents)
    }

    /// Get agent count
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    /// Save metadata value
    pub fn save_metadata(&self, key: &str, value: &[u8]) -> PersistResult<()> {
        self.metadata.insert(key.as_bytes(), value)?;
        Ok(())
    }

    /// Load metadata value
    pub fn load_metadata(&self, key: &str) -> PersistResult<Option<Vec<u8>>> {
        match self.metadata.get(key.as_bytes())? {
            Some(data) => Ok(Some(data.to_vec())),
            None => Ok(None),
        }
    }

    /// Save event
    pub fn save_event(&self, tick: u64, event_id: u64, data: &[u8]) -> PersistResult<()> {
        let key = event_key(tick, event_id);
        self.events.insert(key, data)?;
        Ok(())
    }

    /// Load events in tick range
    pub fn load_events(
        &self,
        start_tick: u64,
        end_tick: u64,
    ) -> PersistResult<Vec<(u64, Vec<u8>)>> {
        let start_key = event_key(start_tick, 0);
        let end_key = event_key(end_tick + 1, 0);

        let mut events = Vec::new();
        for entry in self.events.range(start_key..end_key) {
            let (key, value) = entry?;
            if key.len() >= 8 {
                let tick = u64::from_be_bytes(key[..8].try_into().unwrap());
                events.push((tick, value.to_vec()));
            }
        }
        Ok(events)
    }

    /// Flush all pending writes
    pub fn flush(&self) -> PersistResult<()> {
        self.db.flush()?;
        Ok(())
    }

    /// Get database size estimate
    pub fn size_on_disk(&self) -> u64 {
        self.db.size_on_disk().unwrap_or(0)
    }

    /// Clear all data
    pub fn clear(&self) -> PersistResult<()> {
        self.agents.clear()?;
        self.metadata.clear()?;
        self.events.clear()?;
        Ok(())
    }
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
        let db = SledDatabase::open(&config).unwrap();

        let agent_id = AgentId::new();
        let data = b"test data".to_vec();

        // Save
        db.save_agent(agent_id, &data).unwrap();

        // Load
        let loaded = db.load_agent(agent_id).unwrap();
        assert_eq!(loaded, Some(data));

        // Delete
        db.delete_agent(agent_id).unwrap();
        let loaded = db.load_agent(agent_id).unwrap();
        assert!(loaded.is_none());
    }

    #[test]
    fn test_metadata() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = SledDatabase::open(&config).unwrap();

        db.save_metadata("tick", &1000u64.to_le_bytes()).unwrap();
        let loaded = db.load_metadata("tick").unwrap();
        assert!(loaded.is_some());
    }
}
