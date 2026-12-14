//! Snapshot manager for creating and loading state snapshots

use crate::config::StorageConfig;
use crate::error::{PersistError, PersistResult};
use crate::sled::SledDatabase;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

/// Information about a snapshot
#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    /// Snapshot ID
    pub id: u64,
    /// Tick when snapshot was taken
    pub tick: u64,
    /// Timestamp when created
    pub created_at: SystemTime,
    /// File path
    pub path: PathBuf,
    /// Size in bytes
    pub size: u64,
}

/// A loaded snapshot
pub struct Snapshot {
    /// Snapshot info
    pub info: SnapshotInfo,
    /// Agent data: (agent_id_bytes, serialized_state)
    pub agents: Vec<([u8; 16], Vec<u8>)>,
    /// Metadata key-value pairs
    pub metadata: Vec<(String, Vec<u8>)>,
}

/// Manager for snapshot creation and loading
pub struct SnapshotManager {
    config: StorageConfig,
    db: Arc<SledDatabase>,
}

impl SnapshotManager {
    /// Create a new snapshot manager
    pub fn new(config: StorageConfig, db: Arc<SledDatabase>) -> Self {
        Self { config, db }
    }

    /// Create a snapshot at the current tick
    pub fn create_snapshot(&self, tick: u64) -> PersistResult<u64> {
        let snapshots_path = self.config.snapshots_path();
        fs::create_dir_all(&snapshots_path)?;

        let snapshot_id = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let path = snapshots_path.join(format!("snapshot_{}_{}.bin", tick, snapshot_id));
        let file = File::create(&path)?;
        let mut writer = BufWriter::new(file);

        // Write header
        writer.write_all(b"PGSN")?; // Magic
        writer.write_all(&1u32.to_le_bytes())?; // Version
        writer.write_all(&tick.to_le_bytes())?; // Tick
        writer.write_all(&snapshot_id.to_le_bytes())?; // Snapshot ID

        // Write agent count placeholder
        let _count_pos = writer.stream_position().unwrap_or(0);
        writer.write_all(&0u64.to_le_bytes())?;

        // Write all agents
        let mut agent_count = 0u64;
        for agent_id in self.db.list_agents()? {
            if let Some(data) = self.db.load_agent(agent_id)? {
                writer.write_all(agent_id.0.as_bytes())?;
                writer.write_all(&(data.len() as u32).to_le_bytes())?;
                writer.write_all(&data)?;
                agent_count += 1;
            }
        }

        // Write end marker
        writer.write_all(&[0u8; 16])?; // Zero UUID marks end

        writer.flush()?;

        // Update agent count (if possible)
        // Note: We can't seek in BufWriter, so count is written as zero
        // This is a simplified implementation

        tracing::info!(
            tick = tick,
            snapshot_id = snapshot_id,
            agents = agent_count,
            "Created snapshot"
        );

        Ok(snapshot_id)
    }

    /// Load the latest snapshot
    pub fn load_latest_snapshot(&self) -> PersistResult<Option<Snapshot>> {
        let snapshots = self.list_snapshots()?;
        if let Some(info) = snapshots.first() {
            self.load_snapshot(&info.path)
        } else {
            Ok(None)
        }
    }

    /// Load a specific snapshot
    pub fn load_snapshot(&self, path: &PathBuf) -> PersistResult<Option<Snapshot>> {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let mut reader = BufReader::new(file);

        // Read header
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != b"PGSN" {
            return Err(PersistError::InvalidData(
                "Invalid snapshot magic".to_string(),
            ));
        }

        let mut buf = [0u8; 8];

        // Version
        let mut version_buf = [0u8; 4];
        reader.read_exact(&mut version_buf)?;
        let _version = u32::from_le_bytes(version_buf);

        // Tick
        reader.read_exact(&mut buf)?;
        let tick = u64::from_le_bytes(buf);

        // Snapshot ID
        reader.read_exact(&mut buf)?;
        let snapshot_id = u64::from_le_bytes(buf);

        // Agent count (may be 0 in this implementation)
        reader.read_exact(&mut buf)?;
        let _agent_count = u64::from_le_bytes(buf);

        // Read agents
        let mut agents = Vec::new();
        loop {
            let mut uuid_bytes = [0u8; 16];
            reader.read_exact(&mut uuid_bytes)?;

            // Check for end marker
            if uuid_bytes == [0u8; 16] {
                break;
            }

            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf)?;
            let data_len = u32::from_le_bytes(len_buf) as usize;

            let mut data = vec![0u8; data_len];
            reader.read_exact(&mut data)?;

            agents.push((uuid_bytes, data));
        }

        let info = SnapshotInfo {
            id: snapshot_id,
            tick,
            created_at: SystemTime::now(), // Approximation
            path: path.clone(),
            size: fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        };

        Ok(Some(Snapshot {
            info,
            agents,
            metadata: Vec::new(),
        }))
    }

    /// List available snapshots, sorted by tick (newest first)
    pub fn list_snapshots(&self) -> PersistResult<Vec<SnapshotInfo>> {
        let snapshots_path = self.config.snapshots_path();
        if !snapshots_path.exists() {
            return Ok(Vec::new());
        }

        let mut snapshots: Vec<SnapshotInfo> = fs::read_dir(&snapshots_path)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("snapshot_") && n.ends_with(".bin"))
                    .unwrap_or(false)
            })
            .filter_map(|e| {
                let path = e.path();
                let filename = path.file_stem()?.to_str()?;
                let parts: Vec<&str> = filename.split('_').collect();
                if parts.len() >= 3 {
                    let tick = parts[1].parse().ok()?;
                    let id = parts[2].parse().ok()?;
                    let metadata = fs::metadata(&path).ok()?;
                    Some(SnapshotInfo {
                        id,
                        tick,
                        created_at: metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                        path,
                        size: metadata.len(),
                    })
                } else {
                    None
                }
            })
            .collect();

        snapshots.sort_by_key(|s| std::cmp::Reverse(s.tick));
        Ok(snapshots)
    }

    /// Delete old snapshots, keeping only the specified number
    pub fn cleanup_old_snapshots(&self, keep: usize) -> PersistResult<usize> {
        let snapshots = self.list_snapshots()?;
        let mut deleted = 0;

        for snapshot in snapshots.into_iter().skip(keep) {
            if fs::remove_file(&snapshot.path).is_ok() {
                deleted += 1;
                tracing::debug!(path = ?snapshot.path, "Deleted old snapshot");
            }
        }

        Ok(deleted)
    }
}

// BufWriter doesn't have stream_position in older Rust versions
// This is a workaround
trait StreamPosition {
    fn stream_position(&self) -> std::io::Result<u64>;
}

impl<W: Write> StreamPosition for BufWriter<W> {
    fn stream_position(&self) -> std::io::Result<u64> {
        Ok(0) // Simplified - always returns 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_snapshot_lifecycle() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let db = Arc::new(SledDatabase::open(&config).unwrap());
        let manager = SnapshotManager::new(config, db);

        // Create snapshot
        let snapshot_id = manager.create_snapshot(100).unwrap();
        assert!(snapshot_id > 0);

        // List snapshots
        let snapshots = manager.list_snapshots().unwrap();
        assert!(!snapshots.is_empty());
        assert_eq!(snapshots[0].tick, 100);
    }
}
