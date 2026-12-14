//! Write-ahead log implementation

use crate::config::StorageConfig;
use crate::error::PersistResult;
use crate::wal::entry::WalEntry;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;

/// Write-ahead log for crash recovery
pub struct WriteAheadLog {
    config: StorageConfig,
    current_segment: Mutex<WalSegment>,
    segment_counter: Mutex<u64>,
}

struct WalSegment {
    file: BufWriter<File>,
    path: PathBuf,
    size: usize,
}

impl WriteAheadLog {
    /// Open or create a new WAL
    pub fn open(config: StorageConfig) -> PersistResult<Self> {
        let wal_path = config.wal_path();
        fs::create_dir_all(&wal_path)?;

        // Find the latest segment
        let (segment_counter, segment) = Self::open_or_create_segment(&config, 0)?;

        Ok(Self {
            config,
            current_segment: Mutex::new(segment),
            segment_counter: Mutex::new(segment_counter),
        })
    }

    fn open_or_create_segment(
        config: &StorageConfig,
        counter: u64,
    ) -> PersistResult<(u64, WalSegment)> {
        let path = config.wal_path().join(format!("wal_{:08}.log", counter));
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let size = file.metadata()?.len() as usize;

        Ok((
            counter,
            WalSegment {
                file: BufWriter::new(file),
                path,
                size,
            },
        ))
    }

    /// Append an entry to the WAL
    pub fn append(&self, entry: WalEntry) -> PersistResult<()> {
        let bytes = entry.to_bytes();
        let entry_size = bytes.len();

        let mut segment = self.current_segment.lock().unwrap();

        // Check if we need to rotate
        if segment.size + entry_size + 4 > self.config.wal_segment_size {
            // Flush current segment
            segment.file.flush()?;
            if self.config.fsync {
                segment.file.get_ref().sync_all()?;
            }

            // Create new segment
            let mut counter = self.segment_counter.lock().unwrap();
            *counter += 1;
            let (_, new_segment) = Self::open_or_create_segment(&self.config, *counter)?;
            *segment = new_segment;
        }

        // Write length prefix + data
        segment.file.write_all(&(entry_size as u32).to_le_bytes())?;
        segment.file.write_all(&bytes)?;
        segment.size += 4 + entry_size;

        Ok(())
    }

    /// Sync WAL to disk
    pub fn sync(&self) -> PersistResult<()> {
        let mut segment = self.current_segment.lock().unwrap();
        segment.file.flush()?;
        if self.config.fsync {
            segment.file.get_ref().sync_all()?;
        }
        Ok(())
    }

    /// Read all entries since a given tick
    pub fn entries_since(&self, since_tick: u64) -> PersistResult<Vec<WalEntry>> {
        let mut entries = Vec::new();
        let wal_path = self.config.wal_path();

        // Read all segment files
        let mut segments: Vec<_> = fs::read_dir(&wal_path)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().map(|s| s == "log").unwrap_or(false))
            .map(|e| e.path())
            .collect();
        segments.sort();

        for segment_path in segments {
            let file = File::open(&segment_path)?;
            let mut reader = BufReader::new(file);

            loop {
                // Read length prefix
                let mut len_buf = [0u8; 4];
                match reader.read_exact(&mut len_buf) {
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(e.into()),
                }

                let entry_len = u32::from_le_bytes(len_buf) as usize;
                let mut entry_buf = vec![0u8; entry_len];
                reader.read_exact(&mut entry_buf)?;

                if let Some((entry, _)) = WalEntry::from_bytes(&entry_buf) {
                    if entry.tick() >= since_tick {
                        entries.push(entry);
                    }
                }
            }
        }

        Ok(entries)
    }

    /// Truncate WAL before a given tick (after snapshot)
    pub fn truncate_before(&self, tick: u64) -> PersistResult<()> {
        let wal_path = self.config.wal_path();

        // Find segments that can be deleted
        let segments: Vec<_> = fs::read_dir(&wal_path)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().map(|s| s == "log").unwrap_or(false))
            .map(|e| e.path())
            .collect();

        // Keep track of current segment
        let current_path = {
            let segment = self.current_segment.lock().unwrap();
            segment.path.clone()
        };

        for segment_path in segments {
            // Don't delete current segment
            if segment_path == current_path {
                continue;
            }

            // Check if all entries in segment are before tick
            let can_delete = Self::segment_max_tick(&segment_path)
                .map(|max| max < tick)
                .unwrap_or(false);

            if can_delete {
                fs::remove_file(segment_path)?;
            }
        }

        Ok(())
    }

    fn segment_max_tick(path: &PathBuf) -> Option<u64> {
        let file = File::open(path).ok()?;
        let mut reader = BufReader::new(file);
        let mut max_tick = 0u64;

        loop {
            let mut len_buf = [0u8; 4];
            if reader.read_exact(&mut len_buf).is_err() {
                break;
            }

            let entry_len = u32::from_le_bytes(len_buf) as usize;
            let mut entry_buf = vec![0u8; entry_len];
            if reader.read_exact(&mut entry_buf).is_err() {
                break;
            }

            if let Some((entry, _)) = WalEntry::from_bytes(&entry_buf) {
                max_tick = max_tick.max(entry.tick());
            }
        }

        Some(max_tick)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;
    use tempfile::tempdir;

    #[test]
    fn test_wal_append_and_read() {
        let dir = tempdir().unwrap();
        let config = StorageConfig::with_path(dir.path());
        let wal = WriteAheadLog::open(config).unwrap();

        let agent_id = AgentId::new();

        // Append entries
        wal.append(WalEntry::AgentCreate {
            tick: 1,
            agent_id,
            state: vec![1, 2, 3],
        })
        .unwrap();

        wal.append(WalEntry::AgentUpdate {
            tick: 2,
            agent_id,
            state: vec![4, 5, 6],
        })
        .unwrap();

        wal.sync().unwrap();

        // Read back
        let entries = wal.entries_since(0).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].tick(), 1);
        assert_eq!(entries[1].tick(), 2);
    }
}
