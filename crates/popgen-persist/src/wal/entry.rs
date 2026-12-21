//! WAL entry types

use popgen_core::AgentId;

/// A single entry in the write-ahead log
#[derive(Debug, Clone)]
pub enum WalEntry {
    /// Agent state update
    AgentUpdate {
        /// Tick when update occurred
        tick: u64,
        /// Agent ID
        agent_id: AgentId,
        /// Serialized state
        state: Vec<u8>,
    },
    /// Agent created
    AgentCreate {
        /// Tick when created
        tick: u64,
        /// Agent ID
        agent_id: AgentId,
        /// Serialized initial state
        state: Vec<u8>,
    },
    /// Agent deleted
    AgentDelete {
        /// Tick when deleted
        tick: u64,
        /// Agent ID
        agent_id: AgentId,
    },
    /// Event occurred
    Event {
        /// Tick when event occurred
        tick: u64,
        /// Event ID
        event_id: u64,
        /// Serialized event data
        data: Vec<u8>,
    },
    /// Checkpoint marker
    Checkpoint {
        /// Tick of checkpoint
        tick: u64,
        /// Snapshot ID reference
        snapshot_id: u64,
    },
    /// Tick boundary marker
    TickBoundary {
        /// Tick number
        tick: u64,
    },
}

impl WalEntry {
    /// Get the tick associated with this entry
    pub fn tick(&self) -> u64 {
        match self {
            WalEntry::AgentUpdate { tick, .. } => *tick,
            WalEntry::AgentCreate { tick, .. } => *tick,
            WalEntry::AgentDelete { tick, .. } => *tick,
            WalEntry::Event { tick, .. } => *tick,
            WalEntry::Checkpoint { tick, .. } => *tick,
            WalEntry::TickBoundary { tick } => *tick,
        }
    }

    /// Serialize entry to bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        match self {
            WalEntry::AgentUpdate {
                tick,
                agent_id,
                state,
            } => {
                buf.push(0u8); // type tag
                buf.extend_from_slice(&tick.to_le_bytes());
                buf.extend_from_slice(agent_id.0.as_bytes());
                buf.extend_from_slice(&(state.len() as u32).to_le_bytes());
                buf.extend_from_slice(state);
            }
            WalEntry::AgentCreate {
                tick,
                agent_id,
                state,
            } => {
                buf.push(1u8);
                buf.extend_from_slice(&tick.to_le_bytes());
                buf.extend_from_slice(agent_id.0.as_bytes());
                buf.extend_from_slice(&(state.len() as u32).to_le_bytes());
                buf.extend_from_slice(state);
            }
            WalEntry::AgentDelete { tick, agent_id } => {
                buf.push(2u8);
                buf.extend_from_slice(&tick.to_le_bytes());
                buf.extend_from_slice(agent_id.0.as_bytes());
            }
            WalEntry::Event {
                tick,
                event_id,
                data,
            } => {
                buf.push(3u8);
                buf.extend_from_slice(&tick.to_le_bytes());
                buf.extend_from_slice(&event_id.to_le_bytes());
                buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
                buf.extend_from_slice(data);
            }
            WalEntry::Checkpoint { tick, snapshot_id } => {
                buf.push(4u8);
                buf.extend_from_slice(&tick.to_le_bytes());
                buf.extend_from_slice(&snapshot_id.to_le_bytes());
            }
            WalEntry::TickBoundary { tick } => {
                buf.push(5u8);
                buf.extend_from_slice(&tick.to_le_bytes());
            }
        }

        buf
    }

    /// Deserialize entry from bytes
    pub fn from_bytes(data: &[u8]) -> Option<(Self, usize)> {
        if data.is_empty() {
            return None;
        }

        let tag = data[0];
        match tag {
            0 | 1 => {
                // AgentUpdate or AgentCreate
                if data.len() < 1 + 8 + 16 + 4 {
                    return None;
                }
                let tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                let uuid_bytes: [u8; 16] = data[9..25].try_into().ok()?;
                let agent_id = AgentId(uuid::Uuid::from_bytes(uuid_bytes));
                let state_len = u32::from_le_bytes(data[25..29].try_into().ok()?) as usize;
                if data.len() < 29 + state_len {
                    return None;
                }
                let state = data[29..29 + state_len].to_vec();
                let entry = if tag == 0 {
                    WalEntry::AgentUpdate {
                        tick,
                        agent_id,
                        state,
                    }
                } else {
                    WalEntry::AgentCreate {
                        tick,
                        agent_id,
                        state,
                    }
                };
                Some((entry, 29 + state_len))
            }
            2 => {
                // AgentDelete
                if data.len() < 1 + 8 + 16 {
                    return None;
                }
                let tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                let uuid_bytes: [u8; 16] = data[9..25].try_into().ok()?;
                let agent_id = AgentId(uuid::Uuid::from_bytes(uuid_bytes));
                Some((WalEntry::AgentDelete { tick, agent_id }, 25))
            }
            3 => {
                // Event
                if data.len() < 1 + 8 + 8 + 4 {
                    return None;
                }
                let tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                let event_id = u64::from_le_bytes(data[9..17].try_into().ok()?);
                let data_len = u32::from_le_bytes(data[17..21].try_into().ok()?) as usize;
                if data.len() < 21 + data_len {
                    return None;
                }
                let event_data = data[21..21 + data_len].to_vec();
                Some((
                    WalEntry::Event {
                        tick,
                        event_id,
                        data: event_data,
                    },
                    21 + data_len,
                ))
            }
            4 => {
                // Checkpoint
                if data.len() < 1 + 8 + 8 {
                    return None;
                }
                let tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                let snapshot_id = u64::from_le_bytes(data[9..17].try_into().ok()?);
                Some((WalEntry::Checkpoint { tick, snapshot_id }, 17))
            }
            5 => {
                // TickBoundary
                if data.len() < 1 + 8 {
                    return None;
                }
                let tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                Some((WalEntry::TickBoundary { tick }, 9))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip() {
        let agent_id = AgentId::new();

        let entry = WalEntry::AgentUpdate {
            tick: 42,
            agent_id,
            state: vec![1, 2, 3, 4],
        };

        let bytes = entry.to_bytes();
        let (decoded, len) = WalEntry::from_bytes(&bytes).unwrap();

        assert_eq!(len, bytes.len());
        assert_eq!(decoded.tick(), 42);
    }
}
