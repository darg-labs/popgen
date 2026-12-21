//! Message protocol types

use popgen_core::AgentId;
use std::fmt;

/// Worker identifier
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkerId(pub u64);

impl fmt::Display for WorkerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Worker({})", self.0)
    }
}

/// Region identifier
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub u32);

impl fmt::Display for RegionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Region({})", self.0)
    }
}

/// Region assignment info
#[derive(Debug, Clone)]
pub struct RegionAssignment {
    /// Region ID
    pub region_id: RegionId,
    /// Bounding box: ((min_x, min_y), (max_x, max_y))
    pub bounds: ((f32, f32), (f32, f32)),
    /// Agent IDs currently in this region
    pub agent_ids: Vec<AgentId>,
}

/// Request from worker to coordinator
#[derive(Debug, Clone)]
pub enum Request {
    /// Register worker with coordinator
    Register {
        /// Worker ID
        worker_id: WorkerId,
        /// Maximum agent capacity
        capacity: usize,
    },
    /// Heartbeat/keepalive
    Heartbeat {
        /// Worker ID
        worker_id: WorkerId,
        /// Current simulation tick
        current_tick: u64,
        /// Number of agents managed
        agent_count: usize,
    },
    /// Request regions to manage
    RequestRegions {
        /// Worker ID
        worker_id: WorkerId,
        /// Number of regions requested
        count: usize,
    },
    /// Report agent migration needed
    MigrationRequest {
        /// Agent to migrate
        agent_id: AgentId,
        /// Source region
        from_region: RegionId,
        /// Target region
        to_region: RegionId,
    },
    /// Agent state for migration
    MigrateAgent {
        /// Agent ID
        agent_id: AgentId,
        /// Serialized agent state
        state: Vec<u8>,
        /// Target region
        target_region: RegionId,
    },
    /// Get worker for region
    GetRegionWorker {
        /// Region ID
        region_id: RegionId,
    },
    /// Unregister worker
    Unregister {
        /// Worker ID
        worker_id: WorkerId,
    },
}

/// Response from coordinator to worker
#[derive(Debug, Clone)]
pub enum Response {
    /// Registration successful
    Registered {
        /// Assigned worker ID
        worker_id: WorkerId,
    },
    /// Heartbeat acknowledged
    HeartbeatAck {
        /// Global simulation tick
        global_tick: u64,
    },
    /// Assigned regions
    RegionsAssigned {
        /// List of region assignments
        regions: Vec<RegionAssignment>,
    },
    /// Migration approved
    MigrationApproved {
        /// Agent ID
        agent_id: AgentId,
        /// Target worker
        target_worker: WorkerId,
    },
    /// Migration complete
    MigrationComplete {
        /// Agent ID
        agent_id: AgentId,
    },
    /// Region worker info
    RegionWorker {
        /// Region ID
        region_id: RegionId,
        /// Worker ID (None if unassigned)
        worker_id: Option<WorkerId>,
    },
    /// Unregistration confirmed
    Unregistered,
    /// Error response
    Error {
        /// Error message
        message: String,
    },
}

impl Request {
    /// Serialize request to bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        match self {
            Request::Register {
                worker_id,
                capacity,
            } => {
                buf.push(0u8);
                buf.extend_from_slice(&worker_id.0.to_le_bytes());
                buf.extend_from_slice(&(*capacity as u64).to_le_bytes());
            }
            Request::Heartbeat {
                worker_id,
                current_tick,
                agent_count,
            } => {
                buf.push(1u8);
                buf.extend_from_slice(&worker_id.0.to_le_bytes());
                buf.extend_from_slice(&current_tick.to_le_bytes());
                buf.extend_from_slice(&(*agent_count as u64).to_le_bytes());
            }
            Request::RequestRegions { worker_id, count } => {
                buf.push(2u8);
                buf.extend_from_slice(&worker_id.0.to_le_bytes());
                buf.extend_from_slice(&(*count as u32).to_le_bytes());
            }
            Request::MigrationRequest {
                agent_id,
                from_region,
                to_region,
            } => {
                buf.push(3u8);
                buf.extend_from_slice(agent_id.0.as_bytes());
                buf.extend_from_slice(&from_region.0.to_le_bytes());
                buf.extend_from_slice(&to_region.0.to_le_bytes());
            }
            Request::MigrateAgent {
                agent_id,
                state,
                target_region,
            } => {
                buf.push(4u8);
                buf.extend_from_slice(agent_id.0.as_bytes());
                buf.extend_from_slice(&target_region.0.to_le_bytes());
                buf.extend_from_slice(&(state.len() as u32).to_le_bytes());
                buf.extend_from_slice(state);
            }
            Request::GetRegionWorker { region_id } => {
                buf.push(5u8);
                buf.extend_from_slice(&region_id.0.to_le_bytes());
            }
            Request::Unregister { worker_id } => {
                buf.push(6u8);
                buf.extend_from_slice(&worker_id.0.to_le_bytes());
            }
        }

        buf
    }

    /// Deserialize request from bytes
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.is_empty() {
            return None;
        }

        let tag = data[0];
        match tag {
            0 => {
                if data.len() < 17 {
                    return None;
                }
                let worker_id = WorkerId(u64::from_le_bytes(data[1..9].try_into().ok()?));
                let capacity = u64::from_le_bytes(data[9..17].try_into().ok()?) as usize;
                Some(Request::Register {
                    worker_id,
                    capacity,
                })
            }
            1 => {
                if data.len() < 25 {
                    return None;
                }
                let worker_id = WorkerId(u64::from_le_bytes(data[1..9].try_into().ok()?));
                let current_tick = u64::from_le_bytes(data[9..17].try_into().ok()?);
                let agent_count = u64::from_le_bytes(data[17..25].try_into().ok()?) as usize;
                Some(Request::Heartbeat {
                    worker_id,
                    current_tick,
                    agent_count,
                })
            }
            2 => {
                if data.len() < 13 {
                    return None;
                }
                let worker_id = WorkerId(u64::from_le_bytes(data[1..9].try_into().ok()?));
                let count = u32::from_le_bytes(data[9..13].try_into().ok()?) as usize;
                Some(Request::RequestRegions { worker_id, count })
            }
            5 => {
                if data.len() < 5 {
                    return None;
                }
                let region_id = RegionId(u32::from_le_bytes(data[1..5].try_into().ok()?));
                Some(Request::GetRegionWorker { region_id })
            }
            6 => {
                if data.len() < 9 {
                    return None;
                }
                let worker_id = WorkerId(u64::from_le_bytes(data[1..9].try_into().ok()?));
                Some(Request::Unregister { worker_id })
            }
            _ => None,
        }
    }
}

impl Response {
    /// Serialize response to bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        match self {
            Response::Registered { worker_id } => {
                buf.push(0u8);
                buf.extend_from_slice(&worker_id.0.to_le_bytes());
            }
            Response::HeartbeatAck { global_tick } => {
                buf.push(1u8);
                buf.extend_from_slice(&global_tick.to_le_bytes());
            }
            Response::RegionsAssigned { regions } => {
                buf.push(2u8);
                buf.extend_from_slice(&(regions.len() as u32).to_le_bytes());
                for region in regions {
                    buf.extend_from_slice(&region.region_id.0.to_le_bytes());
                    buf.extend_from_slice(&region.bounds.0 .0.to_le_bytes());
                    buf.extend_from_slice(&region.bounds.0 .1.to_le_bytes());
                    buf.extend_from_slice(&region.bounds.1 .0.to_le_bytes());
                    buf.extend_from_slice(&region.bounds.1 .1.to_le_bytes());
                    buf.extend_from_slice(&(region.agent_ids.len() as u32).to_le_bytes());
                    for id in &region.agent_ids {
                        buf.extend_from_slice(id.0.as_bytes());
                    }
                }
            }
            Response::MigrationApproved {
                agent_id,
                target_worker,
            } => {
                buf.push(3u8);
                buf.extend_from_slice(agent_id.0.as_bytes());
                buf.extend_from_slice(&target_worker.0.to_le_bytes());
            }
            Response::MigrationComplete { agent_id } => {
                buf.push(4u8);
                buf.extend_from_slice(agent_id.0.as_bytes());
            }
            Response::RegionWorker {
                region_id,
                worker_id,
            } => {
                buf.push(5u8);
                buf.extend_from_slice(&region_id.0.to_le_bytes());
                buf.push(if worker_id.is_some() { 1 } else { 0 });
                if let Some(wid) = worker_id {
                    buf.extend_from_slice(&wid.0.to_le_bytes());
                }
            }
            Response::Unregistered => {
                buf.push(6u8);
            }
            Response::Error { message } => {
                buf.push(255u8);
                let bytes = message.as_bytes();
                buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                buf.extend_from_slice(bytes);
            }
        }

        buf
    }

    /// Deserialize response from bytes
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.is_empty() {
            return None;
        }

        let tag = data[0];
        match tag {
            0 => {
                if data.len() < 9 {
                    return None;
                }
                let worker_id = WorkerId(u64::from_le_bytes(data[1..9].try_into().ok()?));
                Some(Response::Registered { worker_id })
            }
            1 => {
                if data.len() < 9 {
                    return None;
                }
                let global_tick = u64::from_le_bytes(data[1..9].try_into().ok()?);
                Some(Response::HeartbeatAck { global_tick })
            }
            6 => Some(Response::Unregistered),
            255 => {
                if data.len() < 5 {
                    return None;
                }
                let len = u32::from_le_bytes(data[1..5].try_into().ok()?) as usize;
                if data.len() < 5 + len {
                    return None;
                }
                let message = String::from_utf8_lossy(&data[5..5 + len]).to_string();
                Some(Response::Error { message })
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_request_roundtrip() {
        let req = Request::Register {
            worker_id: WorkerId(42),
            capacity: 1000,
        };

        let bytes = req.to_bytes();
        let decoded = Request::from_bytes(&bytes).unwrap();

        if let Request::Register {
            worker_id,
            capacity,
        } = decoded
        {
            assert_eq!(worker_id.0, 42);
            assert_eq!(capacity, 1000);
        } else {
            panic!("Wrong variant");
        }
    }

    #[test]
    fn test_response_roundtrip() {
        let resp = Response::HeartbeatAck { global_tick: 12345 };

        let bytes = resp.to_bytes();
        let decoded = Response::from_bytes(&bytes).unwrap();

        if let Response::HeartbeatAck { global_tick } = decoded {
            assert_eq!(global_tick, 12345);
        } else {
            panic!("Wrong variant");
        }
    }
}
