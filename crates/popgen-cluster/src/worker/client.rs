//! Worker client implementation

use crate::config::ClusterConfig;
use crate::error::{ClusterError, ClusterResult};
use crate::message::{RegionAssignment, Request, Response, WorkerId};
use nng::options::Options;
use std::sync::atomic::{AtomicU64, Ordering};

/// Worker client for connecting to coordinator
pub struct Worker {
    #[allow(dead_code)] // for the worker loop, which is not implemented yet
    config: ClusterConfig,
    socket: nng::Socket,
    worker_id: WorkerId,
    agent_count: AtomicU64,
}

impl Worker {
    /// Connect to coordinator
    pub fn connect(config: ClusterConfig, capacity: usize) -> ClusterResult<Self> {
        let socket = nng::Socket::new(nng::Protocol::Req0)?;

        // Set timeouts
        socket.set_opt::<nng::options::SendTimeout>(Some(config.send_timeout))?;
        socket.set_opt::<nng::options::RecvTimeout>(Some(config.recv_timeout))?;

        // Connect to coordinator
        socket.dial(&config.coordinator_addr)?;

        // Generate worker ID
        let worker_id = WorkerId(rand_worker_id());

        let worker = Self {
            config,
            socket,
            worker_id,
            agent_count: AtomicU64::new(0),
        };

        // Register with coordinator
        worker.register(capacity)?;

        tracing::info!(worker = %worker_id, "Connected to coordinator");

        Ok(worker)
    }

    /// Register with coordinator
    fn register(&self, capacity: usize) -> ClusterResult<()> {
        let request = Request::Register {
            worker_id: self.worker_id,
            capacity,
        };

        let response = self.send_request(request)?;

        match response {
            Response::Registered { .. } => Ok(()),
            Response::Error { message } => Err(ClusterError::Connection(message)),
            _ => Err(ClusterError::InvalidMessage(
                "Unexpected response".to_string(),
            )),
        }
    }

    /// Send heartbeat to coordinator
    pub fn heartbeat(&self, tick: u64) -> ClusterResult<u64> {
        let agent_count = self.agent_count.load(Ordering::Relaxed) as usize;

        let request = Request::Heartbeat {
            worker_id: self.worker_id,
            current_tick: tick,
            agent_count,
        };

        let response = self.send_request(request)?;

        match response {
            Response::HeartbeatAck { global_tick } => Ok(global_tick),
            Response::Error { message } => Err(ClusterError::Connection(message)),
            _ => Err(ClusterError::InvalidMessage(
                "Unexpected response".to_string(),
            )),
        }
    }

    /// Request regions to manage
    pub fn request_regions(&self, count: usize) -> ClusterResult<Vec<RegionAssignment>> {
        let request = Request::RequestRegions {
            worker_id: self.worker_id,
            count,
        };

        let response = self.send_request(request)?;

        match response {
            Response::RegionsAssigned { regions } => Ok(regions),
            Response::Error { message } => Err(ClusterError::Connection(message)),
            _ => Err(ClusterError::InvalidMessage(
                "Unexpected response".to_string(),
            )),
        }
    }

    /// Unregister from coordinator
    pub fn unregister(&self) -> ClusterResult<()> {
        let request = Request::Unregister {
            worker_id: self.worker_id,
        };

        let response = self.send_request(request)?;

        match response {
            Response::Unregistered => Ok(()),
            Response::Error { message } => Err(ClusterError::Connection(message)),
            _ => Err(ClusterError::InvalidMessage(
                "Unexpected response".to_string(),
            )),
        }
    }

    /// Update agent count
    pub fn set_agent_count(&self, count: usize) {
        self.agent_count.store(count as u64, Ordering::Relaxed);
    }

    /// Get worker ID
    pub fn worker_id(&self) -> WorkerId {
        self.worker_id
    }

    /// Send request and receive response
    fn send_request(&self, request: Request) -> ClusterResult<Response> {
        let request_bytes = request.to_bytes();
        self.socket
            .send(nng::Message::from(&request_bytes[..]))
            .map_err(|(_, e)| ClusterError::from(e))?;

        let response_msg = self.socket.recv()?;
        Response::from_bytes(&response_msg)
            .ok_or_else(|| ClusterError::InvalidMessage("Failed to parse response".to_string()))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Try to unregister, but don't fail if it doesn't work
        let _ = self.unregister();
    }
}

/// Generate a random worker ID
fn rand_worker_id() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();

    // Combine time with process ID for uniqueness
    (now.as_nanos() as u64) ^ (std::process::id() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rand_worker_id() {
        let id1 = rand_worker_id();
        let id2 = rand_worker_id();
        // IDs should be different (very unlikely to be the same)
        assert_ne!(id1, id2);
    }
}
