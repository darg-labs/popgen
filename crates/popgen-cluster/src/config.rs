//! Configuration for cluster coordination

use std::time::Duration;

/// Cluster configuration
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    /// Coordinator bind address
    pub coordinator_addr: String,
    /// Worker heartbeat interval
    pub heartbeat_interval: Duration,
    /// Worker timeout (no heartbeat)
    pub worker_timeout: Duration,
    /// Region size (world units)
    pub region_size: f32,
    /// Enable agent migration
    pub enable_migration: bool,
    /// Maximum agents per worker
    pub max_agents_per_worker: usize,
    /// Receive timeout for messages
    pub recv_timeout: Duration,
    /// Send timeout for messages
    pub send_timeout: Duration,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            coordinator_addr: "tcp://0.0.0.0:5555".to_string(),
            heartbeat_interval: Duration::from_secs(5),
            worker_timeout: Duration::from_secs(30),
            region_size: 1000.0,
            enable_migration: true,
            max_agents_per_worker: 10000,
            recv_timeout: Duration::from_secs(10),
            send_timeout: Duration::from_secs(5),
        }
    }
}

impl ClusterConfig {
    /// Create config with coordinator address
    pub fn with_coordinator(addr: impl Into<String>) -> Self {
        Self {
            coordinator_addr: addr.into(),
            ..Default::default()
        }
    }
}
