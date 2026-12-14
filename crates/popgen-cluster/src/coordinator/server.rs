//! Coordinator server implementation

use crate::config::ClusterConfig;
use crate::error::ClusterResult;
use crate::message::{Request, Response, WorkerId};
use crate::region::RegionManager;
use nng::options::Options;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// Information about a registered worker
#[derive(Debug, Clone)]
pub struct WorkerInfo {
    /// Worker ID
    pub id: WorkerId,
    /// Maximum agent capacity
    pub capacity: usize,
    /// Current agent count
    pub agent_count: usize,
    /// Current tick
    pub current_tick: u64,
    /// Last heartbeat time
    pub last_heartbeat: Instant,
}

/// Cluster coordinator server
pub struct Coordinator {
    config: ClusterConfig,
    socket: nng::Socket,
    workers: Arc<RwLock<HashMap<WorkerId, WorkerInfo>>>,
    regions: Arc<RwLock<RegionManager>>,
    global_tick: AtomicU64,
    running: AtomicBool,
}

impl Coordinator {
    /// Create a new coordinator
    pub fn new(config: ClusterConfig) -> ClusterResult<Self> {
        let socket = nng::Socket::new(nng::Protocol::Rep0)?;
        socket.listen(&config.coordinator_addr)?;

        tracing::info!(addr = %config.coordinator_addr, "Coordinator listening");

        Ok(Self {
            config,
            socket,
            workers: Arc::new(RwLock::new(HashMap::new())),
            regions: Arc::new(RwLock::new(RegionManager::new(1000.0))),
            global_tick: AtomicU64::new(0),
            running: AtomicBool::new(true),
        })
    }

    /// Initialize world regions
    pub fn initialize_world(&self, bounds: ((f32, f32), (f32, f32))) {
        let mut regions = self.regions.write().unwrap();
        regions.initialize(bounds);
    }

    /// Set the region size
    pub fn set_region_size(&self, size: f32) {
        let mut regions = self.regions.write().unwrap();
        *regions = RegionManager::new(size);
    }

    /// Run the coordinator (blocking)
    pub fn run(&self) -> ClusterResult<()> {
        while self.running.load(Ordering::Relaxed) {
            // Set receive timeout
            self.socket
                .set_opt::<nng::options::RecvTimeout>(Some(self.config.recv_timeout))?;

            // Receive request
            let msg = match self.socket.recv() {
                Ok(m) => m,
                Err(nng::Error::TimedOut) => {
                    // Check for worker timeouts
                    self.check_worker_timeouts();
                    continue;
                }
                Err(e) => {
                    tracing::error!(error = %e, "Receive error");
                    continue;
                }
            };

            // Parse and handle request
            let response = match Request::from_bytes(&msg) {
                Some(req) => self.handle_request(req),
                None => Response::Error {
                    message: "Invalid request".to_string(),
                },
            };

            // Send response
            let response_bytes = response.to_bytes();
            if let Err((_, e)) = self.socket.send(nng::Message::from(&response_bytes[..])) {
                tracing::error!(error = %e, "Send error");
            }
        }

        Ok(())
    }

    /// Handle a single request
    fn handle_request(&self, request: Request) -> Response {
        match request {
            Request::Register {
                worker_id,
                capacity,
            } => {
                let mut workers = self.workers.write().unwrap();
                workers.insert(
                    worker_id,
                    WorkerInfo {
                        id: worker_id,
                        capacity,
                        agent_count: 0,
                        current_tick: 0,
                        last_heartbeat: Instant::now(),
                    },
                );
                tracing::info!(worker = %worker_id, capacity, "Worker registered");
                Response::Registered { worker_id }
            }

            Request::Heartbeat {
                worker_id,
                current_tick,
                agent_count,
            } => {
                let mut workers = self.workers.write().unwrap();
                if let Some(info) = workers.get_mut(&worker_id) {
                    info.current_tick = current_tick;
                    info.agent_count = agent_count;
                    info.last_heartbeat = Instant::now();
                }

                // Update global tick to max of all workers
                let global = self.global_tick.fetch_max(current_tick, Ordering::Relaxed);

                Response::HeartbeatAck {
                    global_tick: global.max(current_tick),
                }
            }

            Request::RequestRegions { worker_id, count } => {
                let mut regions = self.regions.write().unwrap();
                let assignments = regions.assign_regions(worker_id, count);
                tracing::info!(worker = %worker_id, regions = assignments.len(), "Assigned regions");
                Response::RegionsAssigned {
                    regions: assignments,
                }
            }

            Request::GetRegionWorker { region_id } => {
                let regions = self.regions.read().unwrap();
                let worker_id = regions.get_worker(region_id);
                Response::RegionWorker {
                    region_id,
                    worker_id,
                }
            }

            Request::Unregister { worker_id } => {
                // Remove worker
                self.workers.write().unwrap().remove(&worker_id);

                // Unassign regions
                self.regions.write().unwrap().unassign_worker(worker_id);

                tracing::info!(worker = %worker_id, "Worker unregistered");
                Response::Unregistered
            }

            Request::MigrationRequest {
                agent_id,
                from_region: _,
                to_region,
            } => {
                let regions = self.regions.read().unwrap();
                if let Some(target_worker) = regions.get_worker(to_region) {
                    Response::MigrationApproved {
                        agent_id,
                        target_worker,
                    }
                } else {
                    Response::Error {
                        message: format!("No worker for region {:?}", to_region),
                    }
                }
            }

            Request::MigrateAgent {
                agent_id,
                target_region,
                ..
            } => {
                // In a real implementation, this would forward to the target worker
                tracing::debug!(agent = ?agent_id, region = ?target_region, "Migration received");
                Response::MigrationComplete { agent_id }
            }
        }
    }

    /// Check for worker timeouts and clean up
    fn check_worker_timeouts(&self) {
        let now = Instant::now();
        let timeout = self.config.worker_timeout;

        let mut workers = self.workers.write().unwrap();
        let mut regions = self.regions.write().unwrap();

        let timed_out: Vec<WorkerId> = workers
            .iter()
            .filter(|(_, info)| now.duration_since(info.last_heartbeat) > timeout)
            .map(|(id, _)| *id)
            .collect();

        for worker_id in timed_out {
            tracing::warn!(worker = %worker_id, "Worker timed out");
            workers.remove(&worker_id);
            regions.unassign_worker(worker_id);
        }
    }

    /// Stop the coordinator
    pub fn stop(&self) {
        self.running.store(false, Ordering::Relaxed);
    }

    /// Get worker count
    pub fn worker_count(&self) -> usize {
        self.workers.read().unwrap().len()
    }

    /// Get global tick
    pub fn global_tick(&self) -> u64 {
        self.global_tick.load(Ordering::Relaxed)
    }

    /// Get workers snapshot
    pub fn workers(&self) -> Vec<WorkerInfo> {
        self.workers.read().unwrap().values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_handle_register() {
        // Can't easily test without NNG socket, but we can test the handler logic
        // by creating a mock setup
    }
}
