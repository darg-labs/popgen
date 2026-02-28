//! PopGen Cluster - Distributed simulation
//!
//! This crate provides distributed simulation infrastructure using NNG
//! (nanomsg next generation) for messaging between coordinator and worker nodes.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                     Coordinator                                  │
//! │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
//! │  │ Worker   │  │ Region   │  │ Migration│  │  Clock   │        │
//! │  │ Registry │  │ Manager  │  │ Handler  │  │  Sync    │        │
//! │  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
//! └───────────────────────────────┬─────────────────────────────────┘
//!                                 │ NNG (REQ/REP)
//! ┌───────────────────────────────┼─────────────────────────────────┐
//! │                       Workers │                                  │
//! │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
//! │  │   Worker 1   │  │   Worker 2   │  │   Worker N   │          │
//! │  │  (Regions)   │  │  (Regions)   │  │  (Regions)   │          │
//! │  └──────────────┘  └──────────────┘  └──────────────┘          │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Example
//!
//! ```ignore
//! use popgen_cluster::{Coordinator, Worker, ClusterConfig};
//!
//! // Start coordinator
//! let config = ClusterConfig::default();
//! let coordinator = Coordinator::new(config.clone())?;
//! coordinator.initialize_world(((0.0, 0.0), (10000.0, 10000.0)));
//!
//! // Connect worker
//! let worker = Worker::connect(config, 10000)?;
//! let regions = worker.request_regions(4)?;
//! ```

#![warn(missing_docs)]

pub mod config;
pub mod coordinator;
pub mod error;
pub mod message;
pub mod region;
pub mod worker;

pub use config::ClusterConfig;
pub use coordinator::{Coordinator, WorkerInfo};
pub use error::{ClusterError, ClusterResult};
pub use message::{RegionAssignment, RegionId, Request, Response, WorkerId};
pub use region::{Region, RegionManager};
pub use worker::Worker;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_types() {
        let worker_id = WorkerId(42);
        assert_eq!(format!("{}", worker_id), "Worker(42)");

        let region_id = RegionId(7);
        assert_eq!(format!("{}", region_id), "Region(7)");
    }
}
