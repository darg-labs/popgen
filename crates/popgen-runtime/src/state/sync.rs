//! State sync between runtime and API
//!
//! This module synchronizes runtime state with the API's AppState,
//! enabling viewport queries and WebSocket broadcasts.

use crate::actor::{AgentBriefState, AgentPool, QueryKind, QueryResponse};
use crate::event::EventEnvelope;
use crate::scheduler::TickContext;
use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use popgen_core::AgentId;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tracing::trace;

/// State sync configuration
#[derive(Debug, Clone)]
pub struct StateSyncConfig {
    /// How often to sync spatial index (in ticks)
    pub spatial_sync_interval: u64,
    /// Query timeout for agent states
    pub query_timeout: Duration,
    /// Max agents to query per batch
    pub batch_size: usize,
}

impl Default for StateSyncConfig {
    fn default() -> Self {
        Self {
            spatial_sync_interval: 1, // Every tick
            query_timeout: Duration::from_secs(1),
            batch_size: 1000,
        }
    }
}

/// Simulation status (mirroring API's SimulationStatus)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimulationStatus {
    /// Not running
    #[default]
    Stopped,
    /// Ticking
    Running,
    /// Paused; can be resumed
    Paused,
}

/// Spatial agent data for sync
#[derive(Debug, Clone)]
pub struct SpatialAgentData {
    /// Agent id
    pub id: AgentId,
    /// World x coordinate
    pub x: f32,
    /// World y coordinate
    pub y: f32,
    /// `AgentStateIcon` discriminant
    pub state_icon: u8,
    /// Facing direction, 0-7 for the 8 compass directions
    pub direction: u8,
}

impl From<AgentBriefState> for SpatialAgentData {
    fn from(state: AgentBriefState) -> Self {
        Self {
            id: state.id,
            x: state.x,
            y: state.y,
            state_icon: state.state_icon,
            direction: state.direction,
        }
    }
}

/// Callback for syncing spatial data to API
pub type SpatialSyncCallback = Box<dyn Fn(Vec<SpatialAgentData>) + Send + Sync>;

/// Callback for syncing simulation status
pub type StatusSyncCallback = Box<dyn Fn(SimulationStatus, u64, DateTime<Utc>) + Send + Sync>;

/// Callback for syncing events
pub type EventSyncCallback = Box<dyn Fn(EventEnvelope) + Send + Sync>;

/// State synchronizer between runtime and API
pub struct StateSync {
    /// Configuration
    config: StateSyncConfig,

    /// Agent pool reference
    pool: Arc<AgentPool>,

    /// Current tick
    current_tick: AtomicU64,

    /// Current simulation time
    current_time: RwLock<DateTime<Utc>>,

    /// Current status
    status: RwLock<SimulationStatus>,

    /// Spatial sync callback
    on_spatial_sync: RwLock<Option<SpatialSyncCallback>>,

    /// Status sync callback
    on_status_sync: RwLock<Option<StatusSyncCallback>>,

    /// Event sync callback
    on_event_sync: RwLock<Option<EventSyncCallback>>,
}

impl StateSync {
    /// Create a new state synchronizer
    pub fn new(config: StateSyncConfig, pool: Arc<AgentPool>) -> Self {
        Self {
            config,
            pool,
            current_tick: AtomicU64::new(0),
            current_time: RwLock::new(Utc::now()),
            status: RwLock::new(SimulationStatus::Stopped),
            on_spatial_sync: RwLock::new(None),
            on_status_sync: RwLock::new(None),
            on_event_sync: RwLock::new(None),
        }
    }

    /// Set spatial sync callback
    pub fn set_spatial_callback(&self, callback: SpatialSyncCallback) {
        *self.on_spatial_sync.write() = Some(callback);
    }

    /// Set status sync callback
    pub fn set_status_callback(&self, callback: StatusSyncCallback) {
        *self.on_status_sync.write() = Some(callback);
    }

    /// Set event sync callback
    pub fn set_event_callback(&self, callback: EventSyncCallback) {
        *self.on_event_sync.write() = Some(callback);
    }

    /// Sync tick state
    pub async fn sync_tick(&self, ctx: &TickContext) {
        self.current_tick.store(ctx.tick, Ordering::Relaxed);
        *self.current_time.write() = ctx.time;

        // Check if we should sync spatial data
        if ctx.tick.is_multiple_of(self.config.spatial_sync_interval) {
            self.sync_spatial().await;
        }

        // Sync status
        self.sync_status();

        trace!(tick = ctx.tick, "State synced");
    }

    /// Sync spatial data to API
    async fn sync_spatial(&self) {
        // Do not hold the callback lock across the await below.
        if self.on_spatial_sync.read().is_none() {
            return;
        }

        // Collect all agent positions
        let agents = self.collect_agent_positions().await;

        // Call the callback
        if let Some(ref cb) = *self.on_spatial_sync.read() {
            cb(agents);
        }
    }

    /// Collect agent positions from pool
    async fn collect_agent_positions(&self) -> Vec<SpatialAgentData> {
        let shard_count = self.pool.shard_count();
        let mut handles = Vec::with_capacity(shard_count);
        let timeout = self.config.query_timeout;

        for shard_idx in 0..shard_count {
            let pool = self.pool.clone();

            handles.push(tokio::spawn(async move {
                let mut agents = Vec::new();

                for handle in pool.shard_iter(shard_idx) {
                    if let Ok(QueryResponse::Brief(state)) =
                        handle.query_with_timeout(QueryKind::Brief, timeout).await
                    {
                        agents.push(SpatialAgentData::from(state));
                    }
                }

                agents
            }));
        }

        let mut all_agents = Vec::with_capacity(self.pool.len());

        for handle in handles {
            if let Ok(agents) = handle.await {
                all_agents.extend(agents);
            }
        }

        all_agents
    }

    /// Sync simulation status
    fn sync_status(&self) {
        let callback = self.on_status_sync.read();
        if let Some(ref cb) = *callback {
            let status = *self.status.read();
            let tick = self.current_tick.load(Ordering::Relaxed);
            let time = *self.current_time.read();
            cb(status, tick, time);
        }
    }

    /// Sync an event
    pub fn sync_event(&self, envelope: EventEnvelope) {
        let callback = self.on_event_sync.read();
        if let Some(ref cb) = *callback {
            cb(envelope);
        }
    }

    /// Set simulation status
    pub fn set_status(&self, status: SimulationStatus) {
        *self.status.write() = status;
        self.sync_status();
    }

    /// Get current tick
    pub fn current_tick(&self) -> u64 {
        self.current_tick.load(Ordering::Relaxed)
    }

    /// Get current time
    pub fn current_time(&self) -> DateTime<Utc> {
        *self.current_time.read()
    }

    /// Get current status
    pub fn status(&self) -> SimulationStatus {
        *self.status.read()
    }

    /// Get agent count
    pub fn agent_count(&self) -> usize {
        self.pool.len()
    }
}

/// Shared state sync handle
pub type SharedStateSync = Arc<StateSync>;

/// Builder for creating StateSync with API integration
pub struct StateSyncBuilder {
    config: StateSyncConfig,
    pool: Option<Arc<AgentPool>>,
    spatial_callback: Option<SpatialSyncCallback>,
    status_callback: Option<StatusSyncCallback>,
    event_callback: Option<EventSyncCallback>,
}

impl StateSyncBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            config: StateSyncConfig::default(),
            pool: None,
            spatial_callback: None,
            status_callback: None,
            event_callback: None,
        }
    }

    /// Set configuration
    pub fn config(mut self, config: StateSyncConfig) -> Self {
        self.config = config;
        self
    }

    /// Set agent pool
    pub fn pool(mut self, pool: Arc<AgentPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Set spatial sync callback
    pub fn on_spatial_sync<F>(mut self, callback: F) -> Self
    where
        F: Fn(Vec<SpatialAgentData>) + Send + Sync + 'static,
    {
        self.spatial_callback = Some(Box::new(callback));
        self
    }

    /// Set status sync callback
    pub fn on_status_sync<F>(mut self, callback: F) -> Self
    where
        F: Fn(SimulationStatus, u64, DateTime<Utc>) + Send + Sync + 'static,
    {
        self.status_callback = Some(Box::new(callback));
        self
    }

    /// Set event sync callback
    pub fn on_event_sync<F>(mut self, callback: F) -> Self
    where
        F: Fn(EventEnvelope) + Send + Sync + 'static,
    {
        self.event_callback = Some(Box::new(callback));
        self
    }

    /// Build the state sync
    pub fn build(self) -> Result<StateSync, &'static str> {
        let pool = self.pool.ok_or("Agent pool is required")?;

        let sync = StateSync::new(self.config, pool);

        if let Some(cb) = self.spatial_callback {
            sync.set_spatial_callback(cb);
        }

        if let Some(cb) = self.status_callback {
            sync.set_status_callback(cb);
        }

        if let Some(cb) = self.event_callback {
            sync.set_event_callback(cb);
        }

        Ok(sync)
    }
}

impl Default for StateSyncBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_state_sync_status() {
        let pool = Arc::new(AgentPool::new(4));
        let sync = StateSync::new(StateSyncConfig::default(), pool);

        assert_eq!(sync.status(), SimulationStatus::Stopped);

        sync.set_status(SimulationStatus::Running);
        assert_eq!(sync.status(), SimulationStatus::Running);

        sync.set_status(SimulationStatus::Paused);
        assert_eq!(sync.status(), SimulationStatus::Paused);
    }

    #[test]
    fn test_state_sync_with_callback() {
        let pool = Arc::new(AgentPool::new(4));

        let call_count = Arc::new(AtomicUsize::new(0));
        let call_count_clone = call_count.clone();

        let sync = StateSyncBuilder::new()
            .pool(pool)
            .on_status_sync(move |_status, _tick, _time| {
                call_count_clone.fetch_add(1, Ordering::Relaxed);
            })
            .build()
            .unwrap();

        sync.set_status(SimulationStatus::Running);

        assert_eq!(call_count.load(Ordering::Relaxed), 1);
    }
}
