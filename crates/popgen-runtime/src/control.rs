//! Runtime control - commands and handle for external control

use crate::actor::{AgentBriefState, AgentFullState};
use crate::error::{ControlError, QueryError};
use crate::scheduler::{TickEvent, TickLoop, TickLoopState, TickStats};
use crate::state::{AgentStore, StateSync};
use chrono::{DateTime, Utc};
use popgen_core::{AgentId, Memory, Relationship};
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc, oneshot};

/// Control command for the runtime
#[derive(Debug)]
pub enum ControlCommand {
    /// Start the simulation
    Start,
    /// Pause the simulation
    Pause,
    /// Resume the simulation
    Resume,
    /// Stop the simulation
    Stop,
    /// Step one tick (when paused)
    Step,
    /// Set time scale
    SetTimeScale(f64),
    /// Query an agent
    QueryAgent(AgentId, oneshot::Sender<Result<AgentFullState, QueryError>>),
    /// Spawn a new agent
    SpawnAgent(popgen_core::agent::CoreState),
    /// Remove an agent
    RemoveAgent(AgentId),
    /// Shutdown the runtime
    Shutdown,
}

/// Control response
#[derive(Debug)]
pub enum ControlResponse {
    /// Command executed successfully
    Ok,
    /// Command failed
    Error(ControlError),
    /// Status information
    Status {
        /// Tick loop state
        state: TickLoopState,
        /// Current tick
        tick: u64,
        /// Current simulation time
        time: DateTime<Utc>,
        /// Number of agents
        agents: usize,
    },
}

/// Handle for controlling the runtime from outside
#[derive(Clone)]
pub struct RuntimeHandle {
    /// Command sender
    command_tx: mpsc::Sender<ControlCommand>,

    /// Tick loop reference
    tick_loop: Arc<TickLoop>,

    /// Agent store reference
    agent_store: Arc<AgentStore>,

    /// State sync reference
    #[allow(dead_code)] // keeps the sync task's state alive with the handle
    state_sync: Arc<StateSync>,
}

impl RuntimeHandle {
    /// Create a new runtime handle
    pub fn new(
        command_tx: mpsc::Sender<ControlCommand>,
        tick_loop: Arc<TickLoop>,
        agent_store: Arc<AgentStore>,
        state_sync: Arc<StateSync>,
    ) -> Self {
        Self {
            command_tx,
            tick_loop,
            agent_store,
            state_sync,
        }
    }

    /// Start the simulation
    pub async fn start(&self) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::Start)
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Pause the simulation
    pub async fn pause(&self) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::Pause)
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Resume the simulation
    pub async fn resume(&self) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::Resume)
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Stop the simulation
    pub async fn stop(&self) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::Stop)
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Step one tick (when paused)
    pub async fn step(&self) -> Result<u64, ControlError> {
        // Direct step through tick loop
        self.tick_loop
            .step()
            .await
            .map_err(|e| ControlError::RuntimeError(e.to_string()))
    }

    /// Set time scale
    pub async fn set_time_scale(&self, scale: f64) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::SetTimeScale(scale))
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Shutdown the runtime
    pub async fn shutdown(&self) -> Result<(), ControlError> {
        self.command_tx
            .send(ControlCommand::Shutdown)
            .await
            .map_err(|_| ControlError::ChannelClosed)?;
        Ok(())
    }

    /// Get current state
    pub fn state(&self) -> TickLoopState {
        self.tick_loop.state()
    }

    /// Get current tick
    pub fn tick(&self) -> u64 {
        self.tick_loop.current_tick()
    }

    /// Get current simulation time
    pub fn time(&self) -> DateTime<Utc> {
        self.tick_loop.current_time()
    }

    /// Get tick statistics
    pub fn stats(&self) -> TickStats {
        self.tick_loop.stats()
    }

    /// Get agent count
    pub fn agent_count(&self) -> usize {
        self.agent_store.count()
    }

    /// Check if simulation is running
    pub fn is_running(&self) -> bool {
        self.tick_loop.is_running()
    }

    /// Check if simulation is paused
    pub fn is_paused(&self) -> bool {
        self.tick_loop.is_paused()
    }

    /// Subscribe to tick events
    pub fn subscribe_ticks(&self) -> broadcast::Receiver<TickEvent> {
        self.tick_loop.subscribe()
    }

    // Agent queries

    /// Get agent full state
    pub async fn get_agent(&self, id: &AgentId) -> Result<AgentFullState, QueryError> {
        self.agent_store.get_full_state(id).await
    }

    /// Get agent brief state
    pub async fn get_agent_brief(&self, id: &AgentId) -> Result<AgentBriefState, QueryError> {
        self.agent_store.get_brief_state(id).await
    }

    /// Get agent position
    pub async fn get_agent_position(&self, id: &AgentId) -> Result<(f32, f32, u8), QueryError> {
        self.agent_store.get_position(id).await
    }

    /// Get agent memories
    pub async fn get_agent_memories(
        &self,
        id: &AgentId,
        limit: usize,
    ) -> Result<Vec<Memory>, QueryError> {
        self.agent_store.get_memories(id, limit).await
    }

    /// Get agent relationships
    pub async fn get_agent_relationships(
        &self,
        id: &AgentId,
    ) -> Result<Vec<Relationship>, QueryError> {
        self.agent_store.get_relationships(id).await
    }

    /// Get all agent IDs
    pub fn all_agent_ids(&self) -> Vec<AgentId> {
        self.agent_store.all_ids()
    }

    /// Check if agent exists
    pub fn agent_exists(&self, id: &AgentId) -> bool {
        self.agent_store.exists(id)
    }

    /// Get all brief states
    pub async fn all_agent_briefs(&self) -> Vec<AgentBriefState> {
        self.agent_store.collect_all_brief_states().await
    }

    /// Collect a full snapshot of all agents for persistence.
    ///
    /// Returns a vector of `(CoreState, (x, y))` tuples suitable for
    /// serializing and later restoring via `spawn_agent_at`.
    pub async fn snapshot(&self) -> Vec<(popgen_core::agent::CoreState, (f32, f32))> {
        let ids = self.agent_store.all_ids();

        // Issue every query concurrently. Agents drain their whole inbox each
        // tick, so all of these resolve within a single tick. Awaiting them
        // sequentially would instead cost one tick *per agent*.
        let (cores, positions) = futures::future::join(
            futures::future::join_all(ids.iter().map(|id| self.agent_store.get_core_state(id))),
            futures::future::join_all(ids.iter().map(|id| self.agent_store.get_position(id))),
        )
        .await;

        let mut results = Vec::with_capacity(ids.len());
        for ((id, core), pos) in ids.iter().zip(cores).zip(positions) {
            match (core, pos) {
                (Ok(core), Ok((x, y, _))) => results.push((core, (x, y))),
                _ => tracing::warn!(agent_id = %id, "Failed to snapshot agent state"),
            }
        }

        results
    }
}

impl std::fmt::Debug for RuntimeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeHandle")
            .field("state", &self.state())
            .field("tick", &self.tick())
            .field("agents", &self.agent_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::AgentPool;
    use crate::config::RuntimeConfig;
    use crate::state::StateSyncConfig;

    #[tokio::test]
    async fn test_control_handle_state() {
        let config = Arc::new(RuntimeConfig::default());
        let pool = Arc::new(AgentPool::new(4));

        let tick_loop = Arc::new(TickLoop::new(config.clone(), pool.clone()));
        let agent_store = Arc::new(AgentStore::new(pool.clone()));
        let state_sync = Arc::new(StateSync::new(StateSyncConfig::default(), pool.clone()));

        let (tx, _rx) = mpsc::channel(32);
        let handle = RuntimeHandle::new(tx, tick_loop, agent_store, state_sync);

        assert_eq!(handle.state(), TickLoopState::Stopped);
        assert_eq!(handle.tick(), 0);
        assert_eq!(handle.agent_count(), 0);
    }
}
