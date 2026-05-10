//! PopGen Runtime - Async simulation engine
//!
//! This crate provides the runtime for executing agent simulations:
//! - Actor-based agent system with inbox message passing
//! - Sharded agent pool for scalable concurrent access
//! - 5-phase tick loop (Perception → StateUpdate → Decision → Action → Emit)
//! - Event bus for pub/sub event broadcasting
//! - State sync with API for viewport queries
//! - Integration traits for LLM, world, and plugins
//!
//! # Example
//!
//! ```ignore
//! use popgen_runtime::{Runtime, RuntimeBuilder, RuntimeConfig};
//!
//! #[tokio::main]
//! async fn main() {
//!     let runtime = RuntimeBuilder::new()
//!         .config(RuntimeConfig::default())
//!         .build()
//!         .unwrap();
//!
//!     let handle = runtime.handle();
//!
//!     // Start simulation in background
//!     let runtime_task = tokio::spawn(async move {
//!         runtime.run().await
//!     });
//!
//!     // Control via handle
//!     handle.start().await.unwrap();
//!
//!     // ... later
//!     handle.stop().await.unwrap();
//! }
//! ```

#![warn(missing_docs)]

pub mod actor;
pub mod config;
pub mod control;
pub mod error;
pub mod event;
pub mod integration;
pub mod scheduler;
pub mod state;

// Re-exports
pub use config::RuntimeConfig;
pub use control::{ControlCommand, RuntimeHandle};
pub use error::{ControlError, QueryError, RuntimeError};
pub use scheduler::{TickContext, TickEvent, TickLoop, TickLoopState, TickPhase, TickStats};

use crate::actor::{create_inbox, AgentActor, AgentHandle, AgentPool};
use crate::event::{EventBus, EventBusConfig, EventRouter};
use crate::integration::{NoOpLlmService, NoOpWorldQuery, PluginRegistry, SharedLlmService, SharedWorldQuery};
use crate::state::{AgentStore, StateSync, StateSyncConfig};
use popgen_core::agent::CoreState;
use popgen_core::AgentId;
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// The main simulation runtime
pub struct Runtime {
    /// Runtime configuration
    config: Arc<RuntimeConfig>,

    /// Agent pool
    pool: Arc<AgentPool>,

    /// Tick loop
    tick_loop: Arc<TickLoop>,

    /// Event bus
    event_bus: Arc<EventBus>,

    /// Event router
    event_router: Arc<EventRouter>,

    /// Agent store
    agent_store: Arc<AgentStore>,

    /// State sync
    state_sync: Arc<StateSync>,

    /// LLM service
    llm_service: SharedLlmService,

    /// World query
    world_query: SharedWorldQuery,

    /// Plugin registry
    plugin_registry: Arc<PluginRegistry>,

    /// Control command receiver
    command_rx: mpsc::Receiver<ControlCommand>,

    /// Control command sender (for handle creation)
    command_tx: mpsc::Sender<ControlCommand>,

    /// Agent actors (owned by runtime)
    agents: Arc<parking_lot::RwLock<std::collections::HashMap<AgentId, AgentActor>>>,
}

impl Runtime {
    /// Get a handle for controlling the runtime
    pub fn handle(&self) -> RuntimeHandle {
        RuntimeHandle::new(
            self.command_tx.clone(),
            self.tick_loop.clone(),
            self.agent_store.clone(),
            self.state_sync.clone(),
        )
    }

    /// Get the state sync reference for wiring callbacks
    ///
    /// This should be called before `run()` to set up callbacks that connect
    /// the runtime's state sync to the API's AppState.
    pub fn state_sync(&self) -> &Arc<StateSync> {
        &self.state_sync
    }

    /// Get the event bus for subscribing to events
    pub fn event_bus(&self) -> Arc<EventBus> {
        self.event_bus.clone()
    }

    /// Get the plugin registry
    pub fn plugin_registry(&self) -> Arc<PluginRegistry> {
        self.plugin_registry.clone()
    }

    /// Spawn a new agent
    pub fn spawn_agent(&self, core: CoreState) -> AgentId {
        self.spawn_agent_at(core, 0.0, 0.0)
    }

    /// Spawn a new agent at a specific position
    pub fn spawn_agent_at(&self, core: CoreState, x: f32, y: f32) -> AgentId {
        let id = core.id;
        let (sender, receiver) = create_inbox(self.config.inbox_capacity);

        // Create handle and add to pool
        let handle = AgentHandle::new(id, sender);
        self.pool.insert(handle);

        // Create actor with position
        let actor = AgentActor::with_position(core, receiver, x, y);
        self.agents.write().insert(id, actor);

        debug!(agent_id = %id, x, y, "Spawned agent at position");
        id
    }

    /// Remove an agent
    pub fn remove_agent(&self, id: &AgentId) -> bool {
        let removed_from_pool = self.pool.remove(id).is_some();
        let removed_from_actors = self.agents.write().remove(id).is_some();

        if removed_from_pool || removed_from_actors {
            debug!(agent_id = %id, "Removed agent");
        }

        removed_from_pool && removed_from_actors
    }

    /// Run the runtime (blocking until shutdown)
    pub async fn run(mut self) -> Result<(), RuntimeError> {
        info!(
            agents = self.pool.len(),
            config = ?self.config,
            "Starting runtime"
        );

        // Start the tick loop in background
        let tick_loop = self.tick_loop.clone();
        let tick_handle = tokio::spawn(async move {
            tick_loop.run().await
        });

        // Start the event router in background
        let event_router = self.event_router.clone();
        let router_handle = tokio::spawn(async move {
            event_router.run().await;
        });

        // Start agent processing task - subscribes to tick events and
        // processes each agent with panic isolation
        let mut tick_rx = self.tick_loop.subscribe();
        let agents = self.agents.clone();
        let config = self.config.clone();
        let agent_task = tokio::spawn(async move {
            while let Ok(event) = tick_rx.recv().await {
                match event {
                    TickEvent::TickStart { tick, time } => {
                        let ctx = TickContext::new(tick, time, config.sim_delta());
                        let mut agents = agents.write();
                        let mut panicked = Vec::new();

                        for (id, agent) in agents.iter_mut() {
                            let result = std::panic::catch_unwind(
                                std::panic::AssertUnwindSafe(|| {
                                    agent.process_inbox(&ctx);
                                    agent.update_needs(&config);
                                    agent.update_emotions(config.emotion_decay_factor);
                                    agent.execute_activity();
                                }),
                            );

                            if result.is_err() {
                                tracing::error!(
                                    agent_id = %id,
                                    "Agent panicked during tick, removing from simulation"
                                );
                                panicked.push(*id);
                            }
                        }

                        for id in panicked {
                            agents.remove(&id);
                        }
                    }
                    TickEvent::Stopped => break,
                    _ => {}
                }
            }
        });

        // Process control commands
        while let Some(cmd) = self.command_rx.recv().await {
            match cmd {
                ControlCommand::Start => {
                    // Tick loop starts automatically
                    self.state_sync
                        .set_status(state::SimulationStatus::Running);
                    info!("Simulation started");
                }

                ControlCommand::Pause => {
                    self.tick_loop.pause();
                    self.state_sync.set_status(state::SimulationStatus::Paused);
                    info!("Simulation paused");
                }

                ControlCommand::Resume => {
                    self.tick_loop.resume();
                    self.state_sync
                        .set_status(state::SimulationStatus::Running);
                    info!("Simulation resumed");
                }

                ControlCommand::Stop => {
                    self.tick_loop.stop();
                    self.state_sync
                        .set_status(state::SimulationStatus::Stopped);
                    info!("Simulation stopped");
                }

                ControlCommand::Step => {
                    if let Err(e) = self.tick_loop.step().await {
                        warn!(error = %e, "Step failed");
                    }
                }

                ControlCommand::SetTimeScale(scale) => {
                    // Would update config - for now just log
                    debug!(scale, "Time scale change requested (not implemented)");
                }

                ControlCommand::QueryAgent(id, response_tx) => {
                    let result = self.agent_store.get_full_state(&id).await;
                    let _ = response_tx.send(result);
                }

                ControlCommand::SpawnAgent(core) => {
                    self.spawn_agent(core);
                }

                ControlCommand::RemoveAgent(id) => {
                    self.remove_agent(&id);
                }

                ControlCommand::Shutdown => {
                    info!("Shutdown requested");
                    self.tick_loop.stop();
                    break;
                }
            }
        }

        // Wait for tick loop and agent task to finish
        let _ = tick_handle.await;
        agent_task.abort();

        info!("Runtime shutdown complete");
        Ok(())
    }

    /// Process one tick for all agents (called by tick loop via message passing)
    ///
    /// Each agent is wrapped in `catch_unwind` so a panic in one agent cannot
    /// crash the runtime or affect other agents.
    async fn process_agent_tick(&self, ctx: &TickContext) {
        let config = &self.config;

        let mut agents = self.agents.write();
        let mut panicked = Vec::new();

        for (id, agent) in agents.iter_mut() {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                agent.process_inbox(ctx);

                if ctx.phase == TickPhase::StateUpdate {
                    agent.update_needs(config);
                    agent.update_emotions(config.emotion_decay_factor);
                }

                if ctx.phase == TickPhase::Action {
                    agent.execute_activity();
                }
            }));

            if result.is_err() {
                tracing::error!(agent_id = %id, "Agent panicked during tick, removing from simulation");
                panicked.push(*id);
            }
        }

        for id in panicked {
            agents.remove(&id);
            self.pool.remove(&id);
        }
    }
}

/// Builder for constructing a Runtime
pub struct RuntimeBuilder {
    config: RuntimeConfig,
    llm_service: Option<SharedLlmService>,
    world_query: Option<SharedWorldQuery>,
    event_bus_config: EventBusConfig,
    state_sync_config: StateSyncConfig,
}

impl RuntimeBuilder {
    /// Create a new RuntimeBuilder
    pub fn new() -> Self {
        Self {
            config: RuntimeConfig::default(),
            llm_service: None,
            world_query: None,
            event_bus_config: EventBusConfig::default(),
            state_sync_config: StateSyncConfig::default(),
        }
    }

    /// Set runtime configuration
    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = config;
        self
    }

    /// Set LLM service
    pub fn llm_service(mut self, service: SharedLlmService) -> Self {
        self.llm_service = Some(service);
        self
    }

    /// Set world query service
    pub fn world_query(mut self, query: SharedWorldQuery) -> Self {
        self.world_query = Some(query);
        self
    }

    /// Set event bus configuration
    pub fn event_bus_config(mut self, config: EventBusConfig) -> Self {
        self.event_bus_config = config;
        self
    }

    /// Set state sync configuration
    pub fn state_sync_config(mut self, config: StateSyncConfig) -> Self {
        self.state_sync_config = config;
        self
    }

    /// Build the runtime
    pub fn build(self) -> Result<Runtime, RuntimeError> {
        let config = Arc::new(self.config);

        // Create agent pool
        let pool = Arc::new(AgentPool::new(config.shard_count));

        // Create tick loop
        let tick_loop = Arc::new(TickLoop::new(config.clone(), pool.clone()));

        // Create event bus
        let event_bus = Arc::new(EventBus::new(self.event_bus_config));

        // Create event router
        let event_router = Arc::new(EventRouter::new(event_bus.clone(), pool.clone()));

        // Create agent store
        let agent_store = Arc::new(AgentStore::new(pool.clone()));

        // Create state sync
        let state_sync = Arc::new(StateSync::new(self.state_sync_config, pool.clone()));

        // Create or use provided LLM service
        let llm_service: SharedLlmService = self
            .llm_service
            .unwrap_or_else(|| Arc::new(NoOpLlmService::new()));

        // Create or use provided world query
        let world_query: SharedWorldQuery = self
            .world_query
            .unwrap_or_else(|| Arc::new(NoOpWorldQuery::new()));

        // Create plugin registry
        let plugin_registry = Arc::new(PluginRegistry::new());

        // Create control channel
        let (command_tx, command_rx) = mpsc::channel(64);

        info!(
            shard_count = config.shard_count,
            tps = config.ticks_per_second,
            "Runtime built"
        );

        Ok(Runtime {
            config,
            pool,
            tick_loop,
            event_bus,
            event_router,
            agent_store,
            state_sync,
            llm_service,
            world_query,
            plugin_registry,
            command_rx,
            command_tx,
            agents: Arc::new(parking_lot::RwLock::new(std::collections::HashMap::new())),
        })
    }
}

impl Default for RuntimeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::agent::CoreState;
    use uuid::Uuid;

    #[tokio::test]
    async fn test_runtime_builder() {
        let runtime = RuntimeBuilder::new()
            .config(RuntimeConfig::default())
            .build()
            .unwrap();

        assert_eq!(runtime.pool.len(), 0);
    }

    #[tokio::test]
    async fn test_spawn_agent() {
        let runtime = RuntimeBuilder::new().build().unwrap();

        let core = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };

        let id = runtime.spawn_agent(core);
        assert!(runtime.pool.contains(&id));
        assert_eq!(runtime.pool.len(), 1);
    }

    #[tokio::test]
    async fn test_remove_agent() {
        let runtime = RuntimeBuilder::new().build().unwrap();

        let core = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };

        let id = runtime.spawn_agent(core);
        assert!(runtime.pool.contains(&id));

        runtime.remove_agent(&id);
        assert!(!runtime.pool.contains(&id));
    }

    #[tokio::test]
    async fn test_runtime_handle() {
        let runtime = RuntimeBuilder::new().build().unwrap();
        let handle = runtime.handle();

        assert_eq!(handle.state(), TickLoopState::Stopped);
        assert_eq!(handle.agent_count(), 0);
    }
}
