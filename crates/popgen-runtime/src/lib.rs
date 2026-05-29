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
use crate::integration::{
    DecisionRequest, NoOpLlmService, NoOpWorldQuery, PluginRegistry, RoutedDecision,
    RoutingTickInfo, SharedDecisionRouter, SharedLlmService, SharedWorldQuery, Tier,
};
use crate::state::{AgentStore, StateSync, StateSyncConfig};
use popgen_core::agent::CoreState;
use popgen_core::AgentId;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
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

    /// Optional decision router (LLM tiers). When `None`, agents use the
    /// built-in need-driven heuristic.
    decision_router: Option<SharedDecisionRouter>,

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

    /// Spawn a new agent at a position with explicit initial needs/emotions.
    ///
    /// Like [`Self::spawn_agent_at`], but lets a caller (e.g. a scenario loader)
    /// override the default cognitive state. `None` values keep the defaults.
    pub fn spawn_agent_full(
        &self,
        core: CoreState,
        x: f32,
        y: f32,
        needs: Option<popgen_core::cognitive::NeedState>,
        emotions: Option<popgen_core::cognitive::EmotionalState>,
    ) -> AgentId {
        let id = core.id;
        let (sender, receiver) = create_inbox(self.config.inbox_capacity);

        let handle = AgentHandle::new(id, sender);
        self.pool.insert(handle);

        let mut actor = AgentActor::with_position(core, receiver, x, y);
        if let Some(needs) = needs {
            actor.needs = needs;
        }
        if let Some(emotions) = emotions {
            actor.emotions = emotions;
        }
        self.agents.write().insert(id, actor);

        debug!(agent_id = %id, x, y, "Spawned agent with custom state");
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
        let router = self.decision_router.clone();
        let plugins = self.plugin_registry.clone();
        let pool = self.pool.clone();
        let agent_task = tokio::spawn(async move {
            while let Ok(event) = tick_rx.recv().await {
                match event {
                    TickEvent::TickStart { tick, time } => {
                        // The free-running loop ignores the per-tick outcome; the
                        // step-locked driver (`run_steplocked`) consumes it.
                        let _ = process_tick_inner(
                            tick, time, &agents, &config, &router, &plugins, &pool,
                        )
                        .await;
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

    /// Drive the simulation **step-locked** for `ticks` ticks, invoking `on_tick`
    /// after each tick with its [`TickOutcome`].
    ///
    /// Unlike [`Self::run`], this advances to tick N+1 only after tick N's agents
    /// are fully processed — so it stays correct under slow (LLM-latency)
    /// decisions, where the free-running tick loop would race ahead and drop
    /// ticks. It does not start the tick loop, event router, or command loop.
    /// Returns the final population snapshot (core state + position).
    pub async fn run_steplocked<F>(
        &self,
        ticks: u64,
        mut on_tick: F,
    ) -> Vec<(CoreState, (f32, f32))>
    where
        F: FnMut(u64, &TickOutcome),
    {
        let mut time = chrono::Utc::now();
        let delta = chrono::Duration::milliseconds(self.config.sim_delta().as_millis() as i64);
        for tick in 0..ticks {
            time += delta;
            let outcome = process_tick_inner(
                tick,
                time,
                &self.agents,
                &self.config,
                &self.decision_router,
                &self.plugin_registry,
                &self.pool,
            )
            .await;
            on_tick(tick, &outcome);
        }
        let agents = self.agents.read();
        agents.values().map(|a| (a.core.clone(), a.position)).collect()
    }
}

/// One agent's applied decision for a tick (for experiment logging).
#[derive(Debug, Clone)]
pub struct DecisionRecord {
    /// Agent that decided.
    pub agent_id: AgentId,
    /// Tier that served the decision (`None` = heuristic / no router).
    pub tier: Option<Tier>,
    /// The activity the agent ended the tick with.
    pub action: String,
    /// The agent's features at decision time (for learned-router training).
    pub features: crate::integration::AgentFeatures,
}

/// The result of processing a single tick.
#[derive(Debug, Default)]
pub struct TickOutcome {
    /// Per-agent applied decisions this tick.
    pub decisions: Vec<DecisionRecord>,
    /// Number of agents that died (were removed) this tick.
    pub deaths: usize,
    /// Number of agents born (spawned) this tick.
    pub births: usize,
}

/// Process one tick (Pass A perception → B route → C act → D systems) for all
/// agents. Shared by the free-running loop ([`Runtime::run`]) and the
/// step-locked driver ([`Runtime::run_steplocked`]) so the two never diverge.
///
/// The agent-map lock is released across the async routing `await` (Pass B):
/// Pass A snapshots owned [`DecisionRequest`]s, then the lock is dropped before
/// awaiting, then re-acquired to apply results.
#[allow(clippy::too_many_arguments)]
async fn process_tick_inner(
    tick: u64,
    time: chrono::DateTime<chrono::Utc>,
    agents: &Arc<parking_lot::RwLock<HashMap<AgentId, AgentActor>>>,
    config: &Arc<RuntimeConfig>,
    router: &Option<SharedDecisionRouter>,
    plugins: &Arc<PluginRegistry>,
    pool: &Arc<AgentPool>,
) -> TickOutcome {
    let ctx = TickContext::new(tick, time, config.sim_delta());

    // Pass A: perception + state update; snapshot decision requests under lock.
    //
    // For the Schelling-style conformity study (config.social_signal), we
    // first snapshot every agent's position + current activity under a brief
    // read lock so that during the write-locked main loop we can compute each
    // agent's "neighbor doing signal_action" count without re-borrowing.
    let neighbor_snapshot: Option<Vec<(AgentId, (f32, f32), Option<String>)>> =
        config.social_signal.as_ref().map(|_| {
            let r = agents.read();
            r.iter()
                .map(|(id, a)| (*id, a.position, a.current_activity.clone()))
                .collect()
        });

    let requests: Vec<(AgentId, DecisionRequest)> = {
        let mut agents = agents.write();
        let mut panicked = Vec::new();
        let mut reqs = Vec::new();
        for (id, agent) in agents.iter_mut() {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                agent.process_inbox(&ctx);
                agent.update_needs(config);
                agent.update_emotions(config.emotion_decay_factor);
                agent.apply_need_pressure();
            }));
            if res.is_err() {
                tracing::error!(agent_id = %id, "Agent panicked during perception, removing");
                panicked.push(*id);
                continue;
            }
            if router.is_some() {
                // Build per-agent extras (neighbor signal for the Schelling
                // study; other rows of the taxonomy can add their own keys
                // here). Heuristic tier ignores extras entirely; the LLM tier
                // sees them via DecisionRequest.context.
                let extras = neighbor_signal_extras(
                    *id,
                    agent.position,
                    config.social_signal.as_ref(),
                    neighbor_snapshot.as_deref(),
                );
                reqs.push((
                    *id,
                    agent.build_decision_request(&config.decision_actions, extras.as_ref()),
                ));
            }
        }
        for id in &panicked {
            agents.remove(id);
        }
        reqs
    };

    // Pass B: route decisions asynchronously with NO lock held.
    let decisions: HashMap<AgentId, RoutedDecision> = match router {
        Some(r) => {
            let info = RoutingTickInfo { tick, time };
            r.decide_batch(&info, requests).await.into_iter().collect()
        }
        None => HashMap::new(),
    };

    // Pass C: re-acquire the lock; apply each decision (or the heuristic),
    // execute the activity, and record what was applied.
    let mut records = Vec::new();
    {
        let mut agents = agents.write();
        let mut panicked = Vec::new();
        for (id, agent) in agents.iter_mut() {
            let mut rng = agent_rng(config.seed, tick, *id);
            let routed = decisions.get(id).and_then(|r| r.decision.clone());
            let tier = decisions.get(id).map(|r| r.tier);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                match &routed {
                    Some(d) => agent.apply_decision(d),
                    None => agent.decide_activity(),
                }
                agent.execute_activity(&mut rng);
            }));
            if res.is_err() {
                tracing::error!(agent_id = %id, "Agent panicked during action, removing");
                panicked.push(*id);
                continue;
            }
            records.push(DecisionRecord {
                agent_id: *id,
                tier,
                action: agent
                    .current_activity
                    .clone()
                    .unwrap_or_else(|| "idle".to_string()),
                features: agent.features(),
            });
        }
        for id in panicked {
            agents.remove(&id);
        }
    }

    // Pass D: condition systems. Skipped when none are registered. Emotions are
    // mirrored into properties first; Death events remove the agent, Birth events
    // spawn a newborn (age 0) at the parent's position.
    let mut deaths = 0;
    let mut births = 0;
    if plugins.enabled_count() > 0 {
        let plugin_ctx = ctx.to_plugin_context(config.seed);
        let mut agents = agents.write();
        let mut dead = Vec::new();
        let mut newborns: Vec<(AgentId, (f32, f32))> = Vec::new(); // (parent, position)
        for (id, agent) in agents.iter_mut() {
            let events = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                agent.sync_properties();
                plugins.apply_all(&mut agent.core, &plugin_ctx)
            }))
            .unwrap_or_default();
            for ev in &events {
                match ev {
                    popgen_core::AnyEvent::Death { .. } => dead.push(*id),
                    popgen_core::AnyEvent::Birth { .. } => newborns.push((*id, agent.position)),
                    _ => {}
                }
            }
        }

        deaths = dead.len();
        for id in dead {
            agents.remove(&id);
            pool.remove(&id);
        }

        births = newborns.len();
        for (parent, pos) in newborns {
            // Deterministic newborn RNG, decorrelated from the parent's movement RNG.
            let mut rng = agent_rng(config.seed, tick ^ 0xB17B_B17B, parent);
            let id = AgentId::from_rng(&mut rng);
            let mut core = CoreState {
                id,
                name: format!("born_{}", &id.0.to_string()[..8]),
                traits: popgen_core::traits::Traits::random(&mut rng),
                ..Default::default()
            };
            core.properties.insert("age".to_string(), "0".to_string());
            let gender = if rng.gen::<bool>() { "female" } else { "male" };
            core.properties.insert("gender".to_string(), gender.to_string());

            let (sender, receiver) = create_inbox(config.inbox_capacity);
            pool.insert(AgentHandle::new(id, sender));
            agents.insert(id, AgentActor::with_position(core, receiver, pos.0, pos.1));
        }
    }

    TickOutcome { decisions: records, deaths, births }
}

/// Derive a deterministic per-agent, per-tick RNG from the runtime master seed.
///
/// Mixing in the agent id means each agent's randomness is independent of the
/// order in which agents are iterated (the agent map is a `HashMap`), so runs
/// with the same seed are reproducible. The canonical decision/activity site is
/// the `agent_task` in [`Runtime::run`].
/// Build the per-agent neighbor-signal context for the Schelling-style
/// conformity study (row 4 of the decision taxonomy).
///
/// When `social_signal` is `Some`, scans the `snapshot` of (id, position,
/// activity) for agents within `radius` of `me_pos` (excluding `me_id`),
/// counts how many are currently doing `signal_action`, and emits two
/// context keys: a human-readable `"social_signal"` line and a structured
/// `"neighbor_signal_fraction"` (used by analysis). Returns `None` when no
/// social signal is configured, so the heuristic path is exactly unchanged.
fn neighbor_signal_extras(
    me_id: AgentId,
    me_pos: (f32, f32),
    social_signal: Option<&crate::config::SocialSignalConfig>,
    snapshot: Option<&[(AgentId, (f32, f32), Option<String>)]>,
) -> Option<HashMap<String, String>> {
    let cfg = social_signal?;
    let snap = snapshot?;
    let radius2 = cfg.radius * cfg.radius;
    let (mut nearby, mut signaling) = (0usize, 0usize);
    for (other_id, other_pos, other_activity) in snap {
        if *other_id == me_id {
            continue;
        }
        let dx = other_pos.0 - me_pos.0;
        let dy = other_pos.1 - me_pos.1;
        if dx * dx + dy * dy > radius2 {
            continue;
        }
        nearby += 1;
        if other_activity
            .as_deref()
            .map(|a| a.contains(&cfg.signal_action))
            .unwrap_or(false)
        {
            signaling += 1;
        }
    }
    let mut m = HashMap::new();
    m.insert(
        "social_signal".to_string(),
        format!(
            "Of {} nearby people, {} are currently {}.",
            nearby, signaling, cfg.signal_action
        ),
    );
    let frac = if nearby == 0 {
        0.0
    } else {
        signaling as f32 / nearby as f32
    };
    m.insert("neighbor_signal_fraction".to_string(), format!("{:.3}", frac));
    Some(m)
}

fn agent_rng(seed: u64, tick: u64, id: AgentId) -> rand::rngs::StdRng {
    let uuid = id.0.as_u128();
    let id_mix = (uuid as u64) ^ ((uuid >> 64) as u64);
    let mixed = seed
        ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ id_mix.wrapping_mul(0xD1B5_4A32_D192_ED03);
    rand::rngs::StdRng::seed_from_u64(mixed)
}

/// Builder for constructing a Runtime
pub struct RuntimeBuilder {
    config: RuntimeConfig,
    llm_service: Option<SharedLlmService>,
    world_query: Option<SharedWorldQuery>,
    decision_router: Option<SharedDecisionRouter>,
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
            decision_router: None,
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

    /// Set the decision router (LLM tiers). When unset, agents use the
    /// built-in need-driven heuristic.
    pub fn decision_router(mut self, router: SharedDecisionRouter) -> Self {
        self.decision_router = Some(router);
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
            decision_router: self.decision_router,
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
