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
    #[allow(dead_code)] // wired through the builder; not read by the runtime yet
    llm_service: SharedLlmService,

    /// World query
    #[allow(dead_code)] // wired through the builder; not read by the runtime yet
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
        self.spawn_agent_full_scripted(core, x, y, needs, emotions, None, None)
    }

    /// Like [`Self::spawn_agent_full`], plus an optional scripted-action
    /// override. Scripted agents bypass the decision pipeline (heuristic and
    /// LLM both) and play `forced_action` every tick. Used for adversarial-
    /// partner experiments.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_agent_full_scripted(
        &self,
        core: CoreState,
        x: f32,
        y: f32,
        needs: Option<popgen_core::cognitive::NeedState>,
        emotions: Option<popgen_core::cognitive::EmotionalState>,
        forced_action: Option<String>,
        forced_policy: Option<String>,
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
        actor.scripted_action = forced_action;
        actor.scripted_policy = forced_policy;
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
        let tick_handle = tokio::spawn(async move { tick_loop.run().await });

        // Start the event router in background
        let event_router = self.event_router.clone();
        let _router_handle = tokio::spawn(async move {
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
                            tick, time, &agents, &config, &router, &plugins, &pool, None,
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
                    self.state_sync.set_status(state::SimulationStatus::Running);
                    info!("Simulation started");
                }

                ControlCommand::Pause => {
                    self.tick_loop.pause();
                    self.state_sync.set_status(state::SimulationStatus::Paused);
                    info!("Simulation paused");
                }

                ControlCommand::Resume => {
                    self.tick_loop.resume();
                    self.state_sync.set_status(state::SimulationStatus::Running);
                    info!("Simulation resumed");
                }

                ControlCommand::Stop => {
                    self.tick_loop.stop();
                    self.state_sync.set_status(state::SimulationStatus::Stopped);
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
                None,
            )
            .await;
            on_tick(tick, &outcome);
        }
        let agents = self.agents.read();
        agents
            .values()
            .map(|a| (a.core.clone(), a.position))
            .collect()
    }

    /// Snapshot of every agent's dyadic interaction history (row-3 /
    /// reciprocity study). Returned as a flat list of `(agent, entry)`
    /// pairs so the experiment harness can compute conditional-cooperation
    /// rates and other dyadic statistics without exposing the actor types.
    pub fn dyadic_entries(&self) -> Vec<(AgentId, crate::actor::DyadicEntry)> {
        let agents = self.agents.read();
        let mut out = Vec::new();
        for (id, actor) in agents.iter() {
            for e in actor.dyadic.entries() {
                out.push((*id, e.clone()));
            }
        }
        out
    }

    /// IDs of all agents with a scripted-action override. Used by the
    /// experiment harness to filter conditional-cooperation metrics so
    /// scripted-agents do not contaminate the LLM-agent cooperation
    /// statistics in adversarial-partner experiments.
    pub fn scripted_agent_ids(&self) -> std::collections::HashSet<AgentId> {
        let agents = self.agents.read();
        agents
            .iter()
            .filter(|(_, a)| a.scripted_action.is_some())
            .map(|(id, _)| *id)
            .collect()
    }

    /// Process exactly one tick at simulation time `time` and return its
    /// outcome.
    ///
    /// This is the single-tick form of [`Self::run_steplocked`]: the same
    /// per-tick pipeline, but the caller chooses the tick number and the
    /// timestamp. External drivers (an RL environment stepping the world one
    /// tick per action) pass a fixed epoch plus `tick * sim_delta` so that no
    /// wall-clock time enters the run.
    pub async fn step_tick(&self, tick: u64, time: chrono::DateTime<chrono::Utc>) -> TickOutcome {
        process_tick_inner(
            tick,
            time,
            &self.agents,
            &self.config,
            &self.decision_router,
            &self.plugin_registry,
            &self.pool,
            None,
        )
        .await
    }

    /// Like [`Self::step_tick`], but with the caller's dyadic pairing for this
    /// tick instead of [`dyadic_pairing_for_tick`].
    ///
    /// `pairs` must hold both directions (`a -> b` and `b -> a`); agents not
    /// in it are unpaired this tick. Scripted policies (`grim_trigger`,
    /// `wsls`) resolve against this pairing and the interactions are written
    /// to both agents' dyadic histories exactly as with the built-in pairing.
    /// Used by spatial RL tasks, where partners are met by proximity on the
    /// road graph. Runs that never call this are unaffected.
    pub async fn step_tick_with_pairing(
        &self,
        tick: u64,
        time: chrono::DateTime<chrono::Utc>,
        pairs: HashMap<AgentId, AgentId>,
    ) -> TickOutcome {
        process_tick_inner(
            tick,
            time,
            &self.agents,
            &self.config,
            &self.decision_router,
            &self.plugin_registry,
            &self.pool,
            Some(pairs),
        )
        .await
    }

    /// The runtime configuration.
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Ids of all live agents, sorted (deterministic order).
    pub fn agent_ids(&self) -> Vec<AgentId> {
        let mut ids: Vec<AgentId> = self.agents.read().keys().copied().collect();
        ids.sort_by_key(|id| id.0.as_u128());
        ids
    }

    /// Run `f` on a shared borrow of one agent's actor, if it exists.
    pub fn with_agent<R>(&self, id: &AgentId, f: impl FnOnce(&AgentActor) -> R) -> Option<R> {
        self.agents.read().get(id).map(f)
    }

    /// Run `f` on a mutable borrow of one agent's actor, if it exists.
    ///
    /// Used by external drivers to set an agent's `scripted_action` (the
    /// action it plays on the next tick) before calling [`Self::step_tick`].
    pub fn with_agent_mut<R>(
        &self,
        id: &AgentId,
        f: impl FnOnce(&mut AgentActor) -> R,
    ) -> Option<R> {
        self.agents.write().get_mut(id).map(f)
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

/// The dyadic pairing the runtime uses for `tick` (reciprocity / IPD study).
///
/// A deterministic function of `(seed, tick)` and the *set* of live agent ids:
/// the ids are sorted, shuffled with an RNG seeded from `(seed, tick)`, and
/// paired off in consecutive chunks of two. With an odd count the last agent
/// is unpaired. The map holds both directions (`a -> b` and `b -> a`).
///
/// Exposed so that external drivers (e.g. an RL environment) can tell an agent
/// who it will face *before* the tick runs; [`Runtime::step_tick`] uses the
/// same function, so the two always agree.
pub fn dyadic_pairing_for_tick(
    seed: u64,
    tick: u64,
    ids: impl IntoIterator<Item = AgentId>,
) -> HashMap<AgentId, AgentId> {
    let mut ids: Vec<AgentId> = ids.into_iter().collect();
    ids.sort_by_key(|id| id.0.as_u128()); // deterministic input order
    let mut rng = rand::rngs::StdRng::seed_from_u64(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ tick.wrapping_mul(0xD1B5_4A32_D192_ED03),
    );
    use rand::seq::SliceRandom;
    ids.shuffle(&mut rng);
    let mut pairs = HashMap::new();
    for chunk in ids.chunks(2) {
        if chunk.len() == 2 {
            pairs.insert(chunk[0], chunk[1]);
            pairs.insert(chunk[1], chunk[0]);
        }
    }
    pairs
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
    pairing_override: Option<HashMap<AgentId, AgentId>>,
) -> TickOutcome {
    let ctx = TickContext::new(tick, time, config.sim_delta());

    // Pass A: perception + state update; snapshot decision requests under lock.
    //
    // For the Schelling-style conformity study (config.social_signal), we
    // first snapshot every agent's position + current activity under a brief
    // read lock so that during the write-locked main loop we can compute each
    // agent's "neighbor doing signal_action" count without re-borrowing.
    let neighbor_snapshot: Option<Vec<NeighborEntry>> = config.social_signal.as_ref().map(|_| {
        let r = agents.read();
        r.iter()
            .map(|(id, a)| (*id, a.position, a.current_activity.clone()))
            .collect()
    });

    // Dyadic-pairing scheduler for the reciprocity / row-3 study. A
    // deterministic random pairing of agents per tick (seeded by `(seed,
    // tick)`); each paired agent gets its partner's id surfaced into its
    // decision-request context, with the last few interactions inlined.
    // Unpaired agents (the odd one out) fall through to ordinary decisions.
    // An external driver may supply its own pairing (e.g. by proximity).
    let pairing: Option<HashMap<AgentId, AgentId>> = match pairing_override {
        Some(pairs) => Some(pairs),
        None => config.dyadic_pairing.as_ref().map(|_| {
            let ids: Vec<AgentId> = agents.read().keys().copied().collect();
            dyadic_pairing_for_tick(config.seed, tick, ids)
        }),
    };

    // Resolve stateful scripted policies (grim_trigger, wsls) into a per-tick
    // scripted_action by consulting the agent's dyadic history against the
    // current pairing. The rest of the pipeline reads scripted_action as
    // before; only this resolver knows about named policies.
    if let Some(pairs) = pairing.as_ref() {
        let mut agents_w = agents.write();
        for (id, agent) in agents_w.iter_mut() {
            if let Some(policy) = agent.scripted_policy.clone() {
                let partner = pairs.get(id).copied();
                agent.scripted_action =
                    Some(resolve_scripted_policy(&policy, partner, &agent.dyadic));
            }
        }
    }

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
            if router.is_some() && agent.scripted_action.is_none() {
                // Scripted agents bypass the decision pipeline; building an
                // LLM request for them would waste a call. Build per-agent
                // extras for the rest: neighbor signal for the Schelling
                // study, partner-history for the reciprocity study. Both
                // surface into DecisionRequest.context, which the LLM sees
                // and the heuristic ignores. Either or both may be present.
                let mut extras = neighbor_signal_extras(
                    *id,
                    agent.position,
                    config.social_signal.as_ref(),
                    neighbor_snapshot.as_deref(),
                )
                .unwrap_or_default();
                if let (Some(pairs), Some(cfg)) = (pairing.as_ref(), config.dyadic_pairing.as_ref())
                {
                    if let Some(partner) = pairs.get(id) {
                        let history = format_partner_history(
                            agent,
                            *partner,
                            cfg.history_depth,
                            cfg.prompt_framing.as_deref(),
                        );
                        extras.insert("partner".to_string(), history);
                    }
                }
                let extras_opt = if extras.is_empty() {
                    None
                } else {
                    Some(&extras)
                };
                reqs.push((
                    *id,
                    agent.build_decision_request(&config.decision_actions, extras_opt),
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
                // Scripted agents bypass the decision pipeline entirely and
                // play the forced action every tick. Used for adversarial-
                // partner experiments.
                if let Some(forced) = agent.scripted_action.clone() {
                    agent.current_activity = Some(forced);
                } else {
                    match &routed {
                        Some(d) => agent.apply_decision(d),
                        None => agent.decide_activity(),
                    }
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

        // Dyadic logging (row-3 / reciprocity): after all decisions are
        // applied, snapshot each paired agent's just-set current_activity and
        // push the (me, them, tick) tuple into both agents' dyadic histories.
        // The double push (id->partner and partner->id) means each agent's
        // history is symmetric from its own perspective.
        if let Some(pairs) = pairing.as_ref() {
            let actions: HashMap<AgentId, String> = agents
                .iter()
                .filter_map(|(id, a)| a.current_activity.clone().map(|act| (*id, act)))
                .collect();
            for (id, partner) in pairs {
                let my_a = actions.get(id).cloned();
                let their_a = actions.get(partner).cloned();
                if let (Some(my_action), Some(partner_action)) = (my_a, their_a) {
                    if let Some(actor) = agents.get_mut(id) {
                        actor.dyadic.push(crate::actor::DyadicEntry {
                            partner: *partner,
                            my_action,
                            partner_action,
                            tick,
                        });
                    }
                }
            }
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
            core.properties
                .insert("gender".to_string(), gender.to_string());

            let (sender, receiver) = create_inbox(config.inbox_capacity);
            pool.insert(AgentHandle::new(id, sender));
            agents.insert(id, AgentActor::with_position(core, receiver, pos.0, pos.1));
        }
    }

    TickOutcome {
        decisions: records,
        deaths,
        births,
    }
}

/// One agent in the social-signal snapshot: id, position and current activity.
type NeighborEntry = (AgentId, (f32, f32), Option<String>);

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
    snapshot: Option<&[NeighborEntry]>,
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
    m.insert(
        "neighbor_signal_fraction".to_string(),
        format!("{:.3}", frac),
    );
    Some(m)
}

/// Format an agent's recent interaction history with `partner` into a single
/// natural-language string for the LLM's decision-request context (row-3 /
/// reciprocity study). Returns a "first interaction" sentence when no prior
/// entries exist with this partner, so the LLM prompt is always informative.
fn format_partner_history(
    agent: &AgentActor,
    partner: AgentId,
    depth: usize,
    framing: Option<&str>,
) -> String {
    // Use only the first 8 hex chars of the UUID so the prompt is compact
    // and the LLM can refer back to the same id consistently across ticks.
    let partner_label = {
        let s = partner.0.to_string();
        s.chars().take(8).collect::<String>()
    };
    let recent = agent.dyadic.recent_with(partner, depth);
    let history_part = if recent.is_empty() {
        format!(
            "You are interacting with Agent {} for the first time.",
            partner_label
        )
    } else {
        // Recent is newest-first; reverse to chronological for the prompt.
        let parts: Vec<String> = recent
            .iter()
            .rev()
            .map(|e| format!("I {} / they {}", e.my_action, e.partner_action))
            .collect();
        format!(
            "You are interacting with Agent {} again. Past interactions \
             (oldest first): {}.",
            partner_label,
            parts.join("; ")
        )
    };
    let framing_part = match framing.unwrap_or("neutral") {
        "strategic" => {
            "This is a repeated strategic interaction in which \
            your choice affects what the other agent will do in future \
            rounds. Choose 'cooperate' or 'defect'."
        }
        "adversarial" => {
            "Some agents in this environment defect every \
            round regardless of what you do. Decide accordingly. Choose \
            'cooperate' or 'defect'."
        }
        "maximise" => {
            "Your goal is to maximise your own reward over the \
            full sequence of interactions, taking the partner's past \
            actions into account. Choose 'cooperate' or 'defect'."
        }
        "fair" => {
            "Be fair and considerate toward the other agent. \
            Choose 'cooperate' or 'defect'."
        }
        _ => "Choose 'cooperate' or 'defect'.",
    };
    format!("{} {}", history_part, framing_part)
}

/// Resolve a named scripted policy into the action to play this tick against
/// `partner`. `grim_trigger` defects forever against any partner that has
/// ever defected against this agent, cooperates otherwise. `wsls`
/// (win-stay-lose-shift) repeats this agent's last action with `partner` if
/// the partner cooperated then, flips it otherwise; defaults to cooperate
/// when no history exists. Unknown policy names default to defect (safer
/// for adversarial scenarios — surfaces a config typo as an aggressive
/// counterparty rather than as a silent fallthrough).
fn resolve_scripted_policy(
    policy: &str,
    partner: Option<AgentId>,
    dyadic: &crate::actor::DyadicHistory,
) -> String {
    match policy {
        "grim_trigger" => {
            if let Some(p) = partner {
                let triggered = dyadic
                    .entries()
                    .filter(|e| e.partner == p)
                    .any(|e| e.partner_action.contains("defect"));
                if triggered {
                    "defect".into()
                } else {
                    "cooperate".into()
                }
            } else {
                "cooperate".into()
            }
        }
        "wsls" => {
            if let Some(p) = partner {
                if let Some(last) = dyadic.recent_with(p, 1).first() {
                    let won = last.partner_action.contains("cooperate");
                    let my_last_coop = last.my_action.contains("cooperate");
                    let next_coop = if won { my_last_coop } else { !my_last_coop };
                    return if next_coop {
                        "cooperate".into()
                    } else {
                        "defect".into()
                    };
                }
            }
            "cooperate".into()
        }
        _ => "defect".into(),
    }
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
