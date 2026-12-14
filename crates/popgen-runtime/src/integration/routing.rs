//! Decision-tier routing abstraction.
//!
//! The runtime calls a [`DecisionRouter`] each tick to decide, per agent, how to
//! produce its next action. Concrete routing policies and the LLM tiers live in
//! `popgen-llm` (which depends on this crate), so this module only defines the
//! interface the runtime invokes — keeping the `popgen-llm → popgen-runtime`
//! dependency direction intact.
//!
//! The four tiers form a cost/fidelity ladder:
//! - [`Tier::T0Heuristic`] — no LLM call; the agent falls back to its built-in
//!   need-driven heuristic ([`crate::actor::AgentActor::decide_activity`]).
//! - [`Tier::T1Cache`] — a cached LLM decision (no new call).
//! - [`Tier::T2Batch`] — one LLM call shared across an archetype cluster.
//! - [`Tier::T3Full`] — a full per-agent LLM call.

use crate::integration::llm::{Decision, DecisionRequest};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use popgen_core::AgentId;

/// Which decision tier served a given agent this tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Built-in heuristic (no LLM call).
    T0Heuristic,
    /// Served from the decision cache (no new call).
    T1Cache,
    /// One LLM call shared across an archetype cluster.
    T2Batch,
    /// Full per-agent LLM call.
    T3Full,
}

impl Tier {
    /// Short stable label for logging/metrics.
    pub fn label(&self) -> &'static str {
        match self {
            Tier::T0Heuristic => "t0",
            Tier::T1Cache => "t1",
            Tier::T2Batch => "t2",
            Tier::T3Full => "t3",
        }
    }
}

/// The outcome of routing one agent's decision.
///
/// `decision` is `None` when the chosen tier defers to the agent's heuristic
/// (T0, or an LLM failure the router chose to fall back from).
#[derive(Debug, Clone)]
pub struct RoutedDecision {
    /// Tier that served this decision (for cost/fidelity accounting).
    pub tier: Tier,
    /// The LLM decision to apply, or `None` to fall back to the heuristic.
    pub decision: Option<Decision>,
}

impl RoutedDecision {
    /// Construct a heuristic-fallback outcome for the given tier.
    pub fn heuristic(tier: Tier) -> Self {
        Self {
            tier,
            decision: None,
        }
    }

    /// Construct an LLM-served outcome.
    pub fn llm(tier: Tier, decision: Decision) -> Self {
        Self {
            tier,
            decision: Some(decision),
        }
    }
}

/// Per-tick information passed to the router (kept minimal/owned).
#[derive(Debug, Clone, Copy)]
pub struct RoutingTickInfo {
    /// Current tick index (0-based).
    pub tick: u64,
    /// Current simulation time.
    pub time: DateTime<Utc>,
}

/// Decides how each agent's decision is produced for a tick.
///
/// Implementations receive owned [`DecisionRequest`] snapshots (so the runtime
/// holds no lock across the `await`) and return one [`RoutedDecision`] per agent.
/// Agents omitted from the result fall back to the heuristic.
#[async_trait]
pub trait DecisionRouter: Send + Sync {
    /// Route and resolve decisions for one tick's batch of agents.
    async fn decide_batch(
        &self,
        info: &RoutingTickInfo,
        requests: Vec<(AgentId, DecisionRequest)>,
    ) -> Vec<(AgentId, RoutedDecision)>;
}

/// Shared decision router handle.
pub type SharedDecisionRouter = std::sync::Arc<dyn DecisionRouter>;
