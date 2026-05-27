//! Tick phases and context

use chrono::{DateTime, Utc};
use std::time::Duration;

/// Phases of a simulation tick
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickPhase {
    /// Phase 1: Perceive environment and process inbox
    Perception,

    /// Phase 2: Update internal state (needs decay, emotion update)
    StateUpdate,

    /// Phase 3: Make decisions (may involve LLM)
    Decision,

    /// Phase 4: Execute actions
    Action,

    /// Phase 5: Emit events and sync state
    Emit,
}

impl TickPhase {
    /// Get the next phase in sequence
    pub fn next(self) -> Option<Self> {
        match self {
            Self::Perception => Some(Self::StateUpdate),
            Self::StateUpdate => Some(Self::Decision),
            Self::Decision => Some(Self::Action),
            Self::Action => Some(Self::Emit),
            Self::Emit => None,
        }
    }

    /// Get all phases in order
    pub fn all() -> &'static [Self] {
        &[
            Self::Perception,
            Self::StateUpdate,
            Self::Decision,
            Self::Action,
            Self::Emit,
        ]
    }
}

/// Context provided during tick processing
#[derive(Clone, Debug)]
pub struct TickContext {
    /// Current tick number
    pub tick: u64,

    /// Simulation time
    pub time: DateTime<Utc>,

    /// Time elapsed since last tick (simulation time)
    pub delta: Duration,

    /// Current phase
    pub phase: TickPhase,
}

impl TickContext {
    /// Create a new tick context
    pub fn new(tick: u64, time: DateTime<Utc>, delta: Duration) -> Self {
        Self {
            tick,
            time,
            delta,
            phase: TickPhase::Perception,
        }
    }

    /// Create a copy with a different phase
    pub fn with_phase(&self, phase: TickPhase) -> Self {
        Self {
            tick: self.tick,
            time: self.time,
            delta: self.delta,
            phase,
        }
    }

    /// Convert to `popgen_core::plugin::TickContext`, attaching the master seed
    /// so condition systems can derive reproducible randomness.
    pub fn to_plugin_context(&self, seed: u64) -> popgen_core::plugin::TickContext {
        popgen_core::plugin::TickContext {
            time: self.time,
            delta: self.delta,
            tick: self.tick,
            seed,
        }
    }
}
