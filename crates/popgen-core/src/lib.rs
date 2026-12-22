//! PopGen Core - Agent types, cognitive model, and plugin traits
//!
//! This crate provides the foundational types for the PopGen simulation:
//! - Agent identity and state
//! - Cognitive model (memory, emotions, needs, traits)
//! - Plugin system traits (ConditionSystem)
//! - Core ID types and serialization

#![warn(missing_docs)]

pub mod agent;
pub mod cognitive;
pub mod generator;
pub mod ids;
pub mod memory;
pub mod plugin;
pub mod time;
pub mod traits;

pub use agent::*;
pub use ids::*;
pub use memory::{Memory, MemoryKind};
pub use plugin::{AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta};
pub use traits::Traits;
