//! Integration module - traits for LLM, world, and plugins

mod llm;
mod plugin;
mod world;

pub use llm::{Decision, DecisionRequest, LlmError, LlmService, NoOpLlmService, SharedLlmService};
pub use plugin::{PluginRegistry, SharedPluginRegistry};
pub use world::{
    NodeInfo, NoOpWorldQuery, PathSegment, SharedWorldQuery, WorldError, WorldPath, WorldQuery,
};
