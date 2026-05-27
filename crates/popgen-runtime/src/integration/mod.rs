//! Integration module - traits for LLM, world, and plugins

mod llm;
mod plugin;
mod routing;
mod world;

pub use llm::{
    AgentFeatures, Decision, DecisionRequest, LlmError, LlmService, NoOpLlmService, SharedLlmService,
};
pub use plugin::{PluginRegistry, SharedPluginRegistry};
pub use routing::{
    DecisionRouter, RoutedDecision, RoutingTickInfo, SharedDecisionRouter, Tier,
};
pub use world::{
    NodeInfo, NoOpWorldQuery, PathSegment, SharedWorldQuery, WorldError, WorldPath, WorldQuery,
};
