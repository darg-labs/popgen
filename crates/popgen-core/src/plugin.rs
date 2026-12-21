//! Plugin system for extensible human condition modeling

use crate::agent::CoreState;
use crate::ids::ConditionId;

/// Plugin metadata
#[derive(Clone, Debug)]
pub struct PluginMeta {
    /// Unique identifier
    pub id: ConditionId,
    /// Plugin name
    pub name: String,
    /// Version string
    pub version: String,
    /// Description
    pub description: String,
    /// Author
    pub author: String,
}

/// Check result for condition system
#[derive(Clone, Debug)]
pub enum ConditionCheckResult {
    /// Condition is not active
    Inactive,
    /// Condition is active
    Active,
    /// Condition just triggered
    Triggered,
}

/// Simplified trait for condition systems (plugins)
pub trait ConditionSystem: Send + Sync + 'static {
    /// Get plugin metadata
    fn metadata(&self) -> PluginMeta;

    /// Check if condition applies to agent
    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult;

    /// Apply condition effects to agent
    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent>;
}

/// Trait object for random number generation
pub trait RngCore: rand::RngCore + Send {}
impl<T: rand::RngCore + Send> RngCore for T {}

/// Context provided during tick processing
#[derive(Clone, Debug)]
pub struct TickContext {
    /// Current simulation time
    pub time: chrono::DateTime<chrono::Utc>,

    /// Time elapsed since last tick
    pub delta: std::time::Duration,

    /// Simulation tick number
    pub tick: u64,

    /// Master RNG seed, so condition systems can derive deterministic,
    /// reproducible randomness (see `popgen_systems::common::system_rng`).
    pub seed: u64,
}

/// Type-erased event for cross-system communication
#[derive(Clone, Debug)]
pub enum AnyEvent {
    /// Agent died
    Death {
        /// Agent who died
        agent_id: crate::ids::AgentId,
        /// Cause of death
        cause: String,
    },

    /// Agent was born
    Birth {
        /// Newborn agent
        agent_id: crate::ids::AgentId,
        /// Parent agents (if any)
        parents: Option<(crate::ids::AgentId, crate::ids::AgentId)>,
        /// Location of birth
        location: Option<crate::ids::NodeId>,
    },

    /// Relationship changed significantly
    RelationshipChange {
        /// First agent in relationship
        agent_a: crate::ids::AgentId,
        /// Second agent in relationship
        agent_b: crate::ids::AgentId,
        /// Change in relationship strength (-1.0 to 1.0)
        delta: f32,
    },

    /// Agent moved locations
    Movement {
        /// Agent who moved
        agent_id: crate::ids::AgentId,
        /// Previous location (if any)
        from: Option<crate::ids::NodeId>,
        /// New location (if any)
        to: Option<crate::ids::NodeId>,
    },

    /// Conversation started
    ConversationStart {
        /// Participants in conversation
        participants: Vec<crate::ids::AgentId>,
        /// Topic of conversation (if any)
        topic: Option<String>,
    },

    /// Conversation ended
    ConversationEnd {
        /// Participants in conversation
        participants: Vec<crate::ids::AgentId>,
        /// Summary of conversation (if any)
        summary: Option<String>,
    },

    /// Agent changed activity
    ActivityChange {
        /// Agent who changed activity
        agent_id: crate::ids::AgentId,
        /// Previous activity
        from: Option<String>,
        /// New activity
        to: Option<String>,
    },

    /// Memory created
    MemoryCreated {
        /// Agent who created memory
        agent_id: crate::ids::AgentId,
        /// Memory ID
        memory_id: crate::ids::MemoryId,
        /// Importance score
        importance: f32,
    },

    /// Agent's emotional state changed significantly
    EmotionChange {
        /// Agent whose emotions changed
        agent_id: crate::ids::AgentId,
        /// Description of change
        description: String,
    },

    /// Agent's needs changed significantly
    NeedChange {
        /// Agent whose needs changed
        agent_id: crate::ids::AgentId,
        /// Which need changed
        need: String,
        /// New value
        value: f32,
    },

    /// Custom event from a plugin
    PluginEvent {
        /// Source plugin
        source: ConditionId,
        /// Event kind
        kind: String,
        /// Affected agents
        affected_agents: Vec<crate::ids::AgentId>,
        /// Serialized data
        data: Vec<u8>,
    },
}

/// DSL schema definition for plugin configuration
#[derive(Clone, Debug, Default)]
pub struct DslSchema {
    /// TOML configuration fields
    pub config_fields: Vec<ConfigField>,

    /// Rule templates
    pub rule_templates: Vec<RuleTemplate>,
}

/// A configuration field in the DSL
#[derive(Clone, Debug)]
pub struct ConfigField {
    /// Field name
    pub name: String,
    /// Field type
    pub field_type: FieldType,
    /// Description
    pub description: String,
    /// Default value (as TOML string)
    pub default: Option<String>,
}

/// Type of a configuration field
#[derive(Clone, Debug)]
pub enum FieldType {
    /// Boolean
    Bool,
    /// Integer
    Int,
    /// Floating-point number
    Float,
    /// String
    String,
    /// Array of the given element type
    Array(Box<FieldType>),
    /// Map from the first type (keys) to the second (values)
    Map(Box<FieldType>, Box<FieldType>),
}

/// A rule template for the DSL
#[derive(Clone, Debug)]
pub struct RuleTemplate {
    /// Template name
    pub name: String,
    /// Description
    pub description: String,
    /// Example usage
    pub example: String,
}
