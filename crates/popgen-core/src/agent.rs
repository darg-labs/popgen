//! Agent state and core types

use crate::ids::{AgentId, ArchetypeId, GroupId, NodeId};
use crate::traits::Traits;
use std::collections::HashMap;

/// Core agent state (always present, regardless of plugins)
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CoreState {
    /// Unique identifier
    pub id: AgentId,

    /// Agent name
    pub name: String,

    /// Agent archetype (defines behavior patterns)
    pub archetype: ArchetypeId,

    /// Personality traits (Big Five)
    pub traits: Traits,

    /// Current location in the world graph (None if not placed)
    pub location: Option<NodeId>,

    /// Group memberships
    pub group_memberships: Vec<GroupId>,

    /// Relationships with other agents
    pub relationships: Vec<Relationship>,

    /// Dynamic properties for plugin/system use
    pub properties: HashMap<String, String>,
}

impl CoreState {
    /// Create a new agent with the given name and traits
    pub fn new(name: impl Into<String>, traits: Traits, location: Option<NodeId>) -> Self {
        Self {
            id: AgentId::new(),
            name: name.into(),
            archetype: ArchetypeId::default(),
            traits,
            location,
            group_memberships: Vec::new(),
            relationships: Vec::new(),
            properties: HashMap::new(),
        }
    }

    /// Find relationship with another agent
    pub fn find_relationship(&self, other_id: &AgentId) -> Option<&Relationship> {
        self.relationships.iter().find(|r| &r.other_id == other_id)
    }

    /// Find or create relationship with another agent
    pub fn get_or_create_relationship(&mut self, other_id: AgentId) -> &mut Relationship {
        if let Some(idx) = self
            .relationships
            .iter()
            .position(|r| r.other_id == other_id)
        {
            &mut self.relationships[idx]
        } else {
            self.relationships.push(Relationship {
                other_id,
                ..Default::default()
            });
            self.relationships.last_mut().unwrap()
        }
    }
}

/// Relationship between two agents
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Relationship {
    /// ID of the other agent
    pub other_id: AgentId,

    /// Trust level (-1.0 to 1.0)
    pub trust: f32,

    /// Closeness/intimacy (0.0 to 1.0)
    pub closeness: f32,

    /// How the agent feels about the other (-1.0 to 1.0)
    pub sentiment: f32,

    /// Number of interactions
    pub interaction_count: u32,

    /// Relationship type
    pub kind: RelationshipKind,
}

/// Type of relationship
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RelationshipKind {
    /// No specific relationship
    #[default]
    Acquaintance,
    /// Friend
    Friend,
    /// Close friend
    CloseFriend,
    /// Romantic partner
    Partner,
    /// Family member
    Family,
    /// Coworker
    Coworker,
    /// Enemy/rival
    Rival,
}
