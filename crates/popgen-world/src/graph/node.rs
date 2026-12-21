//! World node types

use popgen_core::NodeId;
use std::collections::HashMap;

/// Type of world node
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NodeType {
    /// Residential home
    Home,
    /// Place of work
    Workplace,
    /// Retail shop
    Shop,
    /// Restaurant or cafe
    Restaurant,
    /// Public park
    Park,
    /// Hospital or clinic
    Hospital,
    /// Educational institution
    School,
    /// Transit stop (bus, train)
    Transit,
    /// Road/pathway node
    #[default]
    Road,
    /// Custom node type
    Custom(u32),
}

impl NodeType {
    /// Parse a node type from a string
    #[allow(clippy::should_implement_trait)] // a name lookup returning Option
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "home" => Some(Self::Home),
            "workplace" | "work" => Some(Self::Workplace),
            "shop" | "store" => Some(Self::Shop),
            "restaurant" | "cafe" => Some(Self::Restaurant),
            "park" => Some(Self::Park),
            "hospital" | "clinic" => Some(Self::Hospital),
            "school" | "university" => Some(Self::School),
            "transit" | "station" | "stop" => Some(Self::Transit),
            "road" | "path" => Some(Self::Road),
            _ => None,
        }
    }

    /// Convert to string representation
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Workplace => "workplace",
            Self::Shop => "shop",
            Self::Restaurant => "restaurant",
            Self::Park => "park",
            Self::Hospital => "hospital",
            Self::School => "school",
            Self::Transit => "transit",
            Self::Road => "road",
            Self::Custom(_) => "custom",
        }
    }
}

/// A node in the world graph
#[derive(Debug, Clone)]
pub struct WorldNode {
    /// Unique identifier
    pub id: NodeId,

    /// Human-readable name
    pub name: String,

    /// Type of this node
    pub node_type: NodeType,

    /// Position in world coordinates (x, y)
    pub position: (f32, f32),

    /// Maximum number of agents that can be at this node
    pub capacity: Option<usize>,

    /// Additional properties
    pub properties: HashMap<String, String>,
}

impl WorldNode {
    /// Create a new world node
    pub fn new(
        id: NodeId,
        name: impl Into<String>,
        node_type: NodeType,
        position: (f32, f32),
    ) -> Self {
        Self {
            id,
            name: name.into(),
            node_type,
            position,
            capacity: None,
            properties: HashMap::new(),
        }
    }

    /// Create a road/path node
    pub fn road(id: NodeId, position: (f32, f32)) -> Self {
        Self::new(id, format!("Road_{}", id.0), NodeType::Road, position)
    }

    /// Set capacity
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = Some(capacity);
        self
    }

    /// Add a property
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }
}
