//! World query trait for spatial and pathfinding queries

use async_trait::async_trait;
use popgen_core::{AgentId, NodeId};
use std::sync::Arc;
use thiserror::Error;

/// World query errors
#[derive(Debug, Error)]
pub enum WorldError {
    /// The node does not exist
    #[error("Node not found: {0:?}")]
    NodeNotFound(NodeId),

    /// No path connects the two nodes
    #[error("No path found from {from:?} to {to:?}")]
    NoPath {
        /// Start node
        from: NodeId,
        /// Destination node
        to: NodeId,
    },

    /// No world is loaded
    #[error("World not loaded")]
    NotLoaded,

    /// The query failed
    #[error("Query failed: {0}")]
    QueryFailed(String),
}

/// Information about a world node
#[derive(Debug, Clone)]
pub struct NodeInfo {
    /// Node ID
    pub id: NodeId,

    /// Node name
    pub name: String,

    /// Node type (e.g., "home", "workplace", "park")
    pub node_type: String,

    /// World position (x, y)
    pub position: (f32, f32),

    /// Capacity (max agents)
    pub capacity: Option<usize>,

    /// Current occupancy
    pub current_occupancy: usize,

    /// Connected nodes
    pub connections: Vec<NodeId>,

    /// Additional properties
    pub properties: std::collections::HashMap<String, String>,
}

/// Path segment between nodes
#[derive(Debug, Clone)]
pub struct PathSegment {
    /// From node
    pub from: NodeId,

    /// To node
    pub to: NodeId,

    /// Distance/cost
    pub cost: f32,

    /// Estimated travel time (seconds)
    pub travel_time: f32,
}

/// A complete path through the world
#[derive(Debug, Clone)]
pub struct WorldPath {
    /// Path nodes in order
    pub nodes: Vec<NodeId>,

    /// Path segments
    pub segments: Vec<PathSegment>,

    /// Total cost
    pub total_cost: f32,

    /// Total travel time (seconds)
    pub total_time: f32,
}

/// Trait for world/spatial queries
#[async_trait]
pub trait WorldQuery: Send + Sync {
    /// Get information about a node
    async fn get_node(&self, id: NodeId) -> Result<NodeInfo, WorldError>;

    /// Find path between two nodes
    async fn find_path(&self, from: NodeId, to: NodeId) -> Result<WorldPath, WorldError>;

    /// Get agents at a location
    async fn agents_at(&self, location: NodeId) -> Result<Vec<AgentId>, WorldError>;

    /// Get nearby nodes within distance
    async fn nearby_nodes(
        &self,
        from: NodeId,
        max_distance: f32,
    ) -> Result<Vec<NodeId>, WorldError>;

    /// Get nodes of a specific type
    async fn nodes_by_type(&self, node_type: &str) -> Result<Vec<NodeId>, WorldError>;

    /// Get world bounds
    async fn world_bounds(&self) -> Result<((f32, f32), (f32, f32)), WorldError>;

    /// Check if node exists
    async fn node_exists(&self, id: NodeId) -> bool;
}

/// No-op world query (for testing without world data)
pub struct NoOpWorldQuery {
    /// Whether world is "loaded"
    loaded: bool,
}

impl NoOpWorldQuery {
    /// Create a no-op world query that reports a loaded world
    pub fn new() -> Self {
        Self { loaded: true }
    }

    /// Create a no-op world query that reports no world loaded
    pub fn unloaded() -> Self {
        Self { loaded: false }
    }
}

impl Default for NoOpWorldQuery {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl WorldQuery for NoOpWorldQuery {
    async fn get_node(&self, id: NodeId) -> Result<NodeInfo, WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        // Return a placeholder node
        Ok(NodeInfo {
            id,
            name: format!("Node {}", id.0),
            node_type: "generic".to_string(),
            position: (id.0 as f32 * 10.0, id.0 as f32 * 10.0),
            capacity: Some(10),
            current_occupancy: 0,
            connections: vec![],
            properties: std::collections::HashMap::new(),
        })
    }

    async fn find_path(&self, from: NodeId, to: NodeId) -> Result<WorldPath, WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        // Direct path (no real pathfinding)
        Ok(WorldPath {
            nodes: vec![from, to],
            segments: vec![PathSegment {
                from,
                to,
                cost: 1.0,
                travel_time: 60.0,
            }],
            total_cost: 1.0,
            total_time: 60.0,
        })
    }

    async fn agents_at(&self, _location: NodeId) -> Result<Vec<AgentId>, WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        Ok(vec![])
    }

    async fn nearby_nodes(
        &self,
        from: NodeId,
        _max_distance: f32,
    ) -> Result<Vec<NodeId>, WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        // Return adjacent nodes
        Ok(vec![NodeId(from.0.saturating_sub(1)), NodeId(from.0 + 1)])
    }

    async fn nodes_by_type(&self, _node_type: &str) -> Result<Vec<NodeId>, WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        Ok(vec![])
    }

    async fn world_bounds(&self) -> Result<((f32, f32), (f32, f32)), WorldError> {
        if !self.loaded {
            return Err(WorldError::NotLoaded);
        }

        Ok(((0.0, 0.0), (1000.0, 1000.0)))
    }

    async fn node_exists(&self, _id: NodeId) -> bool {
        self.loaded
    }
}

/// Shared world query handle
pub type SharedWorldQuery = Arc<dyn WorldQuery>;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_noop_world_query() {
        let world = NoOpWorldQuery::new();

        let node = world.get_node(NodeId(1)).await.unwrap();
        assert_eq!(node.id, NodeId(1));
        assert_eq!(node.name, "Node 1");
    }

    #[tokio::test]
    async fn test_noop_find_path() {
        let world = NoOpWorldQuery::new();

        let path = world.find_path(NodeId(1), NodeId(5)).await.unwrap();
        assert_eq!(path.nodes.len(), 2);
        assert_eq!(path.nodes[0], NodeId(1));
        assert_eq!(path.nodes[1], NodeId(5));
    }

    #[tokio::test]
    async fn test_unloaded_world() {
        let world = NoOpWorldQuery::unloaded();

        let result = world.get_node(NodeId(1)).await;
        assert!(matches!(result, Err(WorldError::NotLoaded)));
    }
}
