//! PopGen World - Graph-based world model
//!
//! This crate provides the spatial/world model for PopGen:
//! - Graph-based world representation using petgraph
//! - A* pathfinding with LRU caching
//! - Location tracking for agents
//! - Spatial indexing for nearby queries
//!
//! # Example
//!
//! ```
//! use popgen_world::{World, WorldConfig, NodeType, EdgeType};
//! use popgen_core::NodeId;
//!
//! // Create a world
//! let mut world = World::new();
//!
//! // Add nodes
//! let home = world.create_node("Home", NodeType::Home, (0.0, 0.0));
//! let work = world.create_node("Work", NodeType::Workplace, (100.0, 0.0));
//!
//! // Connect them
//! world.connect(home, work, EdgeType::Walk).unwrap();
//!
//! // Find a path
//! let path = world.find_path(home, work).unwrap();
//! assert_eq!(path.nodes.len(), 2);
//! ```

#![warn(missing_docs)]

pub mod error;
pub mod generator;
pub mod graph;
pub mod location;
pub mod pathfinding;
mod query;
pub mod spatial;

// Re-exports
pub use error::{WorldError, WorldResult};
pub use graph::{EdgeType, EdgeWeight, NodeType, WorldGraph, WorldNode};
pub use location::LocationTracker;
pub use pathfinding::{astar, euclidean_heuristic, CacheStats, PathCache, PathSegment, WorldPath};
pub use spatial::SpatialIndex;

use popgen_core::{AgentId, NodeId};
use tracing::debug;

/// Configuration for a World
#[derive(Debug, Clone)]
pub struct WorldConfig {
    /// Size of spatial index cells
    pub cell_size: f32,
    /// Capacity of the path cache
    pub path_cache_capacity: usize,
    /// Maximum age for cached paths (in seconds)
    pub path_cache_max_age: u64,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            cell_size: 100.0,
            path_cache_capacity: 10000,
            path_cache_max_age: 300,
        }
    }
}

/// The main world struct - combines graph, pathfinding, location tracking, and spatial indexing
pub struct World {
    /// The world graph
    graph: WorldGraph,
    /// Path cache
    path_cache: PathCache,
    /// Agent location tracker
    locations: LocationTracker,
    /// Spatial index for nodes
    spatial: SpatialIndex,
    /// World bounds (min, max)
    bounds: ((f32, f32), (f32, f32)),
}

impl World {
    /// Create a new empty world
    pub fn new() -> Self {
        Self::with_config(WorldConfig::default())
    }

    /// Create a new world with configuration
    pub fn with_config(config: WorldConfig) -> Self {
        Self {
            graph: WorldGraph::new(),
            path_cache: PathCache::with_max_age(
                config.path_cache_capacity,
                config.path_cache_max_age,
            ),
            locations: LocationTracker::new(),
            spatial: SpatialIndex::new(config.cell_size),
            bounds: (
                (f32::INFINITY, f32::INFINITY),
                (f32::NEG_INFINITY, f32::NEG_INFINITY),
            ),
        }
    }

    // ==================== Graph Operations ====================

    /// Add a node to the world
    pub fn add_node(&mut self, node: WorldNode) -> NodeId {
        let id = node.id;
        let position = node.position;

        // Set capacity in location tracker if specified
        if let Some(capacity) = node.capacity {
            self.locations.set_capacity(id, capacity);
        }

        // Add to graph
        self.graph.add_node(node);

        // Add to spatial index
        self.spatial.insert(id, position);

        // Update bounds
        self.update_bounds(position);

        id
    }

    /// Create and add a new node
    pub fn create_node(
        &mut self,
        name: impl Into<String>,
        node_type: NodeType,
        position: (f32, f32),
    ) -> NodeId {
        let id = self.graph.create_node(name, node_type, position);

        // Add to spatial index
        self.spatial.insert(id, position);

        // Update bounds
        self.update_bounds(position);

        id
    }

    /// Add an edge between two nodes
    pub fn add_edge(&mut self, from: NodeId, to: NodeId, weight: EdgeWeight) -> WorldResult<()> {
        self.graph.add_edge(from, to, weight)?;
        // Invalidate cached paths that might be affected
        self.path_cache.invalidate(from);
        self.path_cache.invalidate(to);
        Ok(())
    }

    /// Add a bidirectional edge between two nodes
    pub fn add_edge_bidirectional(
        &mut self,
        a: NodeId,
        b: NodeId,
        weight: EdgeWeight,
    ) -> WorldResult<()> {
        self.graph.add_edge_bidirectional(a, b, weight)?;
        self.path_cache.invalidate(a);
        self.path_cache.invalidate(b);
        Ok(())
    }

    /// Connect two nodes with an edge (calculates weight from positions)
    pub fn connect(&mut self, from: NodeId, to: NodeId, edge_type: EdgeType) -> WorldResult<()> {
        let from_pos = self
            .graph
            .get_node(from)
            .ok_or(WorldError::NodeNotFound(from))?
            .position;
        let to_pos = self
            .graph
            .get_node(to)
            .ok_or(WorldError::NodeNotFound(to))?
            .position;

        let weight = EdgeWeight::between_positions(from_pos, to_pos, edge_type);
        self.add_edge_bidirectional(from, to, weight)
    }

    /// Get a node by ID
    pub fn get_node(&self, id: NodeId) -> Option<&WorldNode> {
        self.graph.get_node(id)
    }

    /// Check if a node exists
    pub fn node_exists(&self, id: NodeId) -> bool {
        self.graph.contains(id)
    }

    /// Get all nodes of a specific type
    pub fn nodes_by_type(&self, node_type: NodeType) -> &[NodeId] {
        self.graph.nodes_by_type(node_type)
    }

    /// Get connections from a node
    pub fn get_connections(&self, id: NodeId) -> Vec<(NodeId, EdgeWeight)> {
        self.graph.get_connections(id)
    }

    /// Number of nodes in the world
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Number of edges in the world
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    // ==================== Pathfinding ====================

    /// Find a path between two nodes
    pub fn find_path(&self, from: NodeId, to: NodeId) -> WorldResult<WorldPath> {
        // Check cache first
        if let Some(cached) = self.path_cache.get(from, to) {
            debug!(from = ?from, to = ?to, "Path cache hit");
            return Ok(cached);
        }

        // Compute path
        let path = astar(&self.graph, from, to, euclidean_heuristic)?;

        // Cache result
        self.path_cache.insert(from, to, path.clone());

        debug!(
            from = ?from,
            to = ?to,
            nodes = path.nodes.len(),
            cost = path.total_cost,
            "Path computed"
        );

        Ok(path)
    }

    /// Get path cache statistics
    pub fn path_cache_stats(&self) -> CacheStats {
        self.path_cache.stats()
    }

    /// Clear the path cache
    pub fn clear_path_cache(&self) {
        self.path_cache.clear();
    }

    // ==================== Location Tracking ====================

    /// Place an agent at a node
    pub fn place_agent(&self, agent: AgentId, node: NodeId) -> WorldResult<()> {
        if !self.graph.contains(node) {
            return Err(WorldError::NodeNotFound(node));
        }
        self.locations.place_agent(agent, node)
    }

    /// Move an agent to a new node
    pub fn move_agent(&self, agent: AgentId, to: NodeId) -> WorldResult<()> {
        if !self.graph.contains(to) {
            return Err(WorldError::NodeNotFound(to));
        }
        self.locations.move_agent(agent, to)
    }

    /// Remove an agent from tracking
    pub fn remove_agent(&self, agent: AgentId) {
        self.locations.remove_agent(agent);
    }

    /// Get all agents at a node
    pub fn agents_at(&self, node: NodeId) -> Vec<AgentId> {
        self.locations.agents_at(node)
    }

    /// Get an agent's current location
    pub fn agent_location(&self, agent: AgentId) -> Option<NodeId> {
        self.locations.agent_location(agent)
    }

    /// Get the occupancy of a node
    pub fn occupancy(&self, node: NodeId) -> usize {
        self.locations.occupancy(node)
    }

    /// Check if a node is at capacity
    pub fn is_node_full(&self, node: NodeId) -> bool {
        self.locations.is_full(node)
    }

    // ==================== Spatial Queries ====================

    /// Find nodes near a position
    pub fn nearby_position(&self, position: (f32, f32), radius: f32) -> Vec<NodeId> {
        self.spatial.nearby(position, radius)
    }

    /// Find nodes near another node
    pub fn nearby_nodes(&self, from: NodeId, max_distance: f32) -> Vec<NodeId> {
        if let Some(node) = self.graph.get_node(from) {
            self.spatial
                .nearby(node.position, max_distance)
                .into_iter()
                .filter(|&id| id != from) // Exclude the source node
                .collect()
        } else {
            vec![]
        }
    }

    /// Find nodes within bounds
    pub fn nodes_in_bounds(&self, min: (f32, f32), max: (f32, f32)) -> Vec<NodeId> {
        self.spatial.in_bounds(min, max)
    }

    /// Get the world bounds
    pub fn world_bounds(&self) -> ((f32, f32), (f32, f32)) {
        self.bounds
    }

    // ==================== Internal ====================

    /// Update world bounds with a new position
    fn update_bounds(&mut self, position: (f32, f32)) {
        self.bounds.0 .0 = self.bounds.0 .0.min(position.0);
        self.bounds.0 .1 = self.bounds.0 .1.min(position.1);
        self.bounds.1 .0 = self.bounds.1 .0.max(position.0);
        self.bounds.1 .1 = self.bounds.1 .1.max(position.1);
    }

    /// Get reference to the underlying graph (for advanced queries)
    pub fn graph(&self) -> &WorldGraph {
        &self.graph
    }

    /// Get reference to the location tracker
    pub fn locations(&self) -> &LocationTracker {
        &self.locations
    }

    /// Get reference to the spatial index
    pub fn spatial(&self) -> &SpatialIndex {
        &self.spatial
    }

    // ==================== World Generation ====================

    /// Generate a simple grid world
    ///
    /// Creates a grid of nodes connected to their neighbors.
    pub fn generate_grid(width: u32, height: u32, cell_size: f32) -> Self {
        let config = WorldConfig {
            cell_size,
            ..Default::default()
        };
        let mut world = Self::with_config(config);

        // Create nodes
        for y in 0..height {
            for x in 0..width {
                let id = NodeId((y * width + x) as u64);
                let position = (x as f32 * cell_size, y as f32 * cell_size);
                let node =
                    WorldNode::new(id, format!("Grid_{}_{}", x, y), NodeType::Road, position);
                world.add_node(node);
            }
        }

        // Create edges
        for y in 0..height {
            for x in 0..width {
                let id = NodeId((y * width + x) as u64);

                // Connect to right neighbor
                if x + 1 < width {
                    let right = NodeId((y * width + x + 1) as u64);
                    world.connect(id, right, EdgeType::Walk).ok();
                }

                // Connect to bottom neighbor
                if y + 1 < height {
                    let bottom = NodeId(((y + 1) * width + x) as u64);
                    world.connect(id, bottom, EdgeType::Walk).ok();
                }
            }
        }

        debug!(
            width,
            height,
            nodes = world.node_count(),
            edges = world.edge_count(),
            "Generated grid world"
        );

        world
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_world() {
        let world = World::new();
        assert_eq!(world.node_count(), 0);
    }

    #[test]
    fn test_add_nodes_and_connect() {
        let mut world = World::new();

        let home = world.create_node("Home", NodeType::Home, (0.0, 0.0));
        let work = world.create_node("Work", NodeType::Workplace, (100.0, 0.0));

        world.connect(home, work, EdgeType::Walk).unwrap();

        assert_eq!(world.node_count(), 2);
        assert_eq!(world.edge_count(), 2); // Bidirectional
    }

    #[test]
    fn test_pathfinding() {
        let mut world = World::new();

        let a = world.create_node("A", NodeType::Road, (0.0, 0.0));
        let b = world.create_node("B", NodeType::Road, (100.0, 0.0));
        let c = world.create_node("C", NodeType::Road, (200.0, 0.0));

        world.connect(a, b, EdgeType::Walk).unwrap();
        world.connect(b, c, EdgeType::Walk).unwrap();

        let path = world.find_path(a, c).unwrap();
        assert_eq!(path.nodes.len(), 3);
        assert_eq!(path.nodes[0], a);
        assert_eq!(path.nodes[2], c);
    }

    #[test]
    fn test_path_caching() {
        let mut world = World::new();

        let a = world.create_node("A", NodeType::Road, (0.0, 0.0));
        let b = world.create_node("B", NodeType::Road, (100.0, 0.0));
        world.connect(a, b, EdgeType::Walk).unwrap();

        // First call - cache miss
        world.find_path(a, b).unwrap();
        let stats1 = world.path_cache_stats();
        assert_eq!(stats1.misses, 1);

        // Second call - cache hit
        world.find_path(a, b).unwrap();
        let stats2 = world.path_cache_stats();
        assert_eq!(stats2.hits, 1);
    }

    #[test]
    fn test_location_tracking() {
        let mut world = World::new();
        let node = world.create_node("Place", NodeType::Home, (0.0, 0.0));
        let agent = AgentId(uuid::Uuid::new_v4());

        world.place_agent(agent, node).unwrap();

        assert_eq!(world.agent_location(agent), Some(node));
        assert_eq!(world.agents_at(node), vec![agent]);
    }

    #[test]
    fn test_nearby_nodes() {
        let mut world = World::new();

        let a = world.create_node("A", NodeType::Road, (0.0, 0.0));
        let b = world.create_node("B", NodeType::Road, (50.0, 0.0));
        let c = world.create_node("C", NodeType::Road, (200.0, 0.0));

        let nearby = world.nearby_nodes(a, 100.0);
        assert!(nearby.contains(&b));
        assert!(!nearby.contains(&c));
    }

    #[test]
    fn test_generate_grid() {
        let world = World::generate_grid(5, 5, 100.0);

        assert_eq!(world.node_count(), 25);
        // Each interior node has 4 edges, border nodes have fewer
        // Total: (3*3*4 + 4*3*3 + 4*2) / 2 * 2 = (36 + 36 + 8) = 80 edges
        // Actually: 5*4 + 5*4 = 40 edges * 2 (bidirectional) = 80
        assert_eq!(world.edge_count(), 80);

        // Should be able to path from corner to corner
        let path = world.find_path(NodeId(0), NodeId(24)).unwrap();
        assert!(!path.is_empty());
    }

    #[test]
    fn test_world_bounds() {
        let mut world = World::new();

        world.create_node("A", NodeType::Road, (10.0, 20.0));
        world.create_node("B", NodeType::Road, (100.0, 200.0));
        world.create_node("C", NodeType::Road, (-50.0, 50.0));

        let (min, max) = world.world_bounds();
        assert_eq!(min, (-50.0, 20.0));
        assert_eq!(max, (100.0, 200.0));
    }
}
