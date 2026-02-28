//! World graph implementation using petgraph

use super::{EdgeWeight, NodeType, WorldNode};
use crate::error::{WorldError, WorldResult};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use popgen_core::NodeId;
use std::collections::HashMap;

/// Graph-based world representation
pub struct WorldGraph {
    /// The underlying directed graph
    graph: DiGraph<WorldNode, EdgeWeight>,

    /// Lookup from NodeId to petgraph NodeIndex
    node_lookup: HashMap<NodeId, NodeIndex>,

    /// Nodes organized by type for fast queries
    nodes_by_type: HashMap<NodeType, Vec<NodeId>>,

    /// Next node ID for auto-generation
    next_node_id: u64,
}

impl WorldGraph {
    /// Create a new empty world graph
    pub fn new() -> Self {
        Self {
            graph: DiGraph::new(),
            node_lookup: HashMap::new(),
            nodes_by_type: HashMap::new(),
            next_node_id: 0,
        }
    }

    /// Add a node to the graph
    pub fn add_node(&mut self, node: WorldNode) -> NodeId {
        let id = node.id;
        let node_type = node.node_type;

        // Add to petgraph
        let index = self.graph.add_node(node);

        // Update lookups
        self.node_lookup.insert(id, index);
        self.nodes_by_type
            .entry(node_type)
            .or_default()
            .push(id);

        // Track highest ID for auto-generation
        if id.0 >= self.next_node_id {
            self.next_node_id = id.0 + 1;
        }

        id
    }

    /// Create and add a new node, returning its ID
    pub fn create_node(
        &mut self,
        name: impl Into<String>,
        node_type: NodeType,
        position: (f32, f32),
    ) -> NodeId {
        let id = NodeId(self.next_node_id);
        let node = WorldNode::new(id, name, node_type, position);
        self.add_node(node)
    }

    /// Add a directed edge between two nodes
    pub fn add_edge(&mut self, from: NodeId, to: NodeId, weight: EdgeWeight) -> WorldResult<()> {
        let from_idx = self
            .node_lookup
            .get(&from)
            .ok_or(WorldError::NodeNotFound(from))?;
        let to_idx = self
            .node_lookup
            .get(&to)
            .ok_or(WorldError::NodeNotFound(to))?;

        self.graph.add_edge(*from_idx, *to_idx, weight);
        Ok(())
    }

    /// Add a bidirectional edge between two nodes
    pub fn add_edge_bidirectional(
        &mut self,
        a: NodeId,
        b: NodeId,
        weight: EdgeWeight,
    ) -> WorldResult<()> {
        self.add_edge(a, b, weight)?;
        self.add_edge(b, a, weight)?;
        Ok(())
    }

    /// Get a node by ID
    pub fn get_node(&self, id: NodeId) -> Option<&WorldNode> {
        self.node_lookup
            .get(&id)
            .and_then(|idx| self.graph.node_weight(*idx))
    }

    /// Get a mutable reference to a node
    pub fn get_node_mut(&mut self, id: NodeId) -> Option<&mut WorldNode> {
        self.node_lookup
            .get(&id)
            .and_then(|idx| self.graph.node_weight_mut(*idx))
    }

    /// Check if a node exists
    pub fn contains(&self, id: NodeId) -> bool {
        self.node_lookup.contains_key(&id)
    }

    /// Get connections from a node (outgoing edges)
    pub fn get_connections(&self, id: NodeId) -> Vec<(NodeId, EdgeWeight)> {
        let Some(&idx) = self.node_lookup.get(&id) else {
            return vec![];
        };

        self.graph
            .edges(idx)
            .filter_map(|edge| {
                let target_idx = edge.target();
                let target_node = self.graph.node_weight(target_idx)?;
                Some((target_node.id, *edge.weight()))
            })
            .collect()
    }

    /// Get incoming connections to a node
    pub fn get_incoming(&self, id: NodeId) -> Vec<(NodeId, EdgeWeight)> {
        let Some(&idx) = self.node_lookup.get(&id) else {
            return vec![];
        };

        self.graph
            .edges_directed(idx, petgraph::Direction::Incoming)
            .filter_map(|edge| {
                let source_idx = edge.source();
                let source_node = self.graph.node_weight(source_idx)?;
                Some((source_node.id, *edge.weight()))
            })
            .collect()
    }

    /// Get all nodes of a specific type
    pub fn nodes_by_type(&self, node_type: NodeType) -> &[NodeId] {
        self.nodes_by_type
            .get(&node_type)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Get all node IDs
    pub fn all_node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.node_lookup.keys().copied()
    }

    /// Get all nodes
    pub fn all_nodes(&self) -> impl Iterator<Item = &WorldNode> + '_ {
        self.graph.node_weights()
    }

    /// Number of nodes in the graph
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Number of edges in the graph
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// Get the petgraph NodeIndex for a NodeId
    pub(crate) fn get_index(&self, id: NodeId) -> Option<NodeIndex> {
        self.node_lookup.get(&id).copied()
    }

    /// Get the NodeId for a petgraph NodeIndex
    pub(crate) fn get_node_id(&self, idx: NodeIndex) -> Option<NodeId> {
        self.graph.node_weight(idx).map(|n| n.id)
    }

    /// Get a reference to the underlying graph (for pathfinding)
    pub(crate) fn inner(&self) -> &DiGraph<WorldNode, EdgeWeight> {
        &self.graph
    }
}

impl Default for WorldGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_node() {
        let mut graph = WorldGraph::new();
        let node = WorldNode::new(NodeId(1), "Test", NodeType::Home, (0.0, 0.0));
        let id = graph.add_node(node);

        assert_eq!(id, NodeId(1));
        assert!(graph.contains(NodeId(1)));
        assert_eq!(graph.node_count(), 1);
    }

    #[test]
    fn test_create_node() {
        let mut graph = WorldGraph::new();
        let id1 = graph.create_node("Node1", NodeType::Home, (0.0, 0.0));
        let id2 = graph.create_node("Node2", NodeType::Workplace, (10.0, 0.0));

        assert_eq!(id1, NodeId(0));
        assert_eq!(id2, NodeId(1));
        assert_eq!(graph.node_count(), 2);
    }

    #[test]
    fn test_add_edge() {
        let mut graph = WorldGraph::new();
        let id1 = graph.create_node("A", NodeType::Home, (0.0, 0.0));
        let id2 = graph.create_node("B", NodeType::Workplace, (100.0, 0.0));

        let weight = EdgeWeight::from_distance(100.0, super::super::EdgeType::Walk);
        graph.add_edge(id1, id2, weight).unwrap();

        let connections = graph.get_connections(id1);
        assert_eq!(connections.len(), 1);
        assert_eq!(connections[0].0, id2);
    }

    #[test]
    fn test_nodes_by_type() {
        let mut graph = WorldGraph::new();
        graph.create_node("Home1", NodeType::Home, (0.0, 0.0));
        graph.create_node("Home2", NodeType::Home, (10.0, 0.0));
        graph.create_node("Work", NodeType::Workplace, (20.0, 0.0));

        let homes = graph.nodes_by_type(NodeType::Home);
        assert_eq!(homes.len(), 2);

        let workplaces = graph.nodes_by_type(NodeType::Workplace);
        assert_eq!(workplaces.len(), 1);
    }
}
