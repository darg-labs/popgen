//! Pathfinding module - A* algorithm and path caching

mod astar;
mod cache;

pub use astar::{astar, euclidean_heuristic};
pub use cache::{CacheStats, PathCache};

use crate::graph::EdgeWeight;
use popgen_core::NodeId;

/// A segment of a path between two nodes
#[derive(Debug, Clone)]
pub struct PathSegment {
    /// Starting node
    pub from: NodeId,

    /// Ending node
    pub to: NodeId,

    /// Cost of this segment
    pub cost: f32,

    /// Travel time in seconds
    pub travel_time: f32,
}

impl PathSegment {
    /// Create a new path segment
    pub fn new(from: NodeId, to: NodeId, weight: &EdgeWeight) -> Self {
        Self {
            from,
            to,
            cost: weight.cost(),
            travel_time: weight.travel_time,
        }
    }
}

/// A complete path through the world
#[derive(Debug, Clone)]
pub struct WorldPath {
    /// Nodes in the path, in order
    pub nodes: Vec<NodeId>,

    /// Segments of the path
    pub segments: Vec<PathSegment>,

    /// Total cost of the path
    pub total_cost: f32,

    /// Total travel time in seconds
    pub total_time: f32,
}

impl WorldPath {
    /// Create a new path from nodes and segments
    pub fn new(nodes: Vec<NodeId>, segments: Vec<PathSegment>) -> Self {
        let total_cost = segments.iter().map(|s| s.cost).sum();
        let total_time = segments.iter().map(|s| s.travel_time).sum();

        Self {
            nodes,
            segments,
            total_cost,
            total_time,
        }
    }

    /// Create a direct path (no intermediate nodes)
    pub fn direct(from: NodeId, to: NodeId, cost: f32, travel_time: f32) -> Self {
        Self {
            nodes: vec![from, to],
            segments: vec![PathSegment {
                from,
                to,
                cost,
                travel_time,
            }],
            total_cost: cost,
            total_time: travel_time,
        }
    }

    /// Check if path is empty
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Get path length (number of nodes)
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Get the starting node
    pub fn start(&self) -> Option<NodeId> {
        self.nodes.first().copied()
    }

    /// Get the ending node
    pub fn end(&self) -> Option<NodeId> {
        self.nodes.last().copied()
    }
}
