//! World error types

use popgen_core::NodeId;
use thiserror::Error;

/// Errors that can occur in world operations
#[derive(Debug, Error)]
pub enum WorldError {
    /// Node not found in the graph
    #[error("Node not found: {0:?}")]
    NodeNotFound(NodeId),

    /// Edge not found between nodes
    #[error("Edge not found from {from:?} to {to:?}")]
    EdgeNotFound {
        /// Source node
        from: NodeId,
        /// Target node
        to: NodeId,
    },

    /// No path exists between nodes
    #[error("No path found from {from:?} to {to:?}")]
    NoPath {
        /// Start node
        from: NodeId,
        /// Destination node
        to: NodeId,
    },

    /// Node is at capacity
    #[error("Node {0:?} is at capacity")]
    NodeAtCapacity(NodeId),

    /// Agent not found at any location
    #[error("Agent {0:?} not found at any location")]
    AgentNotFound(popgen_core::AgentId),

    /// Invalid node type string
    #[error("Invalid node type: {0}")]
    InvalidNodeType(String),

    /// World not initialized
    #[error("World not initialized")]
    NotInitialized,

    /// Generic query error
    #[error("Query failed: {0}")]
    QueryFailed(String),
}

/// Result type for world operations
pub type WorldResult<T> = Result<T, WorldError>;
