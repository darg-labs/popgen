//! Location tracker - tracks which agents are at which nodes

use crate::error::{WorldError, WorldResult};
use dashmap::DashMap;
use popgen_core::{AgentId, NodeId};
use std::collections::HashSet;
use std::sync::Arc;

/// Tracks agent locations in the world
pub struct LocationTracker {
    /// Map from agent ID to their current node
    agent_locations: DashMap<AgentId, NodeId>,

    /// Map from node ID to set of agents at that node
    node_occupants: DashMap<NodeId, HashSet<AgentId>>,

    /// Node capacity limits (None means unlimited)
    node_capacities: Arc<DashMap<NodeId, usize>>,
}

impl LocationTracker {
    /// Create a new location tracker
    pub fn new() -> Self {
        Self {
            agent_locations: DashMap::new(),
            node_occupants: DashMap::new(),
            node_capacities: Arc::new(DashMap::new()),
        }
    }

    /// Set the capacity for a node
    pub fn set_capacity(&self, node: NodeId, capacity: usize) {
        self.node_capacities.insert(node, capacity);
    }

    /// Get the capacity for a node (None means unlimited)
    pub fn get_capacity(&self, node: NodeId) -> Option<usize> {
        self.node_capacities.get(&node).map(|c| *c)
    }

    /// Place an agent at a node
    ///
    /// Returns an error if the node is at capacity.
    pub fn place_agent(&self, agent: AgentId, node: NodeId) -> WorldResult<()> {
        // Check capacity
        if let Some(capacity) = self.node_capacities.get(&node) {
            let current = self.occupancy(node);
            if current >= *capacity {
                return Err(WorldError::NodeAtCapacity(node));
            }
        }

        // Remove from old location if any
        if let Some((_, old_node)) = self.agent_locations.remove(&agent) {
            if let Some(mut occupants) = self.node_occupants.get_mut(&old_node) {
                occupants.remove(&agent);
            }
        }

        // Add to new location
        self.agent_locations.insert(agent, node);
        self.node_occupants
            .entry(node)
            .or_default()
            .insert(agent);

        Ok(())
    }

    /// Move an agent to a new node
    ///
    /// Returns an error if the agent is not at any location or the destination is at capacity.
    pub fn move_agent(&self, agent: AgentId, to: NodeId) -> WorldResult<()> {
        // Verify agent exists
        if !self.agent_locations.contains_key(&agent) {
            return Err(WorldError::AgentNotFound(agent));
        }

        // Use place_agent which handles capacity checking and location updates
        self.place_agent(agent, to)
    }

    /// Remove an agent from tracking
    pub fn remove_agent(&self, agent: AgentId) {
        if let Some((_, node)) = self.agent_locations.remove(&agent) {
            if let Some(mut occupants) = self.node_occupants.get_mut(&node) {
                occupants.remove(&agent);
            }
        }
    }

    /// Get all agents at a node
    pub fn agents_at(&self, node: NodeId) -> Vec<AgentId> {
        self.node_occupants
            .get(&node)
            .map(|occupants| occupants.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Get the location of an agent
    pub fn agent_location(&self, agent: AgentId) -> Option<NodeId> {
        self.agent_locations.get(&agent).map(|node| *node)
    }

    /// Get the current occupancy of a node
    pub fn occupancy(&self, node: NodeId) -> usize {
        self.node_occupants
            .get(&node)
            .map(|occupants| occupants.len())
            .unwrap_or(0)
    }

    /// Check if a node is at capacity
    pub fn is_full(&self, node: NodeId) -> bool {
        if let Some(capacity) = self.node_capacities.get(&node) {
            self.occupancy(node) >= *capacity
        } else {
            false // Unlimited capacity
        }
    }

    /// Get the total number of tracked agents
    pub fn agent_count(&self) -> usize {
        self.agent_locations.len()
    }

    /// Get all tracked agents
    pub fn all_agents(&self) -> Vec<AgentId> {
        self.agent_locations.iter().map(|r| *r.key()).collect()
    }

    /// Check if an agent is being tracked
    pub fn contains_agent(&self, agent: AgentId) -> bool {
        self.agent_locations.contains_key(&agent)
    }

    /// Clear all tracked agents
    pub fn clear(&self) {
        self.agent_locations.clear();
        self.node_occupants.clear();
    }
}

impl Default for LocationTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn new_agent() -> AgentId {
        AgentId(Uuid::new_v4())
    }

    #[test]
    fn test_place_agent() {
        let tracker = LocationTracker::new();
        let agent = new_agent();

        tracker.place_agent(agent, NodeId(1)).unwrap();

        assert_eq!(tracker.agent_location(agent), Some(NodeId(1)));
        assert_eq!(tracker.agents_at(NodeId(1)), vec![agent]);
        assert_eq!(tracker.occupancy(NodeId(1)), 1);
    }

    #[test]
    fn test_move_agent() {
        let tracker = LocationTracker::new();
        let agent = new_agent();

        tracker.place_agent(agent, NodeId(1)).unwrap();
        tracker.move_agent(agent, NodeId(2)).unwrap();

        assert_eq!(tracker.agent_location(agent), Some(NodeId(2)));
        assert_eq!(tracker.occupancy(NodeId(1)), 0);
        assert_eq!(tracker.occupancy(NodeId(2)), 1);
    }

    #[test]
    fn test_remove_agent() {
        let tracker = LocationTracker::new();
        let agent = new_agent();

        tracker.place_agent(agent, NodeId(1)).unwrap();
        tracker.remove_agent(agent);

        assert_eq!(tracker.agent_location(agent), None);
        assert_eq!(tracker.occupancy(NodeId(1)), 0);
    }

    #[test]
    fn test_capacity_limit() {
        let tracker = LocationTracker::new();
        let agent1 = new_agent();
        let agent2 = new_agent();

        tracker.set_capacity(NodeId(1), 1);

        tracker.place_agent(agent1, NodeId(1)).unwrap();
        let result = tracker.place_agent(agent2, NodeId(1));

        assert!(matches!(result, Err(WorldError::NodeAtCapacity(_))));
        assert!(tracker.is_full(NodeId(1)));
    }

    #[test]
    fn test_multiple_agents() {
        let tracker = LocationTracker::new();
        let agent1 = new_agent();
        let agent2 = new_agent();
        let agent3 = new_agent();

        tracker.place_agent(agent1, NodeId(1)).unwrap();
        tracker.place_agent(agent2, NodeId(1)).unwrap();
        tracker.place_agent(agent3, NodeId(2)).unwrap();

        let at_node1 = tracker.agents_at(NodeId(1));
        assert_eq!(at_node1.len(), 2);
        assert!(at_node1.contains(&agent1));
        assert!(at_node1.contains(&agent2));

        assert_eq!(tracker.occupancy(NodeId(1)), 2);
        assert_eq!(tracker.occupancy(NodeId(2)), 1);
    }

    #[test]
    fn test_move_nonexistent_agent() {
        let tracker = LocationTracker::new();
        let agent = new_agent();

        let result = tracker.move_agent(agent, NodeId(1));
        assert!(matches!(result, Err(WorldError::AgentNotFound(_))));
    }
}
