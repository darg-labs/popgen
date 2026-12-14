//! Viewport subscription management

use crate::state::{ClientId, SpatialAgent};
use crate::websocket::protocol::{AgentBrief, AgentDelta, ViewportBounds};
use rstar::{RTree, AABB};
use std::collections::HashMap;

/// Level of detail based on zoom level
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodLevel {
    /// Far zoom: position only, clustered
    Far,
    /// Medium zoom: position + state icon
    Medium,
    /// Close zoom: full details
    Close,
}

impl LodLevel {
    /// Level of detail for a client zoom factor: `Close` above 2.0,
    /// `Medium` above 0.5, otherwise `Far`.
    pub fn from_zoom(zoom: f32) -> Self {
        if zoom > 2.0 {
            LodLevel::Close
        } else if zoom > 0.5 {
            LodLevel::Medium
        } else {
            LodLevel::Far
        }
    }
}

/// Manages viewport subscriptions for a client
pub struct ViewportSubscription {
    /// The subscribing client.
    pub client_id: ClientId,
    /// The client's visible area.
    pub bounds: ViewportBounds,
    /// Level of detail derived from the client's zoom.
    pub lod: LodLevel,
    /// Last sent state for delta computation
    pub last_sent: HashMap<String, AgentBrief>,
    /// Agents that have entered the viewport since last update
    pub entered: Vec<String>,
    /// Agents that have exited the viewport since last update
    pub exited: Vec<String>,
}

impl ViewportSubscription {
    /// Create a subscription with no agents sent yet.
    pub fn new(client_id: ClientId, bounds: ViewportBounds) -> Self {
        let lod = LodLevel::from_zoom(bounds.zoom);
        Self {
            client_id,
            bounds,
            lod,
            last_sent: HashMap::new(),
            entered: Vec::new(),
            exited: Vec::new(),
        }
    }

    /// Update viewport bounds
    pub fn update_bounds(&mut self, bounds: ViewportBounds) {
        self.lod = LodLevel::from_zoom(bounds.zoom);
        self.bounds = bounds;
    }

    /// Get AABB envelope for spatial query
    pub fn envelope(&self) -> AABB<[f32; 2]> {
        // Add some padding for smooth scrolling
        let padding = 100.0;
        AABB::from_corners(
            [self.bounds.x - padding, self.bounds.y - padding],
            [
                self.bounds.x + self.bounds.width + padding,
                self.bounds.y + self.bounds.height + padding,
            ],
        )
    }

    /// Query agents in viewport from spatial index
    pub fn query_agents(&self, tree: &RTree<SpatialAgent>) -> Vec<SpatialAgent> {
        tree.locate_in_envelope(self.envelope()).cloned().collect()
    }

    /// Compute updates for this viewport
    /// Returns (full_updates, deltas, entered, exited)
    pub fn compute_updates(
        &mut self,
        current_agents: Vec<SpatialAgent>,
    ) -> (Vec<AgentBrief>, Vec<AgentDelta>) {
        let mut full_updates = Vec::new();
        let mut deltas = Vec::new();
        let mut current_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

        for agent in current_agents {
            let id = agent.id.0.to_string();
            current_ids.insert(id.clone());

            let brief = AgentBrief {
                id: id.clone(),
                x: agent.x,
                y: agent.y,
                state: agent.state as u8,
                direction: agent.direction,
            };

            if let Some(old) = self.last_sent.get(&id) {
                // Existing agent - compute delta
                if let Some(delta) = AgentDelta::compute(id.clone(), old, &brief) {
                    deltas.push(delta);
                    self.last_sent.insert(id, brief);
                }
            } else {
                // New agent entering viewport
                self.entered.push(id.clone());
                full_updates.push(brief.clone());
                self.last_sent.insert(id, brief);
            }
        }

        // Find exited agents
        let exited: Vec<String> = self
            .last_sent
            .keys()
            .filter(|id| !current_ids.contains(*id))
            .cloned()
            .collect();

        for id in &exited {
            self.last_sent.remove(id);
            self.exited.push(id.clone());
        }

        (full_updates, deltas)
    }

    /// Clear tracking state (e.g., on reconnect)
    pub fn reset(&mut self) {
        self.last_sent.clear();
        self.entered.clear();
        self.exited.clear();
    }
}

/// Manages all viewport subscriptions
pub struct ViewportManager {
    subscriptions: HashMap<ClientId, ViewportSubscription>,
}

impl ViewportManager {
    /// Create an empty manager.
    pub fn new() -> Self {
        Self {
            subscriptions: HashMap::new(),
        }
    }

    /// Add or update a viewport subscription
    pub fn subscribe(&mut self, client_id: ClientId, bounds: ViewportBounds) {
        if let Some(sub) = self.subscriptions.get_mut(&client_id) {
            sub.update_bounds(bounds);
        } else {
            self.subscriptions
                .insert(client_id, ViewportSubscription::new(client_id, bounds));
        }
    }

    /// Remove a viewport subscription
    pub fn unsubscribe(&mut self, client_id: &ClientId) {
        self.subscriptions.remove(client_id);
    }

    /// Get subscription for a client
    pub fn get(&self, client_id: &ClientId) -> Option<&ViewportSubscription> {
        self.subscriptions.get(client_id)
    }

    /// Get mutable subscription for a client
    pub fn get_mut(&mut self, client_id: &ClientId) -> Option<&mut ViewportSubscription> {
        self.subscriptions.get_mut(client_id)
    }

    /// Get all subscriptions
    pub fn all(&self) -> impl Iterator<Item = &ViewportSubscription> {
        self.subscriptions.values()
    }

    /// Get all mutable subscriptions
    pub fn all_mut(&mut self) -> impl Iterator<Item = &mut ViewportSubscription> {
        self.subscriptions.values_mut()
    }
}

impl Default for ViewportManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lod_levels() {
        assert_eq!(LodLevel::from_zoom(0.3), LodLevel::Far);
        assert_eq!(LodLevel::from_zoom(1.0), LodLevel::Medium);
        assert_eq!(LodLevel::from_zoom(3.0), LodLevel::Close);
    }

    #[test]
    fn test_delta_computation() {
        let old = AgentBrief {
            id: "test".to_string(),
            x: 10.0,
            y: 20.0,
            state: 0,
            direction: 2,
        };

        let new = AgentBrief {
            id: "test".to_string(),
            x: 15.0,
            y: 20.0,
            state: 1,
            direction: 2,
        };

        let delta = AgentDelta::compute("test".to_string(), &old, &new).unwrap();
        assert_eq!(delta.x, Some(15.0));
        assert_eq!(delta.y, None);
        assert_eq!(delta.state, Some(1));
        assert_eq!(delta.direction, None);
    }
}
