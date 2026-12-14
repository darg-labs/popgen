//! Road network generation

use super::config::RoadConfig;
use super::layout::RoadSegment;
use crate::{EdgeType, NodeType, World};
use popgen_core::NodeId;
use std::collections::HashMap;

/// Road network builder
pub struct RoadNetworkBuilder {
    config: RoadConfig,
}

impl RoadNetworkBuilder {
    /// Create a new road network builder
    pub fn new(config: RoadConfig) -> Self {
        Self { config }
    }

    /// Build road network from segments into the world
    ///
    /// Returns a map of position to NodeId for building placement
    pub fn build(
        &self,
        world: &mut World,
        segments: &[RoadSegment],
    ) -> HashMap<(i32, i32), NodeId> {
        let mut position_to_node: HashMap<(i32, i32), NodeId> = HashMap::new();

        for segment in segments {
            self.create_road_segment(world, segment, &mut position_to_node);
        }

        position_to_node
    }

    /// Create nodes along a road segment and connect them
    fn create_road_segment(
        &self,
        world: &mut World,
        segment: &RoadSegment,
        position_map: &mut HashMap<(i32, i32), NodeId>,
    ) {
        let dx = segment.end.0 - segment.start.0;
        let dy = segment.end.1 - segment.start.1;
        let length = (dx * dx + dy * dy).sqrt();

        if length < 0.1 {
            return;
        }

        let num_nodes = (length / self.config.node_spacing).ceil() as u32;
        let step_x = dx / (num_nodes as f32);
        let step_y = dy / (num_nodes as f32);

        let mut prev_node_id: Option<NodeId> = None;

        for i in 0..=num_nodes {
            let x = segment.start.0 + step_x * (i as f32);
            let y = segment.start.1 + step_y * (i as f32);

            // Quantize position for deduplication
            let grid_key = self.quantize_position((x, y));

            // Check if node already exists at this position
            let node_id = if let Some(&existing_id) = position_map.get(&grid_key) {
                existing_id
            } else {
                // Create new node
                let id = world.create_node(
                    format!("Road_{}_{}", grid_key.0, grid_key.1),
                    NodeType::Road,
                    (x, y),
                );
                position_map.insert(grid_key, id);
                id
            };

            // Connect to previous node
            if let Some(prev_id) = prev_node_id {
                if prev_id != node_id {
                    // Connect with appropriate edge type
                    let edge_type = if segment.is_major {
                        EdgeType::Drive
                    } else {
                        EdgeType::Walk
                    };
                    let _ = world.connect(prev_id, node_id, edge_type);
                }
            }

            prev_node_id = Some(node_id);
        }
    }

    /// Quantize a position to a grid cell for deduplication
    fn quantize_position(&self, pos: (f32, f32)) -> (i32, i32) {
        let scale = self.config.node_spacing / 2.0;
        (
            (pos.0 / scale).round() as i32,
            (pos.1 / scale).round() as i32,
        )
    }
}

/// Get all road nodes from a world
pub fn get_road_nodes(world: &World) -> Vec<NodeId> {
    world.nodes_by_type(NodeType::Road).to_vec()
}

/// Find the nearest road node to a position
pub fn find_nearest_road(world: &World, position: (f32, f32), max_distance: f32) -> Option<NodeId> {
    let nearby = world.nearby_position(position, max_distance);

    nearby
        .into_iter()
        .filter(|&id| {
            world
                .get_node(id)
                .map(|n| n.node_type == NodeType::Road)
                .unwrap_or(false)
        })
        .min_by(|&a, &b| {
            let pos_a = world.get_node(a).map(|n| n.position).unwrap_or((0.0, 0.0));
            let pos_b = world.get_node(b).map(|n| n.position).unwrap_or((0.0, 0.0));

            let dist_a = (pos_a.0 - position.0).powi(2) + (pos_a.1 - position.1).powi(2);
            let dist_b = (pos_b.0 - position.0).powi(2) + (pos_b.1 - position.1).powi(2);

            dist_a.partial_cmp(&dist_b).unwrap()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::config::RoadConfig;

    #[test]
    fn test_road_network_builder() {
        let config = RoadConfig {
            major_spacing: 100.0,
            minor_spacing: 50.0,
            node_spacing: 25.0,
        };

        let builder = RoadNetworkBuilder::new(config);
        let mut world = World::new();

        let segments = vec![
            RoadSegment {
                start: (0.0, 0.0),
                end: (100.0, 0.0),
                is_major: true,
            },
            RoadSegment {
                start: (0.0, 0.0),
                end: (0.0, 100.0),
                is_major: false,
            },
        ];

        let position_map = builder.build(&mut world, &segments);

        // Should have created nodes
        assert!(world.node_count() > 0);
        assert!(!position_map.is_empty());

        // Should have created edges
        assert!(world.edge_count() > 0);
    }

    #[test]
    fn test_find_nearest_road() {
        let mut world = World::new();

        let road1 = world.create_node("Road1", NodeType::Road, (0.0, 0.0));
        let road2 = world.create_node("Road2", NodeType::Road, (100.0, 0.0));
        let _home = world.create_node("Home1", NodeType::Home, (50.0, 50.0));

        // Find nearest road to (10, 0) - should be road1
        let nearest = find_nearest_road(&world, (10.0, 0.0), 50.0);
        assert_eq!(nearest, Some(road1));

        // Find nearest road to (90, 0) - should be road2
        let nearest = find_nearest_road(&world, (90.0, 0.0), 50.0);
        assert_eq!(nearest, Some(road2));
    }
}
