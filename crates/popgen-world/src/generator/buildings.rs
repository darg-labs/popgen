//! Building placement for world generation

use super::config::BuildingConfig;
use super::roads::find_nearest_road;
use crate::{EdgeType, NodeType, World};
use popgen_core::NodeId;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;

/// Building placement result
#[derive(Debug, Clone)]
pub struct PlacedBuilding {
    /// Node ID of the building
    pub node_id: NodeId,
    /// Type of building
    pub node_type: NodeType,
    /// Position
    pub position: (f32, f32),
    /// Capacity (for homes, workplaces, etc.)
    pub capacity: Option<usize>,
}

/// Building placer
pub struct BuildingPlacer {
    config: BuildingConfig,
    world_size: (f32, f32),
}

impl BuildingPlacer {
    /// Create a new building placer
    pub fn new(config: BuildingConfig, world_size: (f32, f32)) -> Self {
        Self { config, world_size }
    }

    /// Place buildings in the world
    ///
    /// Buildings are placed near roads and connected to them.
    pub fn place(&self, world: &mut World, rng: &mut StdRng) -> Vec<PlacedBuilding> {
        let mut placed = Vec::new();

        // Place each type of building
        placed.extend(self.place_type(world, NodeType::Home, self.config.homes, 4, rng));
        placed.extend(self.place_type(world, NodeType::Workplace, self.config.workplaces, 50, rng));
        placed.extend(self.place_type(world, NodeType::Shop, self.config.shops, 30, rng));
        placed.extend(self.place_type(
            world,
            NodeType::Restaurant,
            self.config.restaurants,
            20,
            rng,
        ));
        placed.extend(self.place_type(world, NodeType::Park, self.config.parks, 100, rng));
        placed.extend(self.place_type(world, NodeType::School, self.config.schools, 200, rng));
        placed.extend(self.place_type(world, NodeType::Hospital, self.config.hospitals, 100, rng));
        placed.extend(self.place_type(
            world,
            NodeType::Transit,
            self.config.transit_stops,
            50,
            rng,
        ));

        placed
    }

    /// Place a specific type of building
    fn place_type(
        &self,
        world: &mut World,
        node_type: NodeType,
        count: u32,
        base_capacity: usize,
        rng: &mut StdRng,
    ) -> Vec<PlacedBuilding> {
        let mut placed = Vec::new();

        // Get all road nodes for placement near roads
        let road_nodes: Vec<NodeId> = world.nodes_by_type(NodeType::Road).to_vec();

        if road_nodes.is_empty() {
            // Fallback: place buildings at random positions
            for i in 0..count {
                let pos = self.random_position(rng);
                let building = self.create_building(world, node_type, pos, i, base_capacity, rng);
                placed.push(building);
            }
        } else {
            // Place buildings near roads
            for i in 0..count {
                // Pick a random road node
                let road_node = road_nodes.choose(rng).unwrap();
                let road_pos = world
                    .get_node(*road_node)
                    .map(|n| n.position)
                    .unwrap_or((0.0, 0.0));

                // Offset from road
                let offset_dist = rng.gen_range(20.0..50.0);
                let offset_angle = rng.gen_range(0.0..std::f32::consts::TAU);
                let pos = (
                    (road_pos.0 + offset_dist * offset_angle.cos()).clamp(0.0, self.world_size.0),
                    (road_pos.1 + offset_dist * offset_angle.sin()).clamp(0.0, self.world_size.1),
                );

                let building = self.create_building(world, node_type, pos, i, base_capacity, rng);

                // Connect to nearest road
                if let Some(nearest_road) = find_nearest_road(world, pos, 100.0) {
                    let _ = world.connect(building.node_id, nearest_road, EdgeType::Walk);
                }

                placed.push(building);
            }
        }

        placed
    }

    /// Create a single building
    fn create_building(
        &self,
        world: &mut World,
        node_type: NodeType,
        pos: (f32, f32),
        index: u32,
        base_capacity: usize,
        rng: &mut StdRng,
    ) -> PlacedBuilding {
        let name = format!("{}_{}", node_type.as_str(), index);
        let capacity = self.calculate_capacity(node_type, base_capacity, rng);

        let node_id = world.create_node(&name, node_type, pos);

        // Set capacity via the node if needed
        // Note: The World struct handles capacity through LocationTracker

        PlacedBuilding {
            node_id,
            node_type,
            position: pos,
            capacity: Some(capacity),
        }
    }

    /// Calculate capacity based on building type
    fn calculate_capacity(&self, node_type: NodeType, base: usize, rng: &mut StdRng) -> usize {
        let variance = match node_type {
            NodeType::Home => 0.5,       // 2-6 people per home
            NodeType::Workplace => 0.8,  // 10-90 workers
            NodeType::Shop => 0.6,       // 12-48 customers
            NodeType::Restaurant => 0.5, // 10-30 diners
            NodeType::Park => 0.9,       // 10-190 visitors
            NodeType::School => 0.7,     // 60-340 students
            NodeType::Hospital => 0.5,   // 50-150 patients
            NodeType::Transit => 0.4,    // 30-70 people
            _ => 0.3,
        };

        let min = (base as f32 * (1.0 - variance)) as usize;
        let max = (base as f32 * (1.0 + variance)) as usize;
        rng.gen_range(min.max(1)..=max)
    }

    /// Generate a random position within world bounds
    fn random_position(&self, rng: &mut StdRng) -> (f32, f32) {
        (
            rng.gen_range(0.0..self.world_size.0),
            rng.gen_range(0.0..self.world_size.1),
        )
    }
}

/// Get buildings by type from a world
pub fn get_buildings_by_type(world: &World, node_type: NodeType) -> Vec<NodeId> {
    world.nodes_by_type(node_type).to_vec()
}

/// Get all non-road nodes (buildings)
pub fn get_all_buildings(world: &World) -> Vec<NodeId> {
    let mut buildings = Vec::new();

    for node_type in [
        NodeType::Home,
        NodeType::Workplace,
        NodeType::Shop,
        NodeType::Restaurant,
        NodeType::Park,
        NodeType::School,
        NodeType::Hospital,
        NodeType::Transit,
    ] {
        buildings.extend(world.nodes_by_type(node_type).iter().copied());
    }

    buildings
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_building_placer() {
        let config = BuildingConfig {
            homes: 5,
            workplaces: 2,
            shops: 1,
            restaurants: 1,
            parks: 1,
            schools: 1,
            hospitals: 1,
            transit_stops: 1,
        };

        let placer = BuildingPlacer::new(config.clone(), (500.0, 500.0));
        let mut world = World::new();
        let mut rng = StdRng::seed_from_u64(42);

        // First add some roads
        for i in 0..5 {
            world.create_node(
                format!("Road_{}", i),
                NodeType::Road,
                (i as f32 * 100.0, 250.0),
            );
        }

        let placed = placer.place(&mut world, &mut rng);

        // Should have placed all buildings
        assert_eq!(placed.len() as u32, config.total());

        // Check that homes were placed
        let homes: Vec<_> = placed
            .iter()
            .filter(|b| b.node_type == NodeType::Home)
            .collect();
        assert_eq!(homes.len(), 5);
    }

    #[test]
    fn test_get_all_buildings() {
        let mut world = World::new();

        world.create_node("Home1", NodeType::Home, (0.0, 0.0));
        world.create_node("Home2", NodeType::Home, (10.0, 0.0));
        world.create_node("Work1", NodeType::Workplace, (50.0, 0.0));
        world.create_node("Road1", NodeType::Road, (100.0, 0.0));

        let buildings = get_all_buildings(&world);
        assert_eq!(buildings.len(), 3); // Excludes road
    }
}
