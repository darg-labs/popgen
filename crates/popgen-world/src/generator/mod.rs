//! World generator module
//!
//! Provides configurable world generation with different layout strategies,
//! road networks, and building placement.
//!
//! # Example
//!
//! ```
//! use popgen_world::generator::{WorldGenerator, WorldGeneratorConfig, LayoutStrategy};
//!
//! let config = WorldGeneratorConfig {
//!     world_size: (500.0, 500.0),
//!     layout: LayoutStrategy::Grid { block_size: 100.0 },
//!     seed: Some(42),
//!     ..Default::default()
//! };
//!
//! let mut generator = WorldGenerator::new(config);
//! let world = generator.generate();
//!
//! println!("Generated {} nodes and {} edges", world.node_count(), world.edge_count());
//! ```

pub mod buildings;
pub mod config;
pub mod layout;
pub mod roads;

pub use buildings::{get_all_buildings, get_buildings_by_type, BuildingPlacer, PlacedBuilding};
pub use config::{BuildingConfig, LayoutStrategy, RoadConfig, WorldGeneratorConfig};
pub use layout::{LayoutGenerator, RoadSegment};
pub use roads::{find_nearest_road, get_road_nodes, RoadNetworkBuilder};

use crate::World;
use rand::rngs::StdRng;
use rand::SeedableRng;

/// World generator that creates a complete world with roads and buildings
pub struct WorldGenerator {
    config: WorldGeneratorConfig,
    rng: StdRng,
}

impl WorldGenerator {
    /// Create a new world generator with the given configuration
    pub fn new(config: WorldGeneratorConfig) -> Self {
        let rng = match config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        Self { config, rng }
    }

    /// Generate a world based on the configuration
    pub fn generate(&mut self) -> World {
        let mut world = World::new();

        // Step 1: Generate road layout
        let layout_gen = LayoutGenerator::new(self.config.world_size, self.config.layout.clone());
        let road_segments = layout_gen.generate(&mut self.rng);

        // Step 2: Build road network
        let road_builder = RoadNetworkBuilder::new(self.config.roads.clone());
        let _position_map = road_builder.build(&mut world, &road_segments);

        // Step 3: Place buildings
        let building_placer =
            BuildingPlacer::new(self.config.buildings.clone(), self.config.world_size);
        let _buildings = building_placer.place(&mut world, &mut self.rng);

        world
    }

    /// Generate a world and return generation statistics
    pub fn generate_with_stats(&mut self) -> (World, GenerationStats) {
        let world = self.generate();

        let stats = GenerationStats {
            node_count: world.node_count(),
            edge_count: world.edge_count(),
            road_count: world.nodes_by_type(crate::NodeType::Road).len(),
            home_count: world.nodes_by_type(crate::NodeType::Home).len(),
            workplace_count: world.nodes_by_type(crate::NodeType::Workplace).len(),
            shop_count: world.nodes_by_type(crate::NodeType::Shop).len(),
            restaurant_count: world.nodes_by_type(crate::NodeType::Restaurant).len(),
            park_count: world.nodes_by_type(crate::NodeType::Park).len(),
            school_count: world.nodes_by_type(crate::NodeType::School).len(),
            hospital_count: world.nodes_by_type(crate::NodeType::Hospital).len(),
            transit_count: world.nodes_by_type(crate::NodeType::Transit).len(),
            world_bounds: world.world_bounds(),
        };

        (world, stats)
    }

    /// Get the configuration
    pub fn config(&self) -> &WorldGeneratorConfig {
        &self.config
    }
}

/// Statistics about a generated world
#[derive(Debug, Clone)]
pub struct GenerationStats {
    /// Total number of nodes
    pub node_count: usize,
    /// Total number of edges
    pub edge_count: usize,
    /// Number of road nodes
    pub road_count: usize,
    /// Number of home nodes
    pub home_count: usize,
    /// Number of workplace nodes
    pub workplace_count: usize,
    /// Number of shop nodes
    pub shop_count: usize,
    /// Number of restaurant nodes
    pub restaurant_count: usize,
    /// Number of park nodes
    pub park_count: usize,
    /// Number of school nodes
    pub school_count: usize,
    /// Number of hospital nodes
    pub hospital_count: usize,
    /// Number of transit nodes
    pub transit_count: usize,
    /// World bounds ((min_x, min_y), (max_x, max_y))
    pub world_bounds: ((f32, f32), (f32, f32)),
}

impl std::fmt::Display for GenerationStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "World Generation Statistics:")?;
        writeln!(f, "  Total nodes: {}", self.node_count)?;
        writeln!(f, "  Total edges: {}", self.edge_count)?;
        writeln!(f, "  Roads: {}", self.road_count)?;
        writeln!(f, "  Homes: {}", self.home_count)?;
        writeln!(f, "  Workplaces: {}", self.workplace_count)?;
        writeln!(f, "  Shops: {}", self.shop_count)?;
        writeln!(f, "  Restaurants: {}", self.restaurant_count)?;
        writeln!(f, "  Parks: {}", self.park_count)?;
        writeln!(f, "  Schools: {}", self.school_count)?;
        writeln!(f, "  Hospitals: {}", self.hospital_count)?;
        writeln!(f, "  Transit stops: {}", self.transit_count)?;
        writeln!(
            f,
            "  Bounds: ({:.1}, {:.1}) to ({:.1}, {:.1})",
            self.world_bounds.0 .0,
            self.world_bounds.0 .1,
            self.world_bounds.1 .0,
            self.world_bounds.1 .1
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_world_generator_default() {
        let config = WorldGeneratorConfig::default();
        let mut generator = WorldGenerator::new(config);

        let (world, stats) = generator.generate_with_stats();

        // Should have generated nodes and edges
        assert!(world.node_count() > 0);
        assert!(world.edge_count() > 0);

        // Should have all building types
        assert!(stats.home_count > 0);
        assert!(stats.road_count > 0);

        println!("{}", stats);
    }

    #[test]
    fn test_world_generator_grid() {
        let config = WorldGeneratorConfig {
            world_size: (200.0, 200.0),
            layout: LayoutStrategy::Grid { block_size: 50.0 },
            buildings: BuildingConfig {
                homes: 10,
                workplaces: 2,
                shops: 2,
                restaurants: 1,
                parks: 1,
                schools: 1,
                hospitals: 1,
                transit_stops: 2,
            },
            seed: Some(42),
            ..Default::default()
        };

        let mut generator = WorldGenerator::new(config);
        let (_world, stats) = generator.generate_with_stats();

        assert_eq!(stats.home_count, 10);
        assert_eq!(stats.workplace_count, 2);
        assert_eq!(stats.shop_count, 2);

        println!("{}", stats);
    }

    #[test]
    fn test_world_generator_organic() {
        let config = WorldGeneratorConfig {
            world_size: (300.0, 300.0),
            layout: LayoutStrategy::Organic { density: 0.5 },
            seed: Some(123),
            ..Default::default()
        };

        let mut generator = WorldGenerator::new(config);
        let world = generator.generate();

        assert!(world.node_count() > 0);
    }

    #[test]
    fn test_world_generator_radial() {
        let config = WorldGeneratorConfig {
            world_size: (400.0, 400.0),
            layout: LayoutStrategy::Radial {
                center: (200.0, 200.0),
                rings: 4,
            },
            seed: Some(456),
            ..Default::default()
        };

        let mut generator = WorldGenerator::new(config);
        let world = generator.generate();

        assert!(world.node_count() > 0);
    }

    #[test]
    fn test_world_generator_deterministic() {
        let config = WorldGeneratorConfig {
            world_size: (100.0, 100.0),
            buildings: BuildingConfig {
                homes: 5,
                workplaces: 1,
                shops: 1,
                restaurants: 1,
                parks: 1,
                schools: 1,
                hospitals: 1,
                transit_stops: 1,
            },
            seed: Some(999),
            ..Default::default()
        };

        let mut gen1 = WorldGenerator::new(config.clone());
        let world1 = gen1.generate();

        let mut gen2 = WorldGenerator::new(config);
        let world2 = gen2.generate();

        // With same seed, should produce same results
        assert_eq!(world1.node_count(), world2.node_count());
        assert_eq!(world1.edge_count(), world2.edge_count());
    }
}
