//! World generator configuration

use serde::{Deserialize, Serialize};

/// Configuration for world generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldGeneratorConfig {
    /// World dimensions (width, height) in meters
    pub world_size: (f32, f32),

    /// Layout strategy
    pub layout: LayoutStrategy,

    /// Building configuration
    pub buildings: BuildingConfig,

    /// Road network configuration
    pub roads: RoadConfig,

    /// Random seed (None = random)
    pub seed: Option<u64>,
}

impl Default for WorldGeneratorConfig {
    fn default() -> Self {
        Self {
            world_size: (1000.0, 1000.0),
            layout: LayoutStrategy::default(),
            buildings: BuildingConfig::default(),
            roads: RoadConfig::default(),
            seed: None,
        }
    }
}

/// Layout strategy for the world
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum LayoutStrategy {
    /// Regular grid pattern
    Grid {
        /// Size of each city block in meters
        block_size: f32,
    },
    /// Organic/irregular streets
    Organic {
        /// Street density (0.0 to 1.0)
        density: f32,
    },
    /// Radial/concentric layout
    Radial {
        /// Center position
        center: (f32, f32),
        /// Number of concentric rings
        rings: u32,
    },
    /// Distinct districts with different densities
    Districts {
        /// Number of districts
        count: u32,
    },
}

impl Default for LayoutStrategy {
    fn default() -> Self {
        Self::Grid { block_size: 100.0 }
    }
}

impl LayoutStrategy {
    /// Parse layout from string
    #[allow(clippy::should_implement_trait)] // a name lookup returning Option
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "grid" => Some(Self::Grid { block_size: 100.0 }),
            "organic" => Some(Self::Organic { density: 0.5 }),
            "radial" => Some(Self::Radial {
                center: (500.0, 500.0),
                rings: 5,
            }),
            "districts" => Some(Self::Districts { count: 4 }),
            _ => None,
        }
    }
}

/// Building configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildingConfig {
    /// Number of residential buildings
    pub homes: u32,
    /// Number of workplaces
    pub workplaces: u32,
    /// Number of shops
    pub shops: u32,
    /// Number of restaurants
    pub restaurants: u32,
    /// Number of parks
    pub parks: u32,
    /// Number of schools
    pub schools: u32,
    /// Number of hospitals
    pub hospitals: u32,
    /// Number of transit stops
    pub transit_stops: u32,
}

impl Default for BuildingConfig {
    fn default() -> Self {
        Self {
            homes: 50,
            workplaces: 10,
            shops: 8,
            restaurants: 5,
            parks: 3,
            schools: 2,
            hospitals: 1,
            transit_stops: 4,
        }
    }
}

impl BuildingConfig {
    /// Get total number of buildings
    pub fn total(&self) -> u32 {
        self.homes
            + self.workplaces
            + self.shops
            + self.restaurants
            + self.parks
            + self.schools
            + self.hospitals
            + self.transit_stops
    }
}

/// Road network configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoadConfig {
    /// Major road spacing in meters
    pub major_spacing: f32,
    /// Minor road spacing in meters
    pub minor_spacing: f32,
    /// Road node spacing (distance between road nodes)
    pub node_spacing: f32,
}

impl Default for RoadConfig {
    fn default() -> Self {
        Self {
            major_spacing: 200.0,
            minor_spacing: 50.0,
            node_spacing: 25.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = WorldGeneratorConfig::default();
        assert_eq!(config.world_size, (1000.0, 1000.0));
        assert!(matches!(config.layout, LayoutStrategy::Grid { .. }));
    }

    #[test]
    fn test_layout_from_str() {
        assert!(matches!(
            LayoutStrategy::from_str("grid"),
            Some(LayoutStrategy::Grid { .. })
        ));
        assert!(matches!(
            LayoutStrategy::from_str("organic"),
            Some(LayoutStrategy::Organic { .. })
        ));
        assert!(matches!(
            LayoutStrategy::from_str("radial"),
            Some(LayoutStrategy::Radial { .. })
        ));
        assert!(matches!(
            LayoutStrategy::from_str("districts"),
            Some(LayoutStrategy::Districts { .. })
        ));
        assert!(LayoutStrategy::from_str("invalid").is_none());
    }

    #[test]
    fn test_building_config_total() {
        let config = BuildingConfig::default();
        let expected = 50 + 10 + 8 + 5 + 3 + 2 + 1 + 4;
        assert_eq!(config.total(), expected);
    }
}
