//! Time-based agent placement

use super::config::{ActivityMatrix, AgentGeneratorConfig, LocationCategory};
use crate::{CoreState, NodeId, Traits};
use chrono::Timelike;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use std::collections::HashMap;

/// Agent placement result
#[derive(Debug, Clone)]
pub struct PlacedAgent {
    /// The generated agent state
    pub state: CoreState,
    /// Initial location
    pub location: NodeId,
}

/// Agent placer that generates and places agents based on time-of-day
pub struct AgentPlacer {
    config: AgentGeneratorConfig,
    activity_matrix: ActivityMatrix,
    rng: StdRng,
}

impl AgentPlacer {
    /// Create a new agent placer
    pub fn new(config: AgentGeneratorConfig) -> Self {
        let rng = match config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        Self {
            config,
            activity_matrix: ActivityMatrix::default(),
            rng,
        }
    }

    /// Generate and place agents
    ///
    /// Takes maps of location category to available node IDs.
    /// Returns placed agents ready for simulation.
    pub fn place_agents(
        &mut self,
        locations: &HashMap<LocationCategory, Vec<NodeId>>,
    ) -> Vec<PlacedAgent> {
        let hour = self.config.initial_time.hour();
        // Clone the base probabilities to avoid borrow conflicts
        let base_probabilities = self.activity_matrix.get_probabilities(hour).clone();
        let count = self.config.count;

        let mut placed = Vec::with_capacity(count as usize);

        for i in 0..count {
            // Generate agent
            let agent = self.generate_agent(i);

            // Determine appropriate location
            let age = agent
                .properties
                .get("age")
                .and_then(|a| a.parse::<u32>().ok())
                .unwrap_or(30);
            let employed = agent
                .properties
                .get("employed")
                .map(|e| e == "true")
                .unwrap_or(false);

            let adjusted = base_probabilities.adjust_for_agent(age, employed);
            let category = Self::select_location_category_with_rng(&mut self.rng, &adjusted);

            // Find an available node
            let location = Self::find_location_with_rng(&mut self.rng, locations, category);

            placed.push(PlacedAgent {
                state: agent,
                location,
            });
        }

        placed
    }

    /// Generate a single agent with random properties
    fn generate_agent(&mut self, index: u32) -> CoreState {
        // Generate age
        let age = self.config.age_distribution.sample(&mut self.rng);

        // Determine employment status based on age and rate
        let employed = if age >= 18 && age < 65 {
            self.rng.gen::<f32>() < self.config.employment_rate
        } else {
            false
        };

        // Generate random Big Five traits
        let traits = Traits {
            openness: self.rng.gen_range(0.0..1.0),
            conscientiousness: self.rng.gen_range(0.0..1.0),
            extraversion: self.rng.gen_range(0.0..1.0),
            agreeableness: self.rng.gen_range(0.0..1.0),
            neuroticism: self.rng.gen_range(0.0..1.0),
        };

        let mut state = CoreState::new(format!("Agent_{}", index), traits, None);

        // Set properties
        state
            .properties
            .insert("age".to_string(), age.to_string());
        state
            .properties
            .insert("employed".to_string(), employed.to_string());

        // Determine life stage
        let life_stage = match age {
            0..=12 => "child",
            13..=19 => "teenager",
            20..=35 => "young_adult",
            36..=55 => "middle_aged",
            56..=74 => "senior",
            _ => "elderly",
        };
        state
            .properties
            .insert("life_stage".to_string(), life_stage.to_string());

        state
    }

    /// Select a location category based on probabilities
    fn select_location_category_with_rng(
        rng: &mut StdRng,
        probabilities: &super::config::ActivityProbabilities,
    ) -> LocationCategory {
        let weights = probabilities.to_weights();
        let total: f32 = weights.iter().map(|(_, w)| w).sum();

        if total <= 0.0 {
            return LocationCategory::Home;
        }

        let mut roll = rng.gen::<f32>() * total;

        for (category, weight) in weights {
            roll -= weight;
            if roll <= 0.0 {
                return category;
            }
        }

        LocationCategory::Home // Fallback
    }

    /// Find an available location for a category
    fn find_location_with_rng(
        rng: &mut StdRng,
        locations: &HashMap<LocationCategory, Vec<NodeId>>,
        preferred: LocationCategory,
    ) -> NodeId {
        // Try preferred category first
        if let Some(nodes) = locations.get(&preferred) {
            if let Some(&node) = nodes.choose(rng) {
                return node;
            }
        }

        // Fallback to home
        if let Some(nodes) = locations.get(&LocationCategory::Home) {
            if let Some(&node) = nodes.choose(rng) {
                return node;
            }
        }

        // Last resort: any location
        for nodes in locations.values() {
            if let Some(&node) = nodes.choose(rng) {
                return node;
            }
        }

        // Absolute fallback - create a placeholder
        NodeId(0)
    }
}

/// Builder for constructing location maps
pub struct LocationMapBuilder {
    locations: HashMap<LocationCategory, Vec<NodeId>>,
}

impl Default for LocationMapBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl LocationMapBuilder {
    /// Create a new location map builder
    pub fn new() -> Self {
        Self {
            locations: HashMap::new(),
        }
    }

    /// Add locations for a category
    pub fn add(mut self, category: LocationCategory, nodes: Vec<NodeId>) -> Self {
        self.locations
            .entry(category)
            .or_default()
            .extend(nodes);
        self
    }

    /// Add a single location
    pub fn add_one(mut self, category: LocationCategory, node: NodeId) -> Self {
        self.locations.entry(category).or_default().push(node);
        self
    }

    /// Build the location map
    pub fn build(self) -> HashMap<LocationCategory, Vec<NodeId>> {
        self.locations
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveTime;

    #[test]
    fn test_agent_placer() {
        let config = AgentGeneratorConfig {
            count: 10,
            seed: Some(42),
            initial_time: NaiveTime::from_hms_opt(9, 0, 0).unwrap(),
            ..Default::default()
        };

        let mut placer = AgentPlacer::new(config);

        // Create some test locations
        let locations = LocationMapBuilder::new()
            .add(LocationCategory::Home, vec![NodeId(1), NodeId(2), NodeId(3)])
            .add(LocationCategory::Work, vec![NodeId(10), NodeId(11)])
            .add(LocationCategory::Shop, vec![NodeId(20)])
            .build();

        let agents = placer.place_agents(&locations);

        assert_eq!(agents.len(), 10);

        // Check that agents have properties
        for agent in &agents {
            assert!(agent.state.properties.contains_key("age"));
            assert!(agent.state.properties.contains_key("employed"));
            assert!(agent.state.properties.contains_key("life_stage"));
        }
    }

    #[test]
    fn test_agent_generation() {
        let config = AgentGeneratorConfig {
            count: 100,
            seed: Some(123),
            ..Default::default()
        };

        let mut placer = AgentPlacer::new(config);

        // Minimal locations
        let locations = LocationMapBuilder::new()
            .add(LocationCategory::Home, vec![NodeId(1)])
            .build();

        let agents = placer.place_agents(&locations);

        // Check age distribution is reasonable
        let ages: Vec<u32> = agents
            .iter()
            .filter_map(|a| a.state.properties.get("age")?.parse().ok())
            .collect();

        let avg_age: f32 = ages.iter().sum::<u32>() as f32 / ages.len() as f32;
        // Average should be roughly near the mean (38)
        assert!(avg_age > 20.0 && avg_age < 60.0);
    }

    #[test]
    fn test_deterministic_placement() {
        let config = AgentGeneratorConfig {
            count: 5,
            seed: Some(999),
            ..Default::default()
        };

        let locations = LocationMapBuilder::new()
            .add(LocationCategory::Home, vec![NodeId(1), NodeId(2)])
            .add(LocationCategory::Work, vec![NodeId(10)])
            .build();

        let mut placer1 = AgentPlacer::new(config.clone());
        let agents1 = placer1.place_agents(&locations);

        let mut placer2 = AgentPlacer::new(config);
        let agents2 = placer2.place_agents(&locations);

        // Should produce identical results with same seed
        for (a1, a2) in agents1.iter().zip(agents2.iter()) {
            assert_eq!(a1.state.name, a2.state.name);
            assert_eq!(a1.location, a2.location);
        }
    }
}
