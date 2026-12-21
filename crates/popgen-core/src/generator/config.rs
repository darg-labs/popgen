//! Agent generator configuration

use chrono::NaiveTime;
use serde::{Deserialize, Serialize};

/// Configuration for agent generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentGeneratorConfig {
    /// Total number of agents to generate
    pub count: u32,

    /// Age distribution parameters
    pub age_distribution: AgeDistribution,

    /// Employment rate (0.0 to 1.0)
    pub employment_rate: f32,

    /// Initial simulation time (for placement)
    #[serde(with = "naive_time_format")]
    pub initial_time: NaiveTime,

    /// Random seed (None = random)
    pub seed: Option<u64>,
}

impl Default for AgentGeneratorConfig {
    fn default() -> Self {
        Self {
            count: 100,
            age_distribution: AgeDistribution::default(),
            employment_rate: 0.65,
            initial_time: NaiveTime::from_hms_opt(8, 0, 0).unwrap(),
            seed: None,
        }
    }
}

/// Age distribution parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgeDistribution {
    /// Minimum age
    pub min_age: u32,
    /// Maximum age
    pub max_age: u32,
    /// Mean age
    pub mean_age: f32,
    /// Standard deviation
    pub std_dev: f32,
}

impl Default for AgeDistribution {
    fn default() -> Self {
        Self {
            min_age: 0,
            max_age: 100,
            mean_age: 38.0,
            std_dev: 18.0,
        }
    }
}

impl AgeDistribution {
    /// Generate an age from this distribution
    pub fn sample(&self, rng: &mut impl rand::Rng) -> u32 {
        use rand_distr::{Distribution, Normal};

        // Use normal distribution centered on mean
        let normal = Normal::new(self.mean_age as f64, self.std_dev as f64)
            .unwrap_or_else(|_| Normal::new(38.0, 18.0).unwrap());

        let age = normal.sample(rng) as i32;
        age.clamp(self.min_age as i32, self.max_age as i32) as u32
    }
}

/// Activity probabilities for a given time of day
#[derive(Debug, Clone, Default)]
pub struct ActivityProbabilities {
    /// Probability of being at home
    pub home: f32,
    /// Probability of being at work
    pub work: f32,
    /// Probability of being at a shop
    pub shop: f32,
    /// Probability of being at a restaurant
    pub restaurant: f32,
    /// Probability of being at a park
    pub park: f32,
    /// Probability of being in transit
    pub transit: f32,
    /// Probability of being at school
    pub school: f32,
}

impl ActivityProbabilities {
    /// Normalize probabilities to sum to 1.0
    pub fn normalize(&mut self) {
        let sum = self.home
            + self.work
            + self.shop
            + self.restaurant
            + self.park
            + self.transit
            + self.school;
        if sum > 0.0 {
            self.home /= sum;
            self.work /= sum;
            self.shop /= sum;
            self.restaurant /= sum;
            self.park /= sum;
            self.transit /= sum;
            self.school /= sum;
        }
    }

    /// Adjust probabilities based on agent properties
    pub fn adjust_for_agent(&self, age: u32, employed: bool) -> Self {
        let mut adjusted = self.clone();

        // Children (under 18) - more likely at school or home
        if age < 18 {
            adjusted.work = 0.0;
            adjusted.school *= 2.0;
            adjusted.home *= 1.5;
        }
        // Elderly (65+) - less likely at work, more at home
        else if age >= 65 {
            adjusted.work *= 0.1;
            adjusted.home *= 1.5;
            adjusted.park *= 1.3;
        }
        // Working age but unemployed
        else if !employed {
            adjusted.work = 0.0;
            adjusted.home *= 1.3;
            adjusted.shop *= 1.2;
        }

        adjusted.normalize();
        adjusted
    }

    /// Convert to a weighted list for random selection
    pub fn to_weights(&self) -> Vec<(LocationCategory, f32)> {
        vec![
            (LocationCategory::Home, self.home),
            (LocationCategory::Work, self.work),
            (LocationCategory::Shop, self.shop),
            (LocationCategory::Restaurant, self.restaurant),
            (LocationCategory::Park, self.park),
            (LocationCategory::Transit, self.transit),
            (LocationCategory::School, self.school),
        ]
    }
}

/// Location category for agent placement
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocationCategory {
    /// The agent's home
    Home,
    /// A workplace
    Work,
    /// A shop
    Shop,
    /// A restaurant or cafe
    Restaurant,
    /// A park
    Park,
    /// In transit between locations
    Transit,
    /// A school or university
    School,
}

/// Activity matrix - probabilities for different times of day
pub struct ActivityMatrix {
    /// Probabilities indexed by hour (0-23)
    probabilities: [ActivityProbabilities; 24],
}

impl Default for ActivityMatrix {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivityMatrix {
    /// Create a new activity matrix with realistic defaults
    // The table is filled by hour ranges; indexing by hour reads more clearly
    // than iterator adaptors here.
    #[allow(clippy::needless_range_loop)]
    pub fn new() -> Self {
        let mut probabilities = std::array::from_fn(|_| ActivityProbabilities::default());

        // Night hours (00:00 - 05:59)
        for hour in 0..6 {
            probabilities[hour] = ActivityProbabilities {
                home: 0.95,
                work: 0.02,
                shop: 0.00,
                restaurant: 0.01,
                park: 0.00,
                transit: 0.02,
                school: 0.00,
            };
        }

        // Early morning (06:00 - 08:59)
        for hour in 6..9 {
            let t = (hour - 6) as f32 / 3.0;
            probabilities[hour] = ActivityProbabilities {
                home: 0.70 - 0.50 * t,
                work: 0.05 + 0.50 * t,
                shop: 0.00 + 0.02 * t,
                restaurant: 0.05,
                park: 0.05,
                transit: 0.15 - 0.10 * t,
                school: 0.00 + 0.15 * t,
            };
        }

        // Work hours (09:00 - 11:59)
        for hour in 9..12 {
            probabilities[hour] = ActivityProbabilities {
                home: 0.15,
                work: 0.55,
                shop: 0.05,
                restaurant: 0.05,
                park: 0.05,
                transit: 0.05,
                school: 0.10,
            };
        }

        // Lunch (12:00 - 13:59)
        for hour in 12..14 {
            probabilities[hour] = ActivityProbabilities {
                home: 0.10,
                work: 0.45,
                shop: 0.10,
                restaurant: 0.20,
                park: 0.05,
                transit: 0.05,
                school: 0.05,
            };
        }

        // Afternoon (14:00 - 16:59)
        for hour in 14..17 {
            probabilities[hour] = ActivityProbabilities {
                home: 0.15,
                work: 0.50,
                shop: 0.10,
                restaurant: 0.05,
                park: 0.05,
                transit: 0.05,
                school: 0.10,
            };
        }

        // Evening commute (17:00 - 18:59)
        for hour in 17..19 {
            let t = (hour - 17) as f32 / 2.0;
            probabilities[hour] = ActivityProbabilities {
                home: 0.30 + 0.20 * t,
                work: 0.25 - 0.15 * t,
                shop: 0.20 - 0.05 * t,
                restaurant: 0.10 + 0.05 * t,
                park: 0.05,
                transit: 0.10 - 0.05 * t,
                school: 0.00,
            };
        }

        // Evening (19:00 - 21:59)
        for hour in 19..22 {
            let t = (hour - 19) as f32 / 3.0;
            probabilities[hour] = ActivityProbabilities {
                home: 0.55 + 0.20 * t,
                work: 0.05 - 0.03 * t,
                shop: 0.10 - 0.08 * t,
                restaurant: 0.15 - 0.05 * t,
                park: 0.05 - 0.03 * t,
                transit: 0.05 - 0.02 * t,
                school: 0.00,
            };
        }

        // Late night (22:00 - 23:59)
        for hour in 22..24 {
            probabilities[hour] = ActivityProbabilities {
                home: 0.85,
                work: 0.03,
                shop: 0.01,
                restaurant: 0.05,
                park: 0.01,
                transit: 0.03,
                school: 0.00,
            };
        }

        // Normalize all
        for p in &mut probabilities {
            p.normalize();
        }

        Self { probabilities }
    }

    /// Get probabilities for a given hour
    pub fn get_probabilities(&self, hour: u32) -> &ActivityProbabilities {
        &self.probabilities[(hour % 24) as usize]
    }
}

// Custom serde format for NaiveTime
mod naive_time_format {
    use chrono::NaiveTime;
    use serde::{self, Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(time: &NaiveTime, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let s = time.format("%H:%M").to_string();
        serializer.serialize_str(&s)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<NaiveTime, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        NaiveTime::parse_from_str(&s, "%H:%M").map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_age_distribution_sample() {
        let dist = AgeDistribution::default();
        let mut rng = rand::thread_rng();

        for _ in 0..100 {
            let age = dist.sample(&mut rng);
            assert!(age <= dist.max_age);
        }
    }

    #[test]
    fn test_activity_matrix() {
        let matrix = ActivityMatrix::new();

        // Night should be mostly home
        let night = matrix.get_probabilities(3);
        assert!(night.home > 0.9);

        // Work hours should have more work
        let work_hours = matrix.get_probabilities(10);
        assert!(work_hours.work > work_hours.home);

        // Evening should be more home
        let evening = matrix.get_probabilities(20);
        assert!(evening.home > evening.work);
    }

    #[test]
    fn test_adjust_for_agent() {
        let base = ActivityProbabilities {
            home: 0.2,
            work: 0.5,
            shop: 0.1,
            restaurant: 0.1,
            park: 0.05,
            transit: 0.05,
            school: 0.0,
        };

        // Child should have no work probability
        let child = base.adjust_for_agent(10, false);
        assert_eq!(child.work, 0.0);

        // Elderly should have reduced work
        let elderly = base.adjust_for_agent(70, true);
        assert!(elderly.work < base.work);

        // Unemployed should have no work
        let unemployed = base.adjust_for_agent(30, false);
        assert_eq!(unemployed.work, 0.0);
    }
}
