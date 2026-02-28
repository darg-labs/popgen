//! Agent generator module
//!
//! Provides configurable agent generation with realistic demographics
//! and time-based placement.
//!
//! # Example
//!
//! ```
//! use popgen_core::generator::{AgentPlacer, AgentGeneratorConfig, LocationMapBuilder, LocationCategory};
//! use popgen_core::NodeId;
//! use chrono::NaiveTime;
//!
//! let config = AgentGeneratorConfig {
//!     count: 50,
//!     seed: Some(42),
//!     initial_time: NaiveTime::from_hms_opt(9, 0, 0).unwrap(),
//!     ..Default::default()
//! };
//!
//! let mut placer = AgentPlacer::new(config);
//!
//! // Create location map from world nodes
//! let locations = LocationMapBuilder::new()
//!     .add(LocationCategory::Home, vec![NodeId(1), NodeId(2)])
//!     .add(LocationCategory::Work, vec![NodeId(10)])
//!     .build();
//!
//! let agents = placer.place_agents(&locations);
//! println!("Generated {} agents", agents.len());
//! ```

pub mod config;
pub mod placement;

pub use config::{
    ActivityMatrix, ActivityProbabilities, AgeDistribution, AgentGeneratorConfig, LocationCategory,
};
pub use placement::{AgentPlacer, LocationMapBuilder, PlacedAgent};
