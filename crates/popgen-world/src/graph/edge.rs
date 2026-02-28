//! Edge types for world graph

/// Type of edge/connection
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeType {
    /// Walking path
    Walk,
    /// Road for vehicles
    Drive,
    /// Public transit route
    Transit,
    /// Internal connection (within a building)
    Internal,
}

impl EdgeType {
    /// Get default travel speed in meters per second
    pub fn default_speed(&self) -> f32 {
        match self {
            Self::Walk => 1.4,      // ~5 km/h walking
            Self::Drive => 13.9,   // ~50 km/h city driving
            Self::Transit => 8.3,  // ~30 km/h public transit
            Self::Internal => 1.0, // ~3.6 km/h indoor
        }
    }
}

impl Default for EdgeType {
    fn default() -> Self {
        Self::Walk
    }
}

/// Weight/cost of an edge in the graph
#[derive(Debug, Clone, Copy)]
pub struct EdgeWeight {
    /// Physical distance in meters
    pub distance: f32,

    /// Travel time in seconds
    pub travel_time: f32,

    /// Type of this edge
    pub edge_type: EdgeType,
}

impl EdgeWeight {
    /// Create a new edge weight
    pub fn new(distance: f32, travel_time: f32, edge_type: EdgeType) -> Self {
        Self {
            distance,
            travel_time,
            edge_type,
        }
    }

    /// Create edge weight from distance using default speed for edge type
    pub fn from_distance(distance: f32, edge_type: EdgeType) -> Self {
        let travel_time = distance / edge_type.default_speed();
        Self::new(distance, travel_time, edge_type)
    }

    /// Create edge weight between two positions
    pub fn between_positions(
        from: (f32, f32),
        to: (f32, f32),
        edge_type: EdgeType,
    ) -> Self {
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let distance = (dx * dx + dy * dy).sqrt();
        Self::from_distance(distance, edge_type)
    }

    /// Get the cost for pathfinding (uses travel_time as primary cost)
    pub fn cost(&self) -> f32 {
        self.travel_time
    }
}

impl Default for EdgeWeight {
    fn default() -> Self {
        Self::new(1.0, 1.0, EdgeType::Walk)
    }
}
