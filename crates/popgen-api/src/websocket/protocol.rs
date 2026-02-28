//! WebSocket protocol message types

use popgen_core::AgentId;
use serde::{Deserialize, Serialize};

/// Channels that clients can subscribe to
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    Agents,
    Events,
    Metrics,
    World,
}

/// Viewport bounds for spatial queries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewportBounds {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub zoom: f32,
}

/// Simulation commands
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum SimCommand {
    Pause,
    Resume,
    Step,
    SetSpeed { speed: f64 },
}

/// Messages from client to server
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// Subscribe to channels
    Subscribe { channels: Vec<Channel> },
    /// Unsubscribe from channels
    Unsubscribe { channels: Vec<Channel> },
    /// Update viewport for spatial streaming
    Viewport { bounds: ViewportBounds },
    /// Track a specific agent for detailed updates
    TrackAgent { agent_id: String },
    /// Stop tracking an agent
    UntrackAgent { agent_id: String },
    /// Inject a custom event into the simulation
    InjectEvent { event: InjectEventPayload },
    /// Send a simulation command
    Command { cmd: SimCommand },
    /// Ping for keepalive
    Ping { timestamp: u64 },
}

/// Payload for event injection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InjectEventPayload {
    pub kind: String,
    pub description: String,
    pub name: Option<String>,
    pub data: Option<serde_json::Value>,
    pub agents: Option<Vec<String>>,
    pub location: Option<u64>,
}

/// Messages from server to client
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    /// Batch of agent position/state updates (for viewport)
    AgentUpdates { agents: Vec<AgentBrief>, full: bool },
    /// Delta updates for agents (only changed fields)
    AgentDeltas { deltas: Vec<AgentDelta> },
    /// Full agent details (when tracking)
    AgentDetail { agent: AgentFull },
    /// Simulation event occurred
    Event { event: SimEventDto },
    /// Metrics update
    Metrics { metrics: MetricsDto },
    /// World structure changed
    WorldUpdate { changes: Vec<WorldChange> },
    /// Simulation status changed
    Status { status: SimStatusDto },
    /// Error message
    Error { code: String, message: String },
    /// Pong response
    Pong { timestamp: u64, server_time: u64 },
    /// Welcome message on connection
    Welcome { client_id: String, server_version: String },
}

/// Compact agent representation for viewport streaming
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBrief {
    pub id: String,
    pub x: f32,
    pub y: f32,
    /// State encoded as u8 for efficiency: 0=idle, 1=moving, 2=talking, 3=working, 4=sleeping
    pub state: u8,
    /// Direction: 0-7 for 8 compass directions
    pub direction: u8,
}

/// Delta update for an agent (only changed fields)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDelta {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<u8>,
}

/// Full agent details for tracking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentFull {
    pub id: String,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub state: String,
    pub traits: TraitsDto,
    pub needs: NeedsDto,
    pub emotion: EmotionDto,
    pub current_activity: Option<String>,
    pub relationships_count: usize,
    pub memories_count: usize,
}

/// Big Five personality traits
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitsDto {
    pub openness: f32,
    pub conscientiousness: f32,
    pub extraversion: f32,
    pub agreeableness: f32,
    pub neuroticism: f32,
}

/// Maslow needs hierarchy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeedsDto {
    pub physiological: f32,
    pub safety: f32,
    pub social: f32,
    pub esteem: f32,
    pub financial: f32,
}

/// PAD emotional model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionDto {
    pub pleasure: f32,
    pub arousal: f32,
    pub dominance: f32,
    pub description: String,
}

/// Simulation event DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimEventDto {
    pub id: String,
    pub timestamp: String,
    pub kind: String,
    pub description: String,
    pub agents: Vec<String>,
    pub location: Option<u64>,
}

/// Metrics DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsDto {
    pub total_agents: usize,
    pub active_agents: usize,
    pub events_per_second: f64,
    pub llm_calls_per_second: f64,
    pub cache_hit_rate: f64,
    pub tick: u64,
    pub sim_time: String,
}

/// World change notification
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "change_type", rename_all = "snake_case")]
pub enum WorldChange {
    NodeAdded { id: u64, x: f32, y: f32, kind: String },
    NodeRemoved { id: u64 },
    EdgeAdded { from: u64, to: u64 },
    EdgeRemoved { from: u64, to: u64 },
}

/// Simulation status DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimStatusDto {
    pub status: String,
    pub tick: u64,
    pub time: String,
    pub speed: f64,
    pub agent_count: usize,
}

impl AgentBrief {
    /// Create from spatial agent data
    pub fn from_spatial(id: AgentId, x: f32, y: f32, state: u8, direction: u8) -> Self {
        Self {
            id: id.0.to_string(),
            x,
            y,
            state,
            direction,
        }
    }
}

impl AgentDelta {
    /// Check if delta has any changes
    pub fn has_changes(&self) -> bool {
        self.x.is_some() || self.y.is_some() || self.state.is_some() || self.direction.is_some()
    }

    /// Compute delta between old and new state
    pub fn compute(id: String, old: &AgentBrief, new: &AgentBrief) -> Option<Self> {
        let delta = Self {
            id,
            x: if (old.x - new.x).abs() > 0.01 { Some(new.x) } else { None },
            y: if (old.y - new.y).abs() > 0.01 { Some(new.y) } else { None },
            state: if old.state != new.state { Some(new.state) } else { None },
            direction: if old.direction != new.direction { Some(new.direction) } else { None },
        };

        if delta.has_changes() {
            Some(delta)
        } else {
            None
        }
    }
}
