//! WebSocket protocol message types

use popgen_core::AgentId;
use serde::{Deserialize, Serialize};

/// Channels that clients can subscribe to
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    /// Agent position and state updates for the client's viewport.
    Agents,
    /// Simulation events (`event` messages).
    Events,
    /// Periodic `metrics` messages (about once per second).
    Metrics,
    /// World graph changes (`world_update` messages).
    World,
}

/// Viewport bounds for spatial queries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewportBounds {
    /// Left edge of the visible area, in world units.
    pub x: f32,
    /// Top edge of the visible area, in world units.
    pub y: f32,
    /// Width of the visible area, in world units.
    pub width: f32,
    /// Height of the visible area, in world units.
    pub height: f32,
    /// Client zoom factor (1.0 = unscaled). Informational; the server
    /// selects agents by the bounds alone.
    pub zoom: f32,
}

/// Simulation commands
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum SimCommand {
    /// Pause a running simulation.
    Pause,
    /// Resume a paused simulation.
    Resume,
    /// Advance a paused simulation by one tick.
    Step,
    /// Set the time scale.
    SetSpeed {
        /// Simulation speed multiplier; must be in 0.1..=100.0, otherwise the
        /// server replies with an `invalid_speed` error.
        speed: f64,
    },
}

/// Messages from client to server
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// Subscribe to channels
    Subscribe {
        /// Channels to add to the client's subscriptions.
        channels: Vec<Channel>,
    },
    /// Unsubscribe from channels
    Unsubscribe {
        /// Channels to remove from the client's subscriptions.
        channels: Vec<Channel>,
    },
    /// Update viewport for spatial streaming
    Viewport {
        /// The area the client is displaying.
        bounds: ViewportBounds,
    },
    /// Track a specific agent for detailed updates
    TrackAgent {
        /// Agent ID (UUID string) to receive `agent_detail` messages for.
        agent_id: String,
    },
    /// Stop tracking an agent
    UntrackAgent {
        /// Agent ID (UUID string) to stop tracking.
        agent_id: String,
    },
    /// Inject a custom event into the simulation
    InjectEvent {
        /// The event to inject.
        event: InjectEventPayload,
    },
    /// Send a simulation command
    Command {
        /// The command to execute.
        cmd: SimCommand,
    },
    /// Ping for keepalive
    Ping {
        /// Client-chosen value echoed back in the `pong` (typically the
        /// client's clock in milliseconds, for round-trip measurement).
        timestamp: u64,
    },
}

/// Payload for event injection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InjectEventPayload {
    /// Event kind. Only `"custom"` is accepted; other kinds are rejected.
    pub kind: String,
    /// Human-readable description shown in event logs.
    pub description: String,
    /// Name of the custom event (defaults to `"injected"`).
    pub name: Option<String>,
    /// Arbitrary JSON payload attached to the event (defaults to `null`).
    pub data: Option<serde_json::Value>,
    /// Agent IDs (UUID strings) involved in the event. Currently ignored.
    pub agents: Option<Vec<String>>,
    /// World node ID where the event happens, if any.
    pub location: Option<u64>,
}

/// Messages from server to client
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    /// Batch of agent position/state updates (for viewport)
    AgentUpdates {
        /// Agents in the client's viewport.
        agents: Vec<AgentBrief>,
        /// True if these are complete records for agents new to the client.
        full: bool,
    },
    /// Delta updates for agents (only changed fields)
    AgentDeltas {
        /// Changed fields for agents the client already has.
        deltas: Vec<AgentDelta>,
    },
    /// Full agent details (when tracking)
    AgentDetail {
        /// The tracked agent.
        agent: AgentFull,
    },
    /// Simulation event occurred
    Event {
        /// The event.
        event: SimEventDto,
    },
    /// Metrics update
    Metrics {
        /// Current metrics snapshot.
        metrics: MetricsDto,
    },
    /// World structure changed
    WorldUpdate {
        /// Changes to the world graph, in order.
        changes: Vec<WorldChange>,
    },
    /// Simulation status changed
    Status {
        /// The new status.
        status: SimStatusDto,
    },
    /// Error message
    Error {
        /// Machine-readable error code, e.g. `message_error` or `invalid_speed`.
        code: String,
        /// Human-readable explanation.
        message: String,
    },
    /// Pong response
    Pong {
        /// The `timestamp` from the client's `ping`, echoed unchanged.
        timestamp: u64,
        /// Server wall-clock time, in milliseconds since the Unix epoch.
        server_time: u64,
    },
    /// Welcome message on connection
    Welcome {
        /// ID (UUID string) the server assigned to this connection.
        client_id: String,
        /// Server version (the `popgen-api` crate version).
        server_version: String,
    },
}

/// Compact agent representation for viewport streaming
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBrief {
    /// Agent ID (UUID string).
    pub id: String,
    /// X position, in world units.
    pub x: f32,
    /// Y position, in world units.
    pub y: f32,
    /// State icon encoded as u8 (`AgentStateIcon`): 0=idle, 1=walking,
    /// 2=working, 3=talking, 4=sleeping, 5=eating, 6=stressed, 7=happy
    pub state: u8,
    /// Direction: 0-7 for 8 compass directions
    pub direction: u8,
}

/// Delta update for an agent (only changed fields)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDelta {
    /// Agent ID (UUID string).
    pub id: String,
    /// New X position, if it moved by more than 0.01 world units.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    /// New Y position, if it moved by more than 0.01 world units.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    /// New state icon code (see [`AgentBrief::state`]), if changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<u8>,
    /// New direction (0-7), if changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<u8>,
}

/// Full agent details for tracking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentFull {
    /// Agent ID (UUID string).
    pub id: String,
    /// Display name.
    pub name: String,
    /// X position, in world units.
    pub x: f32,
    /// Y position, in world units.
    pub y: f32,
    /// State name, e.g. `"idle"` or `"working"`.
    pub state: String,
    /// Personality traits.
    pub traits: TraitsDto,
    /// Current need levels.
    pub needs: NeedsDto,
    /// Current emotional state.
    pub emotion: EmotionDto,
    /// Activity the agent is currently performing, if any.
    pub current_activity: Option<String>,
    /// Number of relationships the agent has.
    pub relationships_count: usize,
    /// Number of memories in the agent's memory stream.
    pub memories_count: usize,
}

/// Big Five personality traits
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitsDto {
    /// Openness to experience, 0.0 to 1.0.
    pub openness: f32,
    /// Conscientiousness, 0.0 to 1.0.
    pub conscientiousness: f32,
    /// Extraversion, 0.0 to 1.0.
    pub extraversion: f32,
    /// Agreeableness, 0.0 to 1.0.
    pub agreeableness: f32,
    /// Neuroticism, 0.0 to 1.0.
    pub neuroticism: f32,
}

/// Maslow needs hierarchy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeedsDto {
    /// Physiological need (food, sleep), 0.0 (unsatisfied) to 1.0 (satisfied).
    pub physiological: f32,
    /// Safety need, 0.0 (unsatisfied) to 1.0 (satisfied).
    pub safety: f32,
    /// Social need, 0.0 (unsatisfied) to 1.0 (satisfied).
    pub social: f32,
    /// Esteem need, 0.0 (unsatisfied) to 1.0 (satisfied).
    pub esteem: f32,
    /// Financial need, 0.0 (unsatisfied) to 1.0 (satisfied).
    pub financial: f32,
}

/// PAD emotional model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionDto {
    /// Pleasure (valence), -1.0 (unhappy) to 1.0 (happy).
    pub pleasure: f32,
    /// Arousal, -1.0 (calm) to 1.0 (excited).
    pub arousal: f32,
    /// Dominance, -1.0 (submissive) to 1.0 (dominant).
    pub dominance: f32,
    /// Short natural-language label for the emotional state.
    pub description: String,
}

/// Simulation event DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimEventDto {
    /// Event ID (UUID string).
    pub id: String,
    /// Wall-clock time the event was recorded (RFC 3339).
    pub timestamp: String,
    /// Event kind (debug rendering of the server-side event kind).
    pub kind: String,
    /// Human-readable description.
    pub description: String,
    /// IDs (UUID strings) of the agents involved.
    pub agents: Vec<String>,
    /// World node ID where the event happened, if any.
    pub location: Option<u64>,
}

/// Metrics DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsDto {
    /// Number of agents in the simulation.
    pub total_agents: usize,
    /// Number of agents currently doing something (not yet tracked; always 0).
    pub active_agents: usize,
    /// Simulation events per wall-clock second.
    pub events_per_second: f64,
    /// LLM requests per wall-clock second.
    pub llm_calls_per_second: f64,
    /// LLM response-cache hit rate, 0.0 to 1.0 (not yet tracked; always 0).
    pub cache_hit_rate: f64,
    /// Current simulation tick.
    pub tick: u64,
    /// Current simulation time (RFC 3339).
    pub sim_time: String,
}

/// World change notification
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "change_type", rename_all = "snake_case")]
pub enum WorldChange {
    /// A node was added to the world graph.
    NodeAdded {
        /// Node ID.
        id: u64,
        /// X position, in world units.
        x: f32,
        /// Y position, in world units.
        y: f32,
        /// Node kind, e.g. a building or road type.
        kind: String,
    },
    /// A node was removed from the world graph.
    NodeRemoved {
        /// Node ID.
        id: u64,
    },
    /// An edge was added between two nodes.
    EdgeAdded {
        /// Source node ID.
        from: u64,
        /// Target node ID.
        to: u64,
    },
    /// An edge was removed.
    EdgeRemoved {
        /// Source node ID.
        from: u64,
        /// Target node ID.
        to: u64,
    },
}

/// Simulation status DTO
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimStatusDto {
    /// `"stopped"`, `"running"` or `"paused"`.
    pub status: String,
    /// Current simulation tick.
    pub tick: u64,
    /// Current simulation time (RFC 3339).
    pub time: String,
    /// Simulation speed multiplier (0.1 to 100.0).
    pub speed: f64,
    /// Number of agents in the simulation.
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
            x: if (old.x - new.x).abs() > 0.01 {
                Some(new.x)
            } else {
                None
            },
            y: if (old.y - new.y).abs() > 0.01 {
                Some(new.y)
            } else {
                None
            },
            state: if old.state != new.state {
                Some(new.state)
            } else {
                None
            },
            direction: if old.direction != new.direction {
                Some(new.direction)
            } else {
                None
            },
        };

        if delta.has_changes() {
            Some(delta)
        } else {
            None
        }
    }
}
