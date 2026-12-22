//! Shared application state between simulation and API

use crate::circuit::CircuitBreaker;
use crate::state_machine::{SimulationState as SimStateMachine, StateEvent};
use dashmap::DashMap;
use parking_lot::RwLock;
use popgen_core::{AgentId, NodeId};
use popgen_runtime::RuntimeHandle;
use rstar::{RTree, RTreeObject, AABB};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::broadcast;
use uuid::Uuid;

/// Shared application state
#[derive(Clone)]
pub struct AppState {
    /// Simulation state machine
    pub simulation: Arc<SimulationState>,
    /// Connected WebSocket clients
    pub clients: Arc<DashMap<ClientId, ClientState>>,
    /// Event broadcast channel
    pub event_tx: broadcast::Sender<SimEvent>,
    /// Agent spatial index for viewport queries
    pub spatial_index: Arc<RwLock<RTree<SpatialAgent>>>,
    /// Runtime handle for controlling the simulation
    pub runtime_handle: Option<RuntimeHandle>,
    /// Circuit breaker for protecting downstream calls
    pub circuit_breaker: Arc<CircuitBreaker>,
}

impl AppState {
    /// Create a new app state
    pub fn new() -> Self {
        let (event_tx, _) = broadcast::channel(10000);
        Self {
            simulation: Arc::new(SimulationState::default()),
            clients: Arc::new(DashMap::new()),
            event_tx,
            spatial_index: Arc::new(RwLock::new(RTree::new())),
            runtime_handle: None,
            circuit_breaker: Arc::new(CircuitBreaker::new()),
        }
    }

    /// Create app state with runtime handle
    pub fn with_runtime(handle: RuntimeHandle) -> Self {
        let (event_tx, _) = broadcast::channel(10000);
        Self {
            simulation: Arc::new(SimulationState::default()),
            clients: Arc::new(DashMap::new()),
            event_tx,
            spatial_index: Arc::new(RwLock::new(RTree::new())),
            runtime_handle: Some(handle),
            circuit_breaker: Arc::new(CircuitBreaker::new()),
        }
    }

    /// Broadcast an event to all subscribed clients
    pub fn broadcast_event(&self, event: SimEvent) {
        let _ = self.event_tx.send(event);
    }

    /// Query agents within a viewport
    pub fn query_viewport(&self, viewport: &Viewport) -> Vec<SpatialAgent> {
        let index = self.spatial_index.read();
        let envelope = AABB::from_corners(
            [viewport.x, viewport.y],
            [viewport.x + viewport.width, viewport.y + viewport.height],
        );
        index.locate_in_envelope(envelope).cloned().collect()
    }

    /// Attempt a state transition via the state machine
    pub fn transition_state(
        &self,
        event: StateEvent,
    ) -> Result<(), crate::state_machine::StateError> {
        self.simulation.state_machine.write().transition(event)
    }

    /// Get the current state machine state
    pub fn current_state(&self) -> SimStateMachine {
        self.simulation.state_machine.read().clone()
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

/// Simulation state
#[derive(Debug, Default)]
pub struct SimulationState {
    /// Current status (legacy, kept for serialization compatibility)
    pub status: RwLock<SimulationStatus>,
    /// Formal state machine
    pub state_machine: RwLock<SimStateMachine>,
    /// Current tick
    pub tick: RwLock<u64>,
    /// Simulation time
    pub time: RwLock<jiff::Timestamp>,
    /// Time scale (simulation speed)
    pub speed: RwLock<f64>,
    /// Total agent count
    pub agent_count: RwLock<usize>,
    /// Events per second
    pub events_per_second: RwLock<f64>,
    /// LLM calls per second
    pub llm_calls_per_second: RwLock<f64>,
}

/// Simulation status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SimulationStatus {
    /// Simulation is stopped (not started)
    #[default]
    Stopped,
    /// Simulation is running
    Running,
    /// Simulation is paused
    Paused,
}

impl From<crate::state_machine::SimulationState> for SimulationStatus {
    fn from(state: crate::state_machine::SimulationState) -> Self {
        use crate::state_machine::SimulationState as Sm;
        match state {
            Sm::Stopped => SimulationStatus::Stopped,
            Sm::Starting { .. } => SimulationStatus::Running,
            Sm::Running { .. } => SimulationStatus::Running,
            Sm::Pausing { .. } => SimulationStatus::Paused,
            Sm::Paused { .. } => SimulationStatus::Paused,
            Sm::Resuming => SimulationStatus::Running,
            Sm::ShuttingDown { .. } => SimulationStatus::Stopped,
            Sm::Error { .. } => SimulationStatus::Stopped,
        }
    }
}

/// Client ID
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClientId(pub Uuid);

impl ClientId {
    /// Create a new random client ID
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for ClientId {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-client state
#[derive(Debug)]
pub struct ClientState {
    /// Client ID
    pub id: ClientId,
    /// Subscribed channels
    pub subscriptions: Vec<Channel>,
    /// Current viewport
    pub viewport: Option<Viewport>,
    /// Tracked agent (for detailed updates)
    pub tracked_agent: Option<AgentId>,
    /// Last sent agent states (for delta compression)
    pub last_sent: DashMap<AgentId, AgentBrief>,
}

impl ClientState {
    /// Create a new client state
    pub fn new(id: ClientId) -> Self {
        Self {
            id,
            subscriptions: Vec::new(),
            viewport: None,
            tracked_agent: None,
            last_sent: DashMap::new(),
        }
    }
}

/// Subscription channels
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    /// Agent position updates
    Agents,
    /// Simulation events
    Events,
    /// Metrics updates
    Metrics,
    /// World/graph changes
    World,
}

/// Viewport bounds
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Viewport {
    /// X coordinate (world units)
    pub x: f32,
    /// Y coordinate (world units)
    pub y: f32,
    /// Width (world units)
    pub width: f32,
    /// Height (world units)
    pub height: f32,
    /// Zoom level
    pub zoom: f32,
}

/// Compact agent representation for streaming
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBrief {
    /// Agent ID
    pub id: AgentId,
    /// X position
    pub x: f32,
    /// Y position
    pub y: f32,
    /// State icon (for rendering)
    pub state: AgentStateIcon,
    /// Direction (0-7 for 8 directions)
    pub direction: u8,
}

/// Agent state for icon rendering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
#[derive(Default)]
pub enum AgentStateIcon {
    /// Idle/standing
    #[default]
    Idle = 0,
    /// Walking
    Walking = 1,
    /// Working
    Working = 2,
    /// Talking
    Talking = 3,
    /// Sleeping
    Sleeping = 4,
    /// Eating
    Eating = 5,
    /// Stressed
    Stressed = 6,
    /// Happy
    Happy = 7,
}

/// Delta update for an agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDelta {
    /// Agent ID
    pub id: AgentId,
    /// New X position (if changed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    /// New Y position (if changed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    /// New state (if changed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<AgentStateIcon>,
    /// New direction (if changed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<u8>,
}

/// Spatial agent for R-tree indexing
#[derive(Debug, Clone)]
pub struct SpatialAgent {
    /// Agent ID
    pub id: AgentId,
    /// X position
    pub x: f32,
    /// Y position
    pub y: f32,
    /// State icon
    pub state: AgentStateIcon,
    /// Direction
    pub direction: u8,
}

impl RTreeObject for SpatialAgent {
    type Envelope = AABB<[f32; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_point([self.x, self.y])
    }
}

impl From<&SpatialAgent> for AgentBrief {
    fn from(agent: &SpatialAgent) -> Self {
        Self {
            id: agent.id,
            x: agent.x,
            y: agent.y,
            state: agent.state,
            direction: agent.direction,
        }
    }
}

/// Simulation event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimEvent {
    /// Event ID
    pub id: Uuid,
    /// Timestamp (serialized as RFC 3339 in UTC)
    #[serde(with = "popgen_core::time::rfc3339")]
    pub timestamp: jiff::Timestamp,
    /// Event kind
    pub kind: SimEventKind,
    /// Description
    pub description: String,
    /// Related agent IDs
    pub agents: Vec<AgentId>,
    /// Location (if applicable)
    pub location: Option<NodeId>,
}

/// Event kinds
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SimEventKind {
    /// Agent moved
    Movement {
        /// Node the agent left.
        from: NodeId,
        /// Node the agent moved to.
        to: NodeId,
    },
    /// Conversation started
    ConversationStart {
        /// Agents taking part.
        participants: Vec<AgentId>,
    },
    /// Conversation ended
    ConversationEnd {
        /// Agents that took part.
        participants: Vec<AgentId>,
    },
    /// Agent state changed
    StateChange {
        /// The agent whose state changed.
        agent: AgentId,
        /// Description of the change.
        change: String,
    },
    /// Agent spawned
    Spawn {
        /// The new agent.
        agent: AgentId,
    },
    /// Agent died
    Death {
        /// The agent that died.
        agent: AgentId,
        /// Cause of death.
        cause: String,
    },
    /// Custom event
    Custom {
        /// Event name.
        name: String,
        /// Arbitrary JSON payload.
        data: serde_json::Value,
    },
}

/// Metrics snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    /// Total agents
    pub total_agents: usize,
    /// Active agents (doing something)
    pub active_agents: usize,
    /// Events per second
    pub events_per_second: f64,
    /// LLM calls per second
    pub llm_calls_per_second: f64,
    /// Cache hit rate
    pub cache_hit_rate: f64,
    /// Memory usage (bytes)
    pub memory_bytes: u64,
    /// Tick processing time (ms)
    pub tick_duration_ms: f64,
}
