//! Bridge module - connects runtime StateSync callbacks to API AppState
//!
//! This module provides factory functions that create callbacks for the runtime's
//! StateSync to push data into the API's AppState.

use crate::state::{
    AgentStateIcon, AppState, SimEvent, SimEventKind, SimulationStatus, SpatialAgent,
};
use popgen_runtime::event::EventEnvelope;
use popgen_runtime::state::{
    EventSyncCallback, SimulationStatus as RuntimeStatus, SpatialAgentData, SpatialSyncCallback,
    StatusSyncCallback,
};
use rstar::RTree;

/// Convert runtime status to API status
fn convert_status(status: RuntimeStatus) -> SimulationStatus {
    match status {
        RuntimeStatus::Stopped => SimulationStatus::Stopped,
        RuntimeStatus::Running => SimulationStatus::Running,
        RuntimeStatus::Paused => SimulationStatus::Paused,
    }
}

/// Convert runtime state_icon (u8) to API AgentStateIcon
fn convert_state_icon(icon: u8) -> AgentStateIcon {
    match icon {
        0 => AgentStateIcon::Idle,
        1 => AgentStateIcon::Walking,
        2 => AgentStateIcon::Working,
        3 => AgentStateIcon::Talking,
        4 => AgentStateIcon::Sleeping,
        5 => AgentStateIcon::Eating,
        6 => AgentStateIcon::Stressed,
        7 => AgentStateIcon::Happy,
        _ => AgentStateIcon::Idle,
    }
}

/// Create a spatial sync callback that updates the AppState's R-tree
///
/// This callback is called by the runtime on each tick to sync agent positions
/// to the API's spatial index for viewport queries.
pub fn create_spatial_callback(app_state: AppState) -> SpatialSyncCallback {
    Box::new(move |agents: Vec<SpatialAgentData>| {
        let spatial_agents: Vec<SpatialAgent> = agents
            .into_iter()
            .map(|a| SpatialAgent {
                id: a.id,
                x: a.x,
                y: a.y,
                state: convert_state_icon(a.state_icon),
                direction: a.direction,
            })
            .collect();

        // Rebuild R-tree with new positions (bulk_load is efficient)
        *app_state.spatial_index.write() = RTree::bulk_load(spatial_agents);
    })
}

/// Create a status sync callback that updates the AppState's simulation status
///
/// This callback is called by the runtime when simulation status changes or on each tick
/// to keep the API's view of simulation state in sync.
pub fn create_status_callback(app_state: AppState) -> StatusSyncCallback {
    Box::new(move |status, tick, time| {
        let sim = &app_state.simulation;
        *sim.status.write() = convert_status(status);
        *sim.tick.write() = tick;
        *sim.time.write() = time;
    })
}

/// Create an event sync callback that broadcasts events to WebSocket clients
///
/// This callback is called by the runtime when simulation events occur,
/// converting them to API events and broadcasting to all connected clients.
pub fn create_event_callback(app_state: AppState) -> EventSyncCallback {
    Box::new(move |envelope: EventEnvelope| {
        // Extract affected agents from the event
        let affected_agents = extract_affected_agents(&envelope.event);

        let event = SimEvent {
            id: uuid::Uuid::new_v4(),
            timestamp: jiff::Timestamp::now(),
            kind: SimEventKind::Custom {
                name: format!("{:?}", envelope.event),
                data: serde_json::Value::Null,
            },
            description: format!("Event at tick {}", envelope.tick),
            agents: affected_agents,
            location: None,
        };
        app_state.broadcast_event(event);
    })
}

/// Extract affected agent IDs from an event
fn extract_affected_agents(event: &popgen_core::AnyEvent) -> Vec<popgen_core::AgentId> {
    use popgen_core::AnyEvent;
    match event {
        AnyEvent::Movement { agent_id, .. } => vec![*agent_id],
        AnyEvent::Death { agent_id, .. } => vec![*agent_id],
        AnyEvent::Birth { agent_id, .. } => vec![*agent_id],
        AnyEvent::EmotionChange { agent_id, .. } => vec![*agent_id],
        AnyEvent::NeedChange { agent_id, .. } => vec![*agent_id],
        AnyEvent::ActivityChange { agent_id, .. } => vec![*agent_id],
        AnyEvent::MemoryCreated { agent_id, .. } => vec![*agent_id],
        AnyEvent::RelationshipChange {
            agent_a, agent_b, ..
        } => vec![*agent_a, *agent_b],
        AnyEvent::ConversationStart { participants, .. } => participants.clone(),
        AnyEvent::ConversationEnd { participants, .. } => participants.clone(),
        AnyEvent::PluginEvent {
            affected_agents, ..
        } => affected_agents.clone(),
    }
}
