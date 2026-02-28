//! Event endpoints

use crate::state::{AppState, SimEvent, SimEventKind};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// GET /api/events
pub async fn list(
    State(_state): State<AppState>,
    Query(params): Query<EventsParams>,
) -> Json<EventsResponse> {
    let _ = params;
    // TODO: Implement actual event listing from event log
    Json(EventsResponse {
        events: vec![],
        total: 0,
    })
}

#[derive(Deserialize)]
pub struct EventsParams {
    #[serde(default = "default_limit")]
    limit: u32,
    #[serde(default)]
    before: Option<String>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    kind: Option<String>,
}

fn default_limit() -> u32 { 50 }

#[derive(Serialize)]
pub struct EventsResponse {
    events: Vec<EventDto>,
    total: usize,
}

#[derive(Serialize)]
pub struct EventDto {
    id: String,
    timestamp: String,
    kind: String,
    description: String,
    agents: Vec<String>,
    location: Option<u64>,
}

/// POST /api/events/inject
pub async fn inject(
    State(state): State<AppState>,
    Json(payload): Json<InjectEventRequest>,
) -> Result<Json<InjectEventResponse>, StatusCode> {
    let event = SimEvent {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        kind: match payload.kind.as_str() {
            "custom" => SimEventKind::Custom {
                name: payload.name.unwrap_or_else(|| "injected".to_string()),
                data: payload.data.unwrap_or(serde_json::Value::Null),
            },
            _ => return Err(StatusCode::BAD_REQUEST),
        },
        description: payload.description,
        agents: vec![], // TODO: Parse agent IDs
        location: payload.location.map(popgen_core::NodeId),
    };

    let event_id = event.id;
    state.broadcast_event(event);

    Ok(Json(InjectEventResponse {
        id: event_id.to_string(),
        status: "injected".to_string(),
    }))
}

#[derive(Deserialize)]
pub struct InjectEventRequest {
    kind: String,
    description: String,
    name: Option<String>,
    data: Option<serde_json::Value>,
    agents: Option<Vec<String>>,
    location: Option<u64>,
}

#[derive(Serialize)]
pub struct InjectEventResponse {
    id: String,
    status: String,
}
