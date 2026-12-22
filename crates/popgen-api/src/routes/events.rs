//! Event endpoints

use crate::state::{AppState, SimEvent, SimEventKind};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use jiff::Timestamp;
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

/// Query parameters for `GET /api/events`: `limit` (default 50), RFC 3339
/// `before` / `after` bounds and a `kind` filter.
// The endpoint is a stub: the request is parsed and validated, but these
// fields are not used yet.
#[allow(dead_code)]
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

fn default_limit() -> u32 {
    50
}

/// Response of `GET /api/events`.
#[derive(Serialize)]
pub struct EventsResponse {
    events: Vec<EventDto>,
    total: usize,
}

/// One simulation event: ID, RFC 3339 timestamp, kind, description,
/// involved agent IDs and optional world node.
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
        timestamp: Timestamp::now(),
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

/// Body of `POST /api/events/inject`. Only `kind = "custom"` is accepted.
#[derive(Deserialize)]
pub struct InjectEventRequest {
    kind: String,
    description: String,
    name: Option<String>,
    data: Option<serde_json::Value>,
    /// Involved agent IDs. Parsed but not attached to the event yet.
    #[allow(dead_code)]
    agents: Option<Vec<String>>,
    location: Option<u64>,
}

/// Response of `POST /api/events/inject`: the new event's ID and `"injected"`.
#[derive(Serialize)]
pub struct InjectEventResponse {
    id: String,
    status: String,
}
