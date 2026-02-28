//! World/graph endpoints

use crate::state::{AppState, Viewport};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use popgen_core::NodeId;
use serde::{Deserialize, Serialize};

/// GET /api/world/graph
pub async fn graph(State(_state): State<AppState>) -> Json<GraphResponse> {
    // TODO: Implement actual graph data
    Json(GraphResponse {
        nodes: vec![],
        edges: vec![],
    })
}

#[derive(Serialize)]
pub struct GraphResponse {
    nodes: Vec<NodeDto>,
    edges: Vec<EdgeDto>,
}

#[derive(Serialize)]
pub struct NodeDto {
    id: u64,
    x: f32,
    y: f32,
    kind: String,
    name: Option<String>,
    capacity: u32,
}

#[derive(Serialize)]
pub struct EdgeDto {
    from: u64,
    to: u64,
    distance: f32,
    travel_mode: String,
}

/// GET /api/world/nodes/:id
pub async fn node(
    State(_state): State<AppState>,
    Path(id): Path<u64>,
) -> Result<Json<NodeDetailResponse>, StatusCode> {
    let _node_id = NodeId(id);
    // TODO: Implement node detail lookup
    Err(StatusCode::NOT_FOUND)
}

#[derive(Serialize)]
pub struct NodeDetailResponse {
    id: u64,
    x: f32,
    y: f32,
    kind: String,
    name: Option<String>,
    capacity: u32,
    current_agents: Vec<String>,
    connected_nodes: Vec<u64>,
}

/// GET /api/world/viewport
pub async fn viewport(
    State(state): State<AppState>,
    Query(params): Query<ViewportParams>,
) -> Json<ViewportResponse> {
    let viewport = Viewport {
        x: params.x,
        y: params.y,
        width: params.width,
        height: params.height,
        zoom: params.zoom.unwrap_or(1.0),
    };

    let agents = state.query_viewport(&viewport);

    Json(ViewportResponse {
        agents: agents.into_iter().map(|a| ViewportAgent {
            id: a.id.0.to_string(),
            x: a.x,
            y: a.y,
            state: format!("{:?}", a.state).to_lowercase(),
            direction: a.direction,
        }).collect(),
        viewport: ViewportDto {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
        },
    })
}

#[derive(Deserialize)]
pub struct ViewportParams {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    zoom: Option<f32>,
}

#[derive(Serialize)]
pub struct ViewportResponse {
    agents: Vec<ViewportAgent>,
    viewport: ViewportDto,
}

#[derive(Serialize)]
pub struct ViewportAgent {
    id: String,
    x: f32,
    y: f32,
    state: String,
    direction: u8,
}

#[derive(Serialize)]
pub struct ViewportDto {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}
