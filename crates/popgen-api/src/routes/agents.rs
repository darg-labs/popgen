//! Agent CRUD endpoints

use crate::state::AppState;
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use popgen_core::AgentId;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// GET /api/agents
pub async fn list(
    State(_state): State<AppState>,
    Query(params): Query<ListParams>,
) -> Json<ListResponse> {
    // TODO: Implement actual agent listing from simulation state
    Json(ListResponse {
        agents: vec![],
        total: 0,
        page: params.page,
        page_size: params.page_size,
    })
}

/// Query parameters for `GET /api/agents`.
#[derive(Deserialize)]
pub struct ListParams {
    /// 1-based page number (default 1).
    #[serde(default = "default_page")]
    page: u32,
    /// Agents per page (default 100).
    #[serde(default = "default_page_size")]
    page_size: u32,
    /// Free-text filter. Parsed but not applied yet.
    #[serde(default)]
    #[allow(dead_code)]
    filter: Option<String>,
}

fn default_page() -> u32 {
    1
}
fn default_page_size() -> u32 {
    100
}

/// Response of `GET /api/agents`: one page of agents.
#[derive(Serialize)]
pub struct ListResponse {
    agents: Vec<AgentSummary>,
    total: usize,
    page: u32,
    page_size: u32,
}

/// One agent in a listing: ID, name, location and state.
#[derive(Serialize)]
pub struct AgentSummary {
    id: AgentId,
    name: String,
    location: String,
    state: String,
}

/// GET /api/agents/:id
pub async fn get(
    State(_state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<AgentDetail>, StatusCode> {
    let _agent_id = AgentId(id);
    // TODO: Implement actual agent lookup
    Err(StatusCode::NOT_FOUND)
}

/// Full details of one agent: traits, needs, emotion and counts.
#[derive(Serialize)]
pub struct AgentDetail {
    id: AgentId,
    name: String,
    traits: TraitsDto,
    needs: NeedsDto,
    emotion: EmotionDto,
    location: String,
    relationships_count: usize,
    memories_count: usize,
}

/// Big Five personality traits, each 0.0 to 1.0.
#[derive(Serialize, Deserialize)]
pub struct TraitsDto {
    openness: f32,
    conscientiousness: f32,
    extraversion: f32,
    agreeableness: f32,
    neuroticism: f32,
}

/// Need levels, each 0.0 (unsatisfied) to 1.0 (satisfied).
#[derive(Serialize, Deserialize)]
pub struct NeedsDto {
    physiological: f32,
    safety: f32,
    social: f32,
    esteem: f32,
    financial: f32,
}

/// PAD emotional state (each axis -1.0 to 1.0) and a text label.
#[derive(Serialize, Deserialize)]
pub struct EmotionDto {
    pleasure: f32,
    arousal: f32,
    dominance: f32,
    description: String,
}

/// POST /api/agents
pub async fn create(
    State(_state): State<AppState>,
    Json(_payload): Json<CreateAgentRequest>,
) -> Result<Json<AgentDetail>, StatusCode> {
    // TODO: Implement agent creation
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// Body of `POST /api/agents`.
// The endpoint is a stub: the request is parsed and validated, but these
// fields are not used yet.
#[allow(dead_code)]
#[derive(Deserialize)]
pub struct CreateAgentRequest {
    name: String,
    template: Option<String>,
    location: Option<String>,
    traits: Option<TraitsDto>,
}

/// PUT /api/agents/:id
pub async fn update(
    State(_state): State<AppState>,
    Path(id): Path<Uuid>,
    Json(_payload): Json<UpdateAgentRequest>,
) -> Result<Json<AgentDetail>, StatusCode> {
    let _agent_id = AgentId(id);
    // TODO: Implement agent update
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// Body of `PUT /api/agents/:id`; omitted fields are left unchanged.
// The endpoint is a stub: the request is parsed and validated, but these
// fields are not used yet.
#[allow(dead_code)]
#[derive(Deserialize)]
pub struct UpdateAgentRequest {
    needs: Option<NeedsDto>,
    emotion: Option<EmotionDto>,
    location: Option<String>,
}

/// DELETE /api/agents/:id
pub async fn remove(
    State(_state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<StatusCode, StatusCode> {
    let _agent_id = AgentId(id);
    // TODO: Implement agent removal
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// GET /api/agents/:id/memories
pub async fn memories(
    State(_state): State<AppState>,
    Path(id): Path<Uuid>,
    Query(params): Query<MemoriesParams>,
) -> Result<Json<MemoriesResponse>, StatusCode> {
    let _agent_id = AgentId(id);
    let _ = params;
    // TODO: Implement memories lookup
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// Query parameters for `GET /api/agents/:id/memories` (page, limit, kind).
// The endpoint is a stub: the request is parsed and validated, but these
// fields are not used yet.
#[allow(dead_code)]
#[derive(Deserialize)]
pub struct MemoriesParams {
    #[serde(default = "default_page")]
    page: u32,
    #[serde(default = "default_memories_limit")]
    limit: u32,
    #[serde(default)]
    kind: Option<String>,
}

fn default_memories_limit() -> u32 {
    20
}

/// Response of `GET /api/agents/:id/memories`.
#[derive(Serialize)]
pub struct MemoriesResponse {
    memories: Vec<MemoryDto>,
    total: usize,
}

/// One memory: description, importance (0 to 10), kind and creation time.
#[derive(Serialize)]
pub struct MemoryDto {
    id: String,
    description: String,
    importance: f32,
    kind: String,
    created_at: String,
}

/// GET /api/agents/:id/relationships
pub async fn relationships(
    State(_state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<RelationshipsResponse>, StatusCode> {
    let _agent_id = AgentId(id);
    // TODO: Implement relationships lookup
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// Response of `GET /api/agents/:id/relationships`.
#[derive(Serialize)]
pub struct RelationshipsResponse {
    relationships: Vec<RelationshipDto>,
}

/// One relationship: trust and sentiment (-1.0 to 1.0), closeness (0.0 to 1.0).
#[derive(Serialize)]
pub struct RelationshipDto {
    other_id: AgentId,
    other_name: String,
    trust: f32,
    closeness: f32,
    sentiment: f32,
    kind: String,
}
