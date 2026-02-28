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
    let _ = params;
    Json(ListResponse {
        agents: vec![],
        total: 0,
        page: 1,
        page_size: 100,
    })
}

#[derive(Deserialize)]
pub struct ListParams {
    #[serde(default = "default_page")]
    page: u32,
    #[serde(default = "default_page_size")]
    page_size: u32,
    #[serde(default)]
    filter: Option<String>,
}

fn default_page() -> u32 { 1 }
fn default_page_size() -> u32 { 100 }

#[derive(Serialize)]
pub struct ListResponse {
    agents: Vec<AgentSummary>,
    total: usize,
    page: u32,
    page_size: u32,
}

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

#[derive(Serialize, Deserialize)]
pub struct TraitsDto {
    openness: f32,
    conscientiousness: f32,
    extraversion: f32,
    agreeableness: f32,
    neuroticism: f32,
}

#[derive(Serialize, Deserialize)]
pub struct NeedsDto {
    physiological: f32,
    safety: f32,
    social: f32,
    esteem: f32,
    financial: f32,
}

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

#[derive(Deserialize)]
pub struct MemoriesParams {
    #[serde(default = "default_page")]
    page: u32,
    #[serde(default = "default_memories_limit")]
    limit: u32,
    #[serde(default)]
    kind: Option<String>,
}

fn default_memories_limit() -> u32 { 20 }

#[derive(Serialize)]
pub struct MemoriesResponse {
    memories: Vec<MemoryDto>,
    total: usize,
}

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

#[derive(Serialize)]
pub struct RelationshipsResponse {
    relationships: Vec<RelationshipDto>,
}

#[derive(Serialize)]
pub struct RelationshipDto {
    other_id: AgentId,
    other_name: String,
    trust: f32,
    closeness: f32,
    sentiment: f32,
    kind: String,
}
