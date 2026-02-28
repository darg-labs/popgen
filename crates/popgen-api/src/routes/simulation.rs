//! Simulation control endpoints

use crate::state::{AppState, SimulationStatus};
use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use tracing::warn;

/// GET /api/simulation/status
pub async fn status(State(state): State<AppState>) -> Json<StatusResponse> {
    let sim = &state.simulation;
    Json(StatusResponse {
        status: *sim.status.read(),
        tick: *sim.tick.read(),
        time: sim.time.read().to_rfc3339(),
        speed: *sim.speed.read(),
        agent_count: *sim.agent_count.read(),
    })
}

#[derive(Serialize)]
pub struct StatusResponse {
    status: SimulationStatus,
    tick: u64,
    time: String,
    speed: f64,
    agent_count: usize,
}

/// POST /api/simulation/start
pub async fn start(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if let Some(ref handle) = state.runtime_handle {
        // Use runtime handle to start simulation
        handle
            .start()
            .await
            .map_err(|e| {
                warn!("Failed to start simulation: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    } else {
        // Fallback to local state for testing without runtime
        let sim = &state.simulation;
        let mut status = sim.status.write();

        if *status != SimulationStatus::Stopped {
            return Err(StatusCode::CONFLICT);
        }

        *status = SimulationStatus::Running;
    }

    Ok(Json(build_status_response(&state)))
}

/// POST /api/simulation/pause
pub async fn pause(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if let Some(ref handle) = state.runtime_handle {
        handle
            .pause()
            .await
            .map_err(|e| {
                warn!("Failed to pause simulation: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    } else {
        let sim = &state.simulation;
        let mut status = sim.status.write();

        if *status != SimulationStatus::Running {
            return Err(StatusCode::CONFLICT);
        }

        *status = SimulationStatus::Paused;
    }

    Ok(Json(build_status_response(&state)))
}

/// POST /api/simulation/resume
pub async fn resume(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if let Some(ref handle) = state.runtime_handle {
        handle
            .resume()
            .await
            .map_err(|e| {
                warn!("Failed to resume simulation: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    } else {
        let sim = &state.simulation;
        let mut status = sim.status.write();

        if *status != SimulationStatus::Paused {
            return Err(StatusCode::CONFLICT);
        }

        *status = SimulationStatus::Running;
    }

    Ok(Json(build_status_response(&state)))
}

/// POST /api/simulation/step
pub async fn step(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if let Some(ref handle) = state.runtime_handle {
        // Must be paused to step
        if !handle.is_paused() {
            return Err(StatusCode::CONFLICT);
        }

        handle
            .step()
            .await
            .map_err(|e| {
                warn!("Failed to step simulation: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    } else {
        let sim = &state.simulation;
        let status = sim.status.read();

        if *status != SimulationStatus::Paused {
            return Err(StatusCode::CONFLICT);
        }
        drop(status);

        // Fallback: just increment tick
        let mut tick = sim.tick.write();
        *tick += 1;
    }

    Ok(Json(build_status_response(&state)))
}

/// PUT /api/simulation/speed
pub async fn set_speed(
    State(state): State<AppState>,
    Json(payload): Json<SpeedRequest>,
) -> Result<Json<StatusResponse>, StatusCode> {
    if payload.speed < 0.1 || payload.speed > 100.0 {
        return Err(StatusCode::BAD_REQUEST);
    }

    if let Some(ref handle) = state.runtime_handle {
        handle
            .set_time_scale(payload.speed)
            .await
            .map_err(|e| {
                warn!("Failed to set time scale: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    }

    // Also update local state for API response
    let sim = &state.simulation;
    *sim.speed.write() = payload.speed;

    Ok(Json(build_status_response(&state)))
}

#[derive(Deserialize)]
pub struct SpeedRequest {
    speed: f64,
}

/// Helper to build status response from current state
fn build_status_response(state: &AppState) -> StatusResponse {
    let sim = &state.simulation;
    StatusResponse {
        status: *sim.status.read(),
        tick: *sim.tick.read(),
        time: sim.time.read().to_rfc3339(),
        speed: *sim.speed.read(),
        agent_count: *sim.agent_count.read(),
    }
}
