//! Simulation control endpoints

use crate::state::{AppState, SimulationStatus};
use crate::state_machine::{SimulationState as SimStateMachine, StateEvent};
use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use tracing::warn;

/// GET /api/simulation/status
pub async fn status(State(state): State<AppState>) -> Json<StatusResponse> {
    let sim = &state.simulation;
    let state_machine = state.current_state();
    Json(StatusResponse {
        status: *sim.status.read(),
        state: state_machine,
        tick: *sim.tick.read(),
        time: sim.time.read().to_rfc3339(),
        speed: *sim.speed.read(),
        agent_count: *sim.agent_count.read(),
    })
}

#[derive(Serialize)]
pub struct StatusResponse {
    status: SimulationStatus,
    state: SimStateMachine,
    tick: u64,
    time: String,
    speed: f64,
    agent_count: usize,
}

/// POST /api/simulation/start
pub async fn start(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if !state.circuit_breaker.allow() {
        warn!("Circuit breaker open, rejecting start request");
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }

    // Validate state machine transition first
    if let Err(e) = state.transition_state(StateEvent::Start) {
        warn!("Invalid state transition on start: {}", e);
        state.circuit_breaker.record_failure();
        return Err(StatusCode::CONFLICT);
    }

    let result = if let Some(ref handle) = state.runtime_handle {
        handle
            .start()
            .await
            .map_err(|e| {
                warn!("Failed to start simulation: {}", e);
                let _ = state.transition_state(StateEvent::Error {
                    reason: format!("Start failed: {}", e),
                });
                StatusCode::INTERNAL_SERVER_ERROR
            })
    } else {
        let sim = &state.simulation;
        let mut status = sim.status.write();
        *status = SimulationStatus::Running;
        Ok(())
    };

    match result {
        Ok(_) => {
            state.circuit_breaker.record_success();
            let _ = state.transition_state(StateEvent::RuntimeReady);
            Ok(Json(build_status_response(&state)))
        }
        Err(code) => {
            state.circuit_breaker.record_failure();
            Err(code)
        }
    }
}

/// POST /api/simulation/pause
pub async fn pause(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if !state.circuit_breaker.allow() {
        warn!("Circuit breaker open, rejecting pause request");
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }

    if let Err(e) = state.transition_state(StateEvent::Pause) {
        warn!("Invalid state transition on pause: {}", e);
        state.circuit_breaker.record_failure();
        return Err(StatusCode::CONFLICT);
    }

    let result = if let Some(ref handle) = state.runtime_handle {
        handle
            .pause()
            .await
            .map_err(|e| {
                warn!("Failed to pause simulation: {}", e);
                let _ = state.transition_state(StateEvent::Error {
                    reason: format!("Pause failed: {}", e),
                });
                StatusCode::INTERNAL_SERVER_ERROR
            })
    } else {
        let sim = &state.simulation;
        let mut status = sim.status.write();
        *status = SimulationStatus::Paused;
        Ok(())
    };

    match result {
        Ok(_) => {
            state.circuit_breaker.record_success();
            let _ = state.transition_state(StateEvent::Pause);
            Ok(Json(build_status_response(&state)))
        }
        Err(code) => {
            state.circuit_breaker.record_failure();
            Err(code)
        }
    }
}

/// POST /api/simulation/resume
pub async fn resume(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    if let Err(e) = state.transition_state(StateEvent::Resume) {
        warn!("Invalid state transition on resume: {}", e);
        return Err(StatusCode::CONFLICT);
    }

    if let Some(ref handle) = state.runtime_handle {
        handle
            .resume()
            .await
            .map_err(|e| {
                warn!("Failed to resume simulation: {}", e);
                let _ = state.transition_state(StateEvent::Error {
                    reason: format!("Resume failed: {}", e),
                });
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
    } else {
        let sim = &state.simulation;
        let mut status = sim.status.write();
        *status = SimulationStatus::Running;
    }

    // Mark runtime ready after resume
    let _ = state.transition_state(StateEvent::RuntimeReady);

    Ok(Json(build_status_response(&state)))
}

/// POST /api/simulation/step
pub async fn step(State(state): State<AppState>) -> Result<Json<StatusResponse>, StatusCode> {
    let sm = state.current_state();
    if !sm.is_paused() && !sm.is_running() {
        return Err(StatusCode::CONFLICT);
    }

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

    // Record tick in state machine
    let current_tick = *state.simulation.tick.read();
    let _ = state.transition_state(StateEvent::Tick { tick: current_tick });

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
        state: state.current_state(),
        tick: *sim.tick.read(),
        time: sim.time.read().to_rfc3339(),
        speed: *sim.speed.read(),
        agent_count: *sim.agent_count.read(),
    }
}
