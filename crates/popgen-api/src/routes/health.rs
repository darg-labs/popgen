//! Health check endpoint

use crate::state::AppState;
use axum::{extract::State, Json};
use serde::Serialize;

/// GET /health
pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let sim = &state.simulation;
    let sm = state.current_state();
    let cb_stats = state.circuit_breaker.stats();

    Json(HealthResponse {
        status: "ok".to_string(),
        simulation: sm.clone().into(),
        tick: *sim.tick.read(),
        agent_count: *sim.agent_count.read(),
        speed: *sim.speed.read(),
        circuit: CircuitHealth {
            state: format!("{:?}", cb_stats.state),
            failures: cb_stats.failure_count,
            successes: cb_stats.success_count,
        },
    })
}

/// Response of the health endpoint: server status, simulation status, tick,
/// agent count, speed and circuit-breaker state.
#[derive(Serialize)]
pub struct HealthResponse {
    status: String,
    simulation: crate::state::SimulationStatus,
    tick: u64,
    agent_count: usize,
    speed: f64,
    circuit: CircuitHealth,
}

/// Circuit-breaker state with its consecutive failure and success counts.
#[derive(Serialize)]
pub struct CircuitHealth {
    state: String,
    failures: u32,
    successes: u32,
}
