//! Metrics endpoints

use crate::state::{AppState, Metrics};
use axum::{extract::State, Json};
use serde::Serialize;

/// GET /api/metrics
pub async fn current(State(state): State<AppState>) -> Json<Metrics> {
    let sim = &state.simulation;
    Json(Metrics {
        total_agents: *sim.agent_count.read(),
        active_agents: 0, // TODO: Track active agents
        events_per_second: *sim.events_per_second.read(),
        llm_calls_per_second: *sim.llm_calls_per_second.read(),
        cache_hit_rate: 0.0,   // TODO: Track cache hits
        memory_bytes: 0,       // TODO: Track memory usage
        tick_duration_ms: 0.0, // TODO: Track tick duration
    })
}

/// GET /api/metrics/performance
pub async fn performance(State(_state): State<AppState>) -> Json<PerformanceMetrics> {
    // TODO: Implement actual performance metrics collection
    Json(PerformanceMetrics {
        cpu_usage_percent: 0.0,
        memory_usage_mb: 0.0,
        tick_latency_p50_ms: 0.0,
        tick_latency_p99_ms: 0.0,
        ws_connections: 0,
        ws_messages_per_second: 0.0,
        llm_queue_depth: 0,
        llm_latency_p50_ms: 0.0,
        llm_latency_p99_ms: 0.0,
    })
}

/// Response of the performance-metrics endpoint: CPU and memory use, tick and
/// LLM latency percentiles (ms), WebSocket and LLM queue load.
#[derive(Serialize)]
pub struct PerformanceMetrics {
    cpu_usage_percent: f64,
    memory_usage_mb: f64,
    tick_latency_p50_ms: f64,
    tick_latency_p99_ms: f64,
    ws_connections: usize,
    ws_messages_per_second: f64,
    llm_queue_depth: usize,
    llm_latency_p50_ms: f64,
    llm_latency_p99_ms: f64,
}
