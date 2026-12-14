//! Axum HTTP/WebSocket server

use crate::embedded::static_handler;
use crate::routes;
use crate::state::AppState;
use crate::websocket::handler::ws_handler;
use axum::{
    routing::{delete, get, post, put},
    Router,
};
use std::net::SocketAddr;
use tower_http::{
    compression::CompressionLayer,
    cors::{Any, CorsLayer},
    trace::TraceLayer,
};
use tracing::info;

/// PopGen API server
pub struct Server {
    state: AppState,
    bind_addr: SocketAddr,
}

impl Server {
    /// Create a new server with the given state and bind address
    pub fn new(state: AppState, bind_addr: SocketAddr) -> Self {
        Self { state, bind_addr }
    }

    /// Build the Axum router
    pub fn router(&self) -> Router {
        // API routes
        let api_routes = Router::new()
            // Simulation control
            .route("/simulation/status", get(routes::simulation::status))
            .route("/simulation/start", post(routes::simulation::start))
            .route("/simulation/pause", post(routes::simulation::pause))
            .route("/simulation/resume", post(routes::simulation::resume))
            .route("/simulation/step", post(routes::simulation::step))
            .route("/simulation/speed", put(routes::simulation::set_speed))
            // Agents
            .route("/agents", get(routes::agents::list))
            .route("/agents", post(routes::agents::create))
            .route("/agents/:id", get(routes::agents::get))
            .route("/agents/:id", put(routes::agents::update))
            .route("/agents/:id", delete(routes::agents::remove))
            .route("/agents/:id/memories", get(routes::agents::memories))
            .route(
                "/agents/:id/relationships",
                get(routes::agents::relationships),
            )
            // World
            .route("/world/graph", get(routes::world::graph))
            .route("/world/nodes/:id", get(routes::world::node))
            .route("/world/viewport", get(routes::world::viewport))
            // Events
            .route("/events", get(routes::events::list))
            .route("/events/inject", post(routes::events::inject))
            // Metrics
            .route("/metrics", get(routes::metrics::current))
            .route("/metrics/performance", get(routes::metrics::performance));

        // WebSocket route
        let ws_route = Router::new().route("/ws", get(ws_handler));

        // Combine routes
        Router::new()
            .route("/health", get(routes::health::health))
            .nest("/api", api_routes)
            .merge(ws_route)
            .fallback(static_handler)
            .layer(CompressionLayer::new())
            .layer(
                CorsLayer::new()
                    .allow_origin(Any)
                    .allow_methods(Any)
                    .allow_headers(Any),
            )
            .layer(TraceLayer::new_for_http())
            .with_state(self.state.clone())
    }

    /// Run the server
    pub async fn run(self) -> Result<(), std::io::Error> {
        let router = self.router();

        info!("Starting PopGen API server on {}", self.bind_addr);
        info!("  API: http://{}/api", self.bind_addr);
        info!("  WebSocket: ws://{}/ws", self.bind_addr);
        info!("  UI: http://{}/", self.bind_addr);

        let listener = tokio::net::TcpListener::bind(self.bind_addr).await?;
        axum::serve(listener, router).await
    }
}

/// Configuration for the server
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Bind address
    pub bind: SocketAddr,
    /// Enable CORS for all origins
    pub cors_permissive: bool,
    /// Enable gzip compression
    pub compression: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: ([127, 0, 0, 1], 8080).into(),
            cors_permissive: true,
            compression: true,
        }
    }
}
