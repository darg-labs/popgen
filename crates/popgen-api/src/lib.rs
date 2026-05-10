//! PopGen API - REST API and WebSocket server with embedded UI
//!
//! This crate provides:
//! - REST API for simulation control and data access
//! - WebSocket streaming for real-time updates
//! - Embedded PixiJS isometric frontend
//! - Viewport-based agent streaming with delta compression

#![warn(missing_docs)]

pub mod bridge;
pub mod circuit;
pub mod embedded;
pub mod routes;
pub mod server;
pub mod state;
pub mod state_machine;
pub mod websocket;

pub use server::Server;
pub use state::AppState;
