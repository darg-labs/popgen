//! WebSocket connection handler

use crate::state::{AppState, ClientId, SimEvent, SimEventKind, SimulationStatus, SpatialAgent};
use crate::websocket::protocol::{
    AgentBrief, Channel, ClientMessage, InjectEventPayload, ServerMessage, SimCommand,
    ViewportBounds,
};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::IntoResponse,
};
use futures_util::{SinkExt, StreamExt};
use jiff::Timestamp;
use rstar::AABB;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{debug, error, info};
use uuid::Uuid;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// WebSocket upgrade handler
pub async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

/// Per-client streaming state
struct ClientStreamState {
    subscriptions: HashSet<Channel>,
    viewport: Option<ViewportBounds>,
    last_sent: HashMap<String, AgentBrief>,
    tracked_agent: Option<String>,
}

impl ClientStreamState {
    fn new() -> Self {
        Self {
            subscriptions: HashSet::new(),
            viewport: None,
            last_sent: HashMap::new(),
            tracked_agent: None,
        }
    }
}

/// Handle an established WebSocket connection
async fn handle_socket(socket: WebSocket, state: AppState) {
    let client_id = ClientId(Uuid::new_v4());
    info!("WebSocket connection established: {}", client_id.0);

    let (ws_sender, mut ws_receiver) = socket.split();
    let ws_sender = Arc::new(RwLock::new(ws_sender));

    // Client state
    let client_state = Arc::new(RwLock::new(ClientStreamState::new()));

    // Send welcome message
    let welcome = ServerMessage::Welcome {
        client_id: client_id.0.to_string(),
        server_version: VERSION.to_string(),
    };
    if let Err(e) = send_json(&ws_sender, &welcome).await {
        error!("Failed to send welcome message: {}", e);
        return;
    }

    // Subscribe to simulation events
    let mut event_rx = state.event_tx.subscribe();

    // Spawn viewport streaming task
    let ws_sender_clone = ws_sender.clone();
    let state_clone = state.clone();
    let client_state_clone = client_state.clone();
    let viewport_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(33)); // ~30 FPS
        loop {
            interval.tick().await;
            if let Err(e) =
                send_viewport_updates(&ws_sender_clone, &state_clone, &client_state_clone).await
            {
                debug!("Viewport streaming ended: {}", e);
                break;
            }
        }
    });

    // Forward simulation events
    let ws_sender_for_events = ws_sender.clone();
    let client_state_for_events = client_state.clone();
    let event_task = tokio::spawn(async move {
        while let Ok(event) = event_rx.recv().await {
            let cs = client_state_for_events.read().await;
            if cs.subscriptions.contains(&Channel::Events) {
                drop(cs);
                let event_dto = crate::websocket::protocol::SimEventDto {
                    id: event.id.to_string(),
                    timestamp: popgen_core::time::to_rfc3339(&event.timestamp),
                    kind: format!("{:?}", event.kind),
                    description: event.description,
                    agents: event.agents.iter().map(|a| a.0.to_string()).collect(),
                    location: event.location.map(|l| l.0),
                };
                let msg = ServerMessage::Event { event: event_dto };
                if send_json(&ws_sender_for_events, &msg).await.is_err() {
                    break;
                }
            }
        }
    });

    // Handle incoming messages
    let ws_sender_for_recv = ws_sender.clone();
    let state_for_recv = state.clone();
    let client_state_for_recv = client_state.clone();
    let recv_task = tokio::spawn(async move {
        while let Some(result) = ws_receiver.next().await {
            match result {
                Ok(Message::Text(text)) => {
                    if let Err(e) = handle_client_message(
                        &text,
                        &state_for_recv,
                        &client_state_for_recv,
                        &ws_sender_for_recv,
                    )
                    .await
                    {
                        error!("Error handling message: {}", e);
                        let _ = send_json(
                            &ws_sender_for_recv,
                            &ServerMessage::Error {
                                code: "message_error".to_string(),
                                message: e.to_string(),
                            },
                        )
                        .await;
                    }
                }
                Ok(Message::Binary(data)) => {
                    if let Ok(text) = String::from_utf8(data) {
                        let _ = handle_client_message(
                            &text,
                            &state_for_recv,
                            &client_state_for_recv,
                            &ws_sender_for_recv,
                        )
                        .await;
                    }
                }
                Ok(Message::Ping(_)) => {}
                Ok(Message::Pong(_)) => {}
                Ok(Message::Close(_)) => {
                    info!("Client requested close: {}", client_id.0);
                    break;
                }
                Err(e) => {
                    error!("WebSocket error: {}", e);
                    break;
                }
            }
        }
    });

    // Wait for any task to complete
    tokio::select! {
        _ = viewport_task => {},
        _ = recv_task => {},
        _ = event_task => {},
    }

    info!("WebSocket connection closed: {}", client_id.0);
}

/// Send viewport updates if subscribed
async fn send_viewport_updates(
    ws_sender: &Arc<RwLock<futures_util::stream::SplitSink<WebSocket, Message>>>,
    state: &AppState,
    client_state: &Arc<RwLock<ClientStreamState>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut cs = client_state.write().await;

    if !cs.subscriptions.contains(&Channel::Agents) {
        return Ok(());
    }

    let viewport = match &cs.viewport {
        Some(v) => v.clone(),
        None => return Ok(()),
    };

    // Query agents in viewport (scope ensures lock is dropped before any await)
    let agents: Vec<SpatialAgent> = {
        let spatial_index = state.spatial_index.read();
        let padding = 50.0;
        let envelope = AABB::from_corners(
            [viewport.x - padding, viewport.y - padding],
            [
                viewport.x + viewport.width + padding,
                viewport.y + viewport.height + padding,
            ],
        );
        spatial_index
            .locate_in_envelope(envelope)
            .cloned()
            .collect()
    };

    // Compute updates
    let mut full_updates = Vec::new();
    let mut current_ids: HashSet<String> = HashSet::new();

    for agent in agents {
        let id = agent.id.0.to_string();
        current_ids.insert(id.clone());

        let brief = AgentBrief {
            id: id.clone(),
            x: agent.x,
            y: agent.y,
            state: agent.state as u8,
            direction: agent.direction,
        };

        if !cs.last_sent.contains_key(&id) {
            // New agent in viewport
            full_updates.push(brief.clone());
        }
        cs.last_sent.insert(id, brief);
    }

    // Remove agents that left viewport
    cs.last_sent.retain(|id, _| current_ids.contains(id));

    // Send updates
    if !full_updates.is_empty() {
        let msg = ServerMessage::AgentUpdates {
            agents: full_updates,
            full: true,
        };
        send_json(ws_sender, &msg).await?;
    }

    Ok(())
}

/// Handle a client message
async fn handle_client_message(
    text: &str,
    state: &AppState,
    client_state: &Arc<RwLock<ClientStreamState>>,
    ws_sender: &Arc<RwLock<futures_util::stream::SplitSink<WebSocket, Message>>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let msg: ClientMessage = serde_json::from_str(text)?;

    match msg {
        ClientMessage::Subscribe { channels } => {
            debug!("Client subscribing to {:?}", channels);
            let mut cs = client_state.write().await;
            for channel in channels {
                cs.subscriptions.insert(channel);
            }
        }

        ClientMessage::Unsubscribe { channels } => {
            debug!("Client unsubscribing from {:?}", channels);
            let mut cs = client_state.write().await;
            for channel in channels {
                cs.subscriptions.remove(&channel);
            }
        }

        ClientMessage::Viewport { bounds } => {
            debug!(
                "Client updating viewport: ({}, {}) {}x{}",
                bounds.x, bounds.y, bounds.width, bounds.height
            );
            let mut cs = client_state.write().await;
            cs.viewport = Some(bounds);
            // Clear last sent to force full update
            cs.last_sent.clear();
        }

        ClientMessage::TrackAgent { agent_id } => {
            debug!("Client tracking agent {}", agent_id);
            let mut cs = client_state.write().await;
            cs.tracked_agent = Some(agent_id);
        }

        ClientMessage::UntrackAgent { agent_id } => {
            debug!("Client untracking agent {}", agent_id);
            let mut cs = client_state.write().await;
            if cs.tracked_agent.as_ref() == Some(&agent_id) {
                cs.tracked_agent = None;
            }
        }

        ClientMessage::InjectEvent { event } => {
            info!("Client injecting event: {}", event.description);
            let sim_event = create_sim_event(event)?;
            state.broadcast_event(sim_event);
        }

        ClientMessage::Command { cmd } => {
            info!("Client sending command: {:?}", cmd);
            handle_command(cmd, state, ws_sender).await?;
        }

        ClientMessage::Ping { timestamp } => {
            let pong = ServerMessage::Pong {
                timestamp,
                server_time: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis() as u64,
            };
            send_json(ws_sender, &pong).await?;
        }
    }

    Ok(())
}

/// Create a SimEvent from injection payload
fn create_sim_event(
    payload: InjectEventPayload,
) -> Result<SimEvent, Box<dyn std::error::Error + Send + Sync>> {
    Ok(SimEvent {
        id: Uuid::new_v4(),
        timestamp: Timestamp::now(),
        kind: match payload.kind.as_str() {
            "custom" => SimEventKind::Custom {
                name: payload.name.unwrap_or_else(|| "injected".to_string()),
                data: payload.data.unwrap_or(serde_json::Value::Null),
            },
            _ => {
                return Err(format!("Unknown event kind: {}", payload.kind).into());
            }
        },
        description: payload.description,
        agents: vec![], // TODO: Parse agent IDs
        location: payload.location.map(popgen_core::NodeId),
    })
}

/// Handle a simulation command
async fn handle_command(
    cmd: SimCommand,
    state: &AppState,
    ws_sender: &Arc<RwLock<futures_util::stream::SplitSink<WebSocket, Message>>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let sim = &state.simulation;

    match cmd {
        SimCommand::Pause => {
            let mut status = sim.status.write();
            if *status == SimulationStatus::Running {
                *status = SimulationStatus::Paused;
            }
        }
        SimCommand::Resume => {
            let mut status = sim.status.write();
            if *status == SimulationStatus::Paused {
                *status = SimulationStatus::Running;
            }
        }
        SimCommand::Step => {
            let status = sim.status.read();
            if *status == SimulationStatus::Paused {
                drop(status);
                let mut tick = sim.tick.write();
                *tick += 1;
            }
        }
        SimCommand::SetSpeed { speed } => {
            if (0.1..=100.0).contains(&speed) {
                *sim.speed.write() = speed;
            } else {
                send_json(
                    ws_sender,
                    &ServerMessage::Error {
                        code: "invalid_speed".to_string(),
                        message: "Speed must be between 0.1 and 100.0".to_string(),
                    },
                )
                .await?;
                return Ok(());
            }
        }
    }

    // Send status update
    let status = crate::websocket::protocol::SimStatusDto {
        status: format!("{:?}", *sim.status.read()).to_lowercase(),
        tick: *sim.tick.read(),
        time: popgen_core::time::to_rfc3339(&sim.time.read()),
        speed: *sim.speed.read(),
        agent_count: *sim.agent_count.read(),
    };
    send_json(ws_sender, &ServerMessage::Status { status }).await?;

    Ok(())
}

/// Send JSON message through the WebSocket
async fn send_json(
    sender: &Arc<RwLock<futures_util::stream::SplitSink<WebSocket, Message>>>,
    msg: &ServerMessage,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let json = serde_json::to_string(msg)?;
    let mut guard = sender.write().await;
    guard.send(Message::Text(json)).await?;
    Ok(())
}
