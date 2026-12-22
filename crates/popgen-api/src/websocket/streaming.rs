//! Delta streaming and batching logic

use crate::state::{AppState, ClientId, SimEvent};
use crate::websocket::protocol::{
    AgentBrief, AgentDelta, MetricsDto, ServerMessage, SimEventDto, SimStatusDto,
};
use crate::websocket::viewport::ViewportManager;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc, RwLock};

/// Outgoing message channel of each connected client.
type ClientSenders = Vec<(ClientId, mpsc::Sender<ServerMessage>)>;

/// Per-client channel subscriptions.
type ClientSubscriptions =
    std::collections::HashMap<ClientId, HashSet<crate::websocket::protocol::Channel>>;

/// Configuration for streaming behavior
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Target frame rate for updates
    pub target_fps: u32,
    /// Maximum agents to send in a single batch
    pub max_batch_size: usize,
    /// Whether to use binary encoding (MessagePack)
    pub binary_encoding: bool,
    /// Metrics update interval
    pub metrics_interval: Duration,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            target_fps: 30,
            max_batch_size: 1000,
            binary_encoding: true,
            metrics_interval: Duration::from_secs(1),
        }
    }
}

/// Manages streaming to all connected clients
pub struct StreamManager {
    config: StreamConfig,
    viewport_manager: Arc<RwLock<ViewportManager>>,
    state: AppState,
    /// Channels: (client_id, sender)
    client_senders: Arc<RwLock<ClientSenders>>,
    /// Which channels each client is subscribed to
    subscriptions: Arc<RwLock<ClientSubscriptions>>,
}

impl StreamManager {
    /// Create a stream manager with no registered clients.
    pub fn new(state: AppState, config: StreamConfig) -> Self {
        Self {
            config,
            viewport_manager: Arc::new(RwLock::new(ViewportManager::new())),
            state,
            client_senders: Arc::new(RwLock::new(Vec::new())),
            subscriptions: Arc::new(RwLock::new(std::collections::HashMap::new())),
        }
    }

    /// Register a client for streaming
    pub async fn register_client(&self, client_id: ClientId, sender: mpsc::Sender<ServerMessage>) {
        let mut senders = self.client_senders.write().await;
        senders.push((client_id, sender));

        let mut subs = self.subscriptions.write().await;
        subs.insert(client_id, HashSet::new());
    }

    /// Unregister a client
    pub async fn unregister_client(&self, client_id: &ClientId) {
        let mut senders = self.client_senders.write().await;
        senders.retain(|(id, _)| id != client_id);

        let mut subs = self.subscriptions.write().await;
        subs.remove(client_id);

        let mut vm = self.viewport_manager.write().await;
        vm.unsubscribe(client_id);
    }

    /// Update channel subscriptions for a client
    pub async fn update_subscriptions(
        &self,
        client_id: &ClientId,
        channels: Vec<crate::websocket::protocol::Channel>,
        subscribe: bool,
    ) {
        let mut subs = self.subscriptions.write().await;
        if let Some(client_subs) = subs.get_mut(client_id) {
            for channel in channels {
                if subscribe {
                    client_subs.insert(channel);
                } else {
                    client_subs.remove(&channel);
                }
            }
        }
    }

    /// Update viewport for a client
    pub async fn update_viewport(
        &self,
        client_id: ClientId,
        bounds: crate::websocket::protocol::ViewportBounds,
    ) {
        let mut vm = self.viewport_manager.write().await;
        vm.subscribe(client_id, bounds);
    }

    /// Check if a client is subscribed to a channel
    pub async fn is_subscribed(
        &self,
        client_id: &ClientId,
        channel: crate::websocket::protocol::Channel,
    ) -> bool {
        let subs = self.subscriptions.read().await;
        subs.get(client_id)
            .map(|s| s.contains(&channel))
            .unwrap_or(false)
    }

    /// Send message to a specific client
    pub async fn send_to_client(&self, client_id: &ClientId, msg: ServerMessage) {
        let senders = self.client_senders.read().await;
        for (id, sender) in senders.iter() {
            if id == client_id {
                let _ = sender.send(msg).await;
                break;
            }
        }
    }

    /// Broadcast message to all clients subscribed to a channel
    pub async fn broadcast_to_channel(
        &self,
        channel: crate::websocket::protocol::Channel,
        msg: ServerMessage,
    ) {
        let subs = self.subscriptions.read().await;
        let senders = self.client_senders.read().await;

        for (client_id, sender) in senders.iter() {
            if subs
                .get(client_id)
                .map(|s| s.contains(&channel))
                .unwrap_or(false)
            {
                let _ = sender.send(msg.clone()).await;
            }
        }
    }

    /// Run the streaming loop for viewport updates
    pub async fn run_viewport_streaming(self: Arc<Self>, mut shutdown: broadcast::Receiver<()>) {
        let frame_duration = Duration::from_millis(1000 / self.config.target_fps as u64);
        let mut last_metrics = Instant::now();

        loop {
            let start = Instant::now();

            tokio::select! {
                _ = shutdown.recv() => break,
                _ = tokio::time::sleep(frame_duration) => {
                    self.send_viewport_updates().await;

                    // Send metrics periodically
                    if last_metrics.elapsed() >= self.config.metrics_interval {
                        self.send_metrics_updates().await;
                        last_metrics = Instant::now();
                    }
                }
            }

            // Rate limiting
            let elapsed = start.elapsed();
            if elapsed < frame_duration {
                tokio::time::sleep(frame_duration - elapsed).await;
            }
        }
    }

    /// Send viewport updates to all subscribed clients
    async fn send_viewport_updates(&self) {
        let mut vm = self.viewport_manager.write().await;
        let senders = self.client_senders.read().await;

        // Compute every client's updates from one snapshot of the spatial
        // index. Its lock is synchronous, so release it before awaiting sends.
        let updates: Vec<(ClientId, Vec<AgentBrief>, Vec<AgentDelta>)> = {
            let spatial_index = self.state.spatial_index.read();
            vm.all_mut()
                .map(|sub| {
                    let agents = sub.query_agents(&spatial_index);
                    let (full_updates, deltas) = sub.compute_updates(agents);
                    (sub.client_id, full_updates, deltas)
                })
                .collect()
        };

        for (client_id, full_updates, deltas) in updates {
            // Find sender for this client
            let sender = senders
                .iter()
                .find(|(id, _)| id == &client_id)
                .map(|(_, s)| s);

            if let Some(sender) = sender {
                // Send full updates for new agents
                if !full_updates.is_empty() {
                    let chunks: Vec<Vec<AgentBrief>> = full_updates
                        .chunks(self.config.max_batch_size)
                        .map(|c| c.to_vec())
                        .collect();

                    for chunk in chunks {
                        let msg = ServerMessage::AgentUpdates {
                            agents: chunk,
                            full: true,
                        };
                        let _ = sender.send(msg).await;
                    }
                }

                // Send deltas for existing agents
                if !deltas.is_empty() {
                    let chunks: Vec<Vec<AgentDelta>> = deltas
                        .chunks(self.config.max_batch_size)
                        .map(|c| c.to_vec())
                        .collect();

                    for chunk in chunks {
                        let msg = ServerMessage::AgentDeltas { deltas: chunk };
                        let _ = sender.send(msg).await;
                    }
                }
            }
        }
    }

    /// Send metrics updates to subscribed clients
    async fn send_metrics_updates(&self) {
        let sim = &self.state.simulation;

        let metrics = MetricsDto {
            total_agents: *sim.agent_count.read(),
            active_agents: 0, // TODO: Track active
            events_per_second: *sim.events_per_second.read(),
            llm_calls_per_second: *sim.llm_calls_per_second.read(),
            cache_hit_rate: 0.0, // TODO: Track cache
            tick: *sim.tick.read(),
            sim_time: popgen_core::time::to_rfc3339(&sim.time.read()),
        };

        let msg = ServerMessage::Metrics { metrics };
        self.broadcast_to_channel(crate::websocket::protocol::Channel::Metrics, msg)
            .await;
    }

    /// Forward a simulation event to subscribed clients
    pub async fn forward_event(&self, event: SimEvent) {
        let event_dto = SimEventDto {
            id: event.id.to_string(),
            timestamp: popgen_core::time::to_rfc3339(&event.timestamp),
            kind: format!("{:?}", event.kind),
            description: event.description,
            agents: event.agents.iter().map(|a| a.0.to_string()).collect(),
            location: event.location.map(|l| l.0),
        };

        let msg = ServerMessage::Event { event: event_dto };
        self.broadcast_to_channel(crate::websocket::protocol::Channel::Events, msg)
            .await;
    }

    /// Send simulation status update to all clients
    pub async fn broadcast_status(&self) {
        let sim = &self.state.simulation;

        let status = SimStatusDto {
            status: format!("{:?}", *sim.status.read()).to_lowercase(),
            tick: *sim.tick.read(),
            time: popgen_core::time::to_rfc3339(&sim.time.read()),
            speed: *sim.speed.read(),
            agent_count: *sim.agent_count.read(),
        };

        let msg = ServerMessage::Status { status };

        // Status goes to all connected clients
        let senders = self.client_senders.read().await;
        for (_, sender) in senders.iter() {
            let _ = sender.send(msg.clone()).await;
        }
    }
}

/// Encoder for WebSocket messages
pub struct MessageEncoder {
    binary: bool,
}

impl MessageEncoder {
    /// Create an encoder: MessagePack if `binary`, otherwise JSON.
    pub fn new(binary: bool) -> Self {
        Self { binary }
    }

    /// Encode a server message
    pub fn encode(
        &self,
        msg: &ServerMessage,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
        if self.binary {
            // MessagePack encoding
            Ok(rmp_serde::to_vec(msg)?)
        } else {
            // JSON encoding
            Ok(serde_json::to_vec(msg)?)
        }
    }

    /// Decode a client message
    pub fn decode_client(
        &self,
        data: &[u8],
    ) -> Result<crate::websocket::protocol::ClientMessage, Box<dyn std::error::Error + Send + Sync>>
    {
        if self.binary {
            Ok(rmp_serde::from_slice(data)?)
        } else {
            Ok(serde_json::from_slice(data)?)
        }
    }
}
