//! Event bus for simulation event broadcasting

use parking_lot::RwLock;
use popgen_core::AnyEvent;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::broadcast;
use tracing::{debug, trace};

/// Event bus configuration
#[derive(Debug, Clone)]
pub struct EventBusConfig {
    /// Broadcast channel capacity
    pub broadcast_capacity: usize,
    /// History buffer size (for late subscribers)
    pub history_size: usize,
}

impl Default for EventBusConfig {
    fn default() -> Self {
        Self {
            broadcast_capacity: 1024,
            history_size: 100,
        }
    }
}

/// Event wrapper with metadata
#[derive(Debug, Clone)]
pub struct EventEnvelope {
    /// Unique event ID
    pub id: u64,
    /// Tick when event occurred
    pub tick: u64,
    /// The actual event
    pub event: AnyEvent,
}

/// Event bus for broadcasting events to subscribers
pub struct EventBus {
    /// Broadcast sender
    sender: broadcast::Sender<EventEnvelope>,

    /// Event counter for unique IDs
    counter: AtomicU64,

    /// Current tick (updated by scheduler)
    current_tick: AtomicU64,

    /// Recent event history
    history: RwLock<VecDeque<EventEnvelope>>,

    /// History capacity
    history_size: usize,

    /// Total events published
    total_published: AtomicU64,
}

impl EventBus {
    /// Create a new event bus
    pub fn new(config: EventBusConfig) -> Self {
        let (sender, _) = broadcast::channel(config.broadcast_capacity);

        Self {
            sender,
            counter: AtomicU64::new(0),
            current_tick: AtomicU64::new(0),
            history: RwLock::new(VecDeque::with_capacity(config.history_size)),
            history_size: config.history_size,
            total_published: AtomicU64::new(0),
        }
    }

    /// Subscribe to events
    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.sender.subscribe()
    }

    /// Publish an event
    pub fn publish(&self, event: AnyEvent) {
        let envelope = EventEnvelope {
            id: self.counter.fetch_add(1, Ordering::Relaxed),
            tick: self.current_tick.load(Ordering::Relaxed),
            event,
        };

        // Add to history
        {
            let mut history = self.history.write();
            history.push_back(envelope.clone());
            while history.len() > self.history_size {
                history.pop_front();
            }
        }

        // Broadcast (ignore errors - means no active receivers)
        let _ = self.sender.send(envelope);
        self.total_published.fetch_add(1, Ordering::Relaxed);

        trace!("Published event");
    }

    /// Publish multiple events
    pub fn publish_batch(&self, events: impl IntoIterator<Item = AnyEvent>) {
        for event in events {
            self.publish(event);
        }
    }

    /// Update current tick
    pub fn set_tick(&self, tick: u64) {
        self.current_tick.store(tick, Ordering::Relaxed);
    }

    /// Get recent event history
    pub fn history(&self) -> Vec<EventEnvelope> {
        self.history.read().iter().cloned().collect()
    }

    /// Get history since a specific event ID
    pub fn history_since(&self, event_id: u64) -> Vec<EventEnvelope> {
        self.history
            .read()
            .iter()
            .filter(|e| e.id > event_id)
            .cloned()
            .collect()
    }

    /// Get total events published
    pub fn total_published(&self) -> u64 {
        self.total_published.load(Ordering::Relaxed)
    }

    /// Get number of active subscribers
    pub fn subscriber_count(&self) -> usize {
        self.sender.receiver_count()
    }

    /// Clear history
    pub fn clear_history(&self) {
        self.history.write().clear();
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(EventBusConfig::default())
    }
}

/// Shared event bus handle
pub type SharedEventBus = Arc<EventBus>;

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;
    use uuid::Uuid;

    #[tokio::test]
    async fn test_event_bus_publish_subscribe() {
        let bus = EventBus::default();
        let mut receiver = bus.subscribe();

        let agent_id = AgentId(Uuid::new_v4());
        let event = AnyEvent::Death {
            agent_id,
            cause: "test".to_string(),
        };

        bus.publish(event.clone());

        let received = receiver.recv().await.unwrap();
        assert_eq!(received.id, 0);
        assert!(matches!(received.event, AnyEvent::Death { .. }));
    }

    #[test]
    fn test_event_bus_history() {
        let config = EventBusConfig {
            broadcast_capacity: 16,
            history_size: 5,
        };
        let bus = EventBus::new(config);

        // Publish more events than history size
        for i in 0..10 {
            let agent_id = AgentId(Uuid::new_v4());
            bus.publish(AnyEvent::Movement {
                agent_id,
                from: None,
                to: Some(popgen_core::NodeId(i)),
            });
        }

        // History should only contain last 5
        let history = bus.history();
        assert_eq!(history.len(), 5);
        assert_eq!(history[0].id, 5); // First retained event
    }

    #[test]
    fn test_event_bus_history_since() {
        let bus = EventBus::default();

        for i in 0..5 {
            let agent_id = AgentId(Uuid::new_v4());
            bus.publish(AnyEvent::Movement {
                agent_id,
                from: None,
                to: Some(popgen_core::NodeId(i)),
            });
        }

        let since = bus.history_since(2);
        assert_eq!(since.len(), 2);
        assert_eq!(since[0].id, 3);
        assert_eq!(since[1].id, 4);
    }
}
