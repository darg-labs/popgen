//! Event router - routes events to affected agents

use crate::actor::{AgentMessage, AgentPool};
use crate::event::bus::{EventEnvelope, SharedEventBus};
use popgen_core::{AgentId, AnyEvent, NodeId};
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::broadcast;
use tracing::{debug, trace, warn};

/// Event router for directing events to relevant agents
pub struct EventRouter {
    /// Event bus to receive from
    event_bus: SharedEventBus,

    /// Agent pool for sending events
    pool: Arc<AgentPool>,
}

impl EventRouter {
    /// Create a new event router
    pub fn new(event_bus: SharedEventBus, pool: Arc<AgentPool>) -> Self {
        Self { event_bus, pool }
    }

    /// Start routing events (runs until cancelled)
    pub async fn run(&self) {
        let mut receiver = self.event_bus.subscribe();

        loop {
            match receiver.recv().await {
                Ok(envelope) => {
                    self.route_event(envelope).await;
                }
                Err(broadcast::error::RecvError::Closed) => {
                    debug!("Event bus closed, stopping router");
                    break;
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!(lagged = n, "Event router lagged, some events missed");
                }
            }
        }
    }

    /// Route a single event to affected agents
    async fn route_event(&self, envelope: EventEnvelope) {
        let affected = self.find_affected_agents(&envelope.event);

        if affected.is_empty() {
            trace!(event_id = envelope.id, "No agents affected by event");
            return;
        }

        trace!(
            event_id = envelope.id,
            affected_count = affected.len(),
            "Routing event to agents"
        );

        let msg = AgentMessage::Event(envelope.event);

        for agent_id in affected {
            if let Some(handle) = self.pool.get(&agent_id) {
                if let Err(e) = handle.try_send(msg.clone()) {
                    trace!(agent = %agent_id, error = %e, "Failed to route event");
                }
            }
        }
    }

    /// Find agents affected by an event
    fn find_affected_agents(&self, event: &AnyEvent) -> HashSet<AgentId> {
        let mut affected = HashSet::new();

        match event {
            AnyEvent::Death { agent_id, .. } => {
                // Notify all agents about death (simplified - should check relationships)
                // In production, we'd query who had relationships with the deceased
                affected.insert(*agent_id);
            }

            AnyEvent::Birth {
                agent_id, parents, ..
            } => {
                affected.insert(*agent_id);
                if let Some((p1, p2)) = parents {
                    affected.insert(*p1);
                    affected.insert(*p2);
                }
            }

            AnyEvent::Movement { agent_id, .. } => {
                // Movement events go to the moving agent
                affected.insert(*agent_id);
                // Could also notify agents at destination
            }

            AnyEvent::RelationshipChange {
                agent_a, agent_b, ..
            } => {
                affected.insert(*agent_a);
                affected.insert(*agent_b);
            }

            AnyEvent::ConversationStart { participants, .. } => {
                for p in participants {
                    affected.insert(*p);
                }
            }

            AnyEvent::ConversationEnd { participants, .. } => {
                for p in participants {
                    affected.insert(*p);
                }
            }

            AnyEvent::ActivityChange { agent_id, .. } => {
                affected.insert(*agent_id);
            }

            AnyEvent::MemoryCreated { agent_id, .. } => {
                affected.insert(*agent_id);
            }

            AnyEvent::EmotionChange { agent_id, .. } => {
                affected.insert(*agent_id);
            }

            AnyEvent::NeedChange { agent_id, .. } => {
                affected.insert(*agent_id);
            }

            AnyEvent::PluginEvent {
                affected_agents, ..
            } => {
                for agent in affected_agents {
                    affected.insert(*agent);
                }
            }
        }

        affected
    }

    /// Route an event directly (without going through bus)
    pub async fn route_direct(&self, event: AnyEvent) {
        let affected = self.find_affected_agents(&event);
        let msg = AgentMessage::Event(event);

        for agent_id in affected {
            if let Some(handle) = self.pool.get(&agent_id) {
                let _ = handle.try_send(msg.clone());
            }
        }
    }

    /// Route an event to specific agents
    pub async fn route_to(&self, event: AnyEvent, agents: impl IntoIterator<Item = AgentId>) {
        let msg = AgentMessage::Event(event);

        for agent_id in agents {
            if let Some(handle) = self.pool.get(&agent_id) {
                let _ = handle.try_send(msg.clone());
            }
        }
    }

    /// Route an event to agents at a location
    pub async fn route_to_location(&self, event: AnyEvent, _location: NodeId) {
        // TODO: Query spatial index for agents at location
        // For now, this is a placeholder
        let _msg = AgentMessage::Event(event);

        // Would integrate with spatial index here
        debug!("route_to_location not yet implemented with spatial index");
    }
}

/// Shared event router
pub type SharedEventRouter = Arc<EventRouter>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::{create_inbox, AgentHandle};
    use crate::event::bus::EventBus;
    use crate::event::bus::EventBusConfig;
    use uuid::Uuid;

    #[test]
    fn test_find_affected_relationship_change() {
        let bus = Arc::new(EventBus::new(EventBusConfig::default()));
        let pool = Arc::new(AgentPool::new(4));

        let router = EventRouter::new(bus, pool);

        let agent_a = AgentId(Uuid::new_v4());
        let agent_b = AgentId(Uuid::new_v4());

        let event = AnyEvent::RelationshipChange {
            agent_a,
            agent_b,
            delta: 0.5,
        };

        let affected = router.find_affected_agents(&event);

        assert!(affected.contains(&agent_a));
        assert!(affected.contains(&agent_b));
        assert_eq!(affected.len(), 2);
    }

    #[test]
    fn test_find_affected_conversation() {
        let bus = Arc::new(EventBus::new(EventBusConfig::default()));
        let pool = Arc::new(AgentPool::new(4));

        let router = EventRouter::new(bus, pool);

        let p1 = AgentId(Uuid::new_v4());
        let p2 = AgentId(Uuid::new_v4());
        let p3 = AgentId(Uuid::new_v4());

        let event = AnyEvent::ConversationStart {
            participants: vec![p1, p2, p3],
            topic: Some("test".to_string()),
        };

        let affected = router.find_affected_agents(&event);

        assert!(affected.contains(&p1));
        assert!(affected.contains(&p2));
        assert!(affected.contains(&p3));
        assert_eq!(affected.len(), 3);
    }

    #[tokio::test]
    async fn test_route_to_specific_agents() {
        let bus = Arc::new(EventBus::new(EventBusConfig::default()));
        let pool = Arc::new(AgentPool::new(4));

        // Add test agents
        let id1 = AgentId(Uuid::new_v4());
        let id2 = AgentId(Uuid::new_v4());

        let (sender1, receiver1) = create_inbox(16);
        let (sender2, receiver2) = create_inbox(16);

        pool.insert(AgentHandle::new(id1, sender1));
        pool.insert(AgentHandle::new(id2, sender2));

        let router = EventRouter::new(bus, pool);

        let event = AnyEvent::Death {
            agent_id: AgentId(Uuid::new_v4()),
            cause: "test".to_string(),
        };

        router.route_to(event.clone(), vec![id1]).await;

        // Only id1 should receive the event
        assert!(receiver1.try_recv().is_ok());
        assert!(receiver2.try_recv().is_err());
    }
}
