//! Agent actor implementation

use crate::actor::inbox::{
    AgentBriefState, AgentFullState, AgentMessage, InboxReceiver, MutationCommand,
    QueryKind, QueryResponse,
};
use crate::config::RuntimeConfig;
use crate::scheduler::TickContext;
use popgen_core::agent::CoreState;
use popgen_core::cognitive::{EmotionalState, NeedState};
use popgen_core::{AgentId, AnyEvent, ConditionId, Memory};
use std::any::Any;
use std::collections::{HashMap, VecDeque};
use tracing::{debug, trace};

/// Agent state icon for viewport rendering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AgentStateIcon {
    #[default]
    Idle = 0,
    Walking = 1,
    Working = 2,
    Talking = 3,
    Sleeping = 4,
    Eating = 5,
    Stressed = 6,
    Happy = 7,
}

impl AgentStateIcon {
    pub fn from_activity(activity: Option<&str>) -> Self {
        match activity {
            Some(s) if s.contains("walk") || s.contains("move") => Self::Walking,
            Some(s) if s.contains("work") => Self::Working,
            Some(s) if s.contains("talk") || s.contains("chat") => Self::Talking,
            Some(s) if s.contains("sleep") || s.contains("rest") => Self::Sleeping,
            Some(s) if s.contains("eat") || s.contains("food") => Self::Eating,
            _ => Self::Idle,
        }
    }

    pub fn from_emotion(emotions: &EmotionalState) -> Self {
        if emotions.pleasure < -0.5 && emotions.arousal > 0.3 {
            Self::Stressed
        } else if emotions.pleasure > 0.5 {
            Self::Happy
        } else {
            Self::Idle
        }
    }
}

/// Agent actor with inbox-based message processing
pub struct AgentActor {
    /// Core agent state (from popgen-core)
    pub core: CoreState,

    /// Emotional state (PAD model)
    pub emotions: EmotionalState,

    /// Needs hierarchy (Maslow)
    pub needs: NeedState,

    /// Memory stream (most recent first)
    pub memories: VecDeque<Memory>,

    /// Plugin states (type-erased)
    pub plugin_states: HashMap<ConditionId, Box<dyn Any + Send + Sync>>,

    /// Current activity description
    pub current_activity: Option<String>,

    /// Position in world (x, y)
    pub position: (f32, f32),

    /// Direction (0-7 for 8 directions)
    pub direction: u8,

    /// Accumulated importance since last reflection
    pub importance_accumulator: f32,

    /// Inbox receiver
    inbox: InboxReceiver,
}

impl AgentActor {
    /// Create a new agent actor
    pub fn new(core: CoreState, inbox: InboxReceiver) -> Self {
        Self {
            core,
            emotions: EmotionalState::default(),
            needs: NeedState::default(),
            memories: VecDeque::with_capacity(100),
            plugin_states: HashMap::new(),
            current_activity: None,
            position: (0.0, 0.0),
            direction: 0,
            importance_accumulator: 0.0,
            inbox,
        }
    }

    /// Create a new agent actor with initial position
    pub fn with_position(core: CoreState, inbox: InboxReceiver, x: f32, y: f32) -> Self {
        Self {
            core,
            emotions: EmotionalState::default(),
            needs: NeedState::default(),
            memories: VecDeque::with_capacity(100),
            plugin_states: HashMap::new(),
            current_activity: None,
            position: (x, y),
            direction: 0,
            importance_accumulator: 0.0,
            inbox,
        }
    }

    /// Set the agent's position
    pub fn set_position(&mut self, x: f32, y: f32) {
        self.position = (x, y);
    }

    /// Get agent ID
    pub fn id(&self) -> AgentId {
        self.core.id
    }

    /// Get current state icon for rendering
    pub fn state_icon(&self) -> AgentStateIcon {
        if let Some(ref activity) = self.current_activity {
            AgentStateIcon::from_activity(Some(activity))
        } else {
            AgentStateIcon::from_emotion(&self.emotions)
        }
    }

    /// Process all pending messages in inbox
    pub fn process_inbox(&mut self, ctx: &TickContext) {
        while let Ok(msg) = self.inbox.try_recv() {
            self.handle_message(msg, ctx);
        }
    }

    /// Handle a single message
    fn handle_message(&mut self, msg: AgentMessage, ctx: &TickContext) {
        match msg {
            AgentMessage::Tick(_tick_ctx) => {
                trace!(agent_id = %self.core.id, "Processing tick");
                // Tick is handled by phases, not individual messages
            }

            AgentMessage::FromAgent { from, content, .. } => {
                debug!(
                    agent_id = %self.core.id,
                    from = %from,
                    "Received message from agent"
                );
                // Update emotional state based on interaction
                self.emotions.arousal += 0.1;
                self.emotions.clamp();

                // Add memory of interaction
                self.add_memory(Memory {
                    id: popgen_core::MemoryId(uuid::Uuid::new_v4()),
                    description: format!("Talked with {}: {}", from.0, content),
                    created_at: ctx.time,
                    last_accessed: ctx.time,
                    importance: 3.0,
                    embedding_id: None,
                    kind: popgen_core::MemoryKind::Observation,
                    related_memories: vec![],
                });
            }

            AgentMessage::Event(event) => {
                self.handle_event(&event, ctx);
            }

            AgentMessage::Query(kind, response_tx) => {
                let response = self.handle_query(kind);
                let _ = response_tx.send(response);
            }

            AgentMessage::Mutate(cmd) => {
                self.handle_mutation(cmd);
            }

            AgentMessage::Shutdown => {
                debug!(agent_id = %self.core.id, "Received shutdown signal");
            }
        }
    }

    /// Handle an event
    fn handle_event(&mut self, event: &AnyEvent, ctx: &TickContext) {
        match event {
            AnyEvent::RelationshipChange { agent_a, agent_b, delta } => {
                // Only respond if this agent is involved
                if agent_a == &self.core.id || agent_b == &self.core.id {
                    // Emotional response to relationship changes
                    self.emotions.pleasure += delta * 0.3;
                    self.emotions.arousal += delta.abs() * 0.2;
                    self.emotions.clamp();
                }
            }

            AnyEvent::Death { agent_id, cause } => {
                // Strong emotional response to death of known agents
                if self.core.relationships.iter().any(|r| &r.other_id == agent_id) {
                    self.emotions.pleasure -= 0.5;
                    self.emotions.arousal += 0.3;
                    self.emotions.clamp();

                    self.add_memory(Memory {
                        id: popgen_core::MemoryId(uuid::Uuid::new_v4()),
                        description: format!("Learned that {} died: {}", agent_id.0, cause),
                        created_at: ctx.time,
                        last_accessed: ctx.time,
                        importance: 10.0,
                        embedding_id: None,
                        kind: popgen_core::MemoryKind::Observation,
                        related_memories: vec![],
                    });
                }
            }

            AnyEvent::Movement { agent_id, to, .. } => {
                // Notice if a known agent moved nearby
                if self.core.relationships.iter().any(|r| &r.other_id == agent_id) {
                    trace!(agent_id = %self.core.id, other = %agent_id, "Known agent moved to {:?}", to);
                }
            }

            AnyEvent::ConversationStart { participants, topic } => {
                if participants.contains(&self.core.id) {
                    self.emotions.arousal += 0.1;
                    self.emotions.clamp();
                }
            }

            AnyEvent::ConversationEnd { participants, summary } => {
                if participants.contains(&self.core.id) {
                    if let Some(summary) = summary {
                        self.add_memory(Memory {
                            id: popgen_core::MemoryId(uuid::Uuid::new_v4()),
                            description: format!("Conversation ended: {}", summary),
                            created_at: ctx.time,
                            last_accessed: ctx.time,
                            importance: 3.0,
                            embedding_id: None,
                            kind: popgen_core::MemoryKind::Observation,
                            related_memories: vec![],
                        });
                    }
                }
            }

            _ => {}
        }
    }

    /// Handle a query
    fn handle_query(&self, kind: QueryKind) -> QueryResponse {
        match kind {
            QueryKind::FullState => QueryResponse::FullState(Box::new(AgentFullState {
                id: self.core.id,
                name: self.core.name.clone(),
                x: self.position.0,
                y: self.position.1,
                state_icon: self.state_icon() as u8,
                direction: self.direction,
                emotions: self.emotions,
                needs: self.needs,
                traits: self.core.traits.clone(),
                current_activity: self.current_activity.clone(),
                relationships_count: self.core.relationships.len(),
                memories_count: self.memories.len(),
            })),

            QueryKind::CoreState => {
                let mut core = self.core.clone();
                core.location = None; // Location is tracked separately
                QueryResponse::CoreState(Box::new(core))
            }

            QueryKind::Position => QueryResponse::Position {
                x: self.position.0,
                y: self.position.1,
                direction: self.direction,
            },

            QueryKind::Memories { limit } => {
                let mems: Vec<Memory> = self.memories.iter().take(limit).cloned().collect();
                QueryResponse::Memories(mems)
            }

            QueryKind::Relationships => {
                QueryResponse::Relationships(self.core.relationships.clone())
            }

            QueryKind::CurrentActivity => {
                QueryResponse::CurrentActivity(self.current_activity.clone())
            }

            QueryKind::Brief => QueryResponse::Brief(AgentBriefState {
                id: self.core.id,
                x: self.position.0,
                y: self.position.1,
                state_icon: self.state_icon() as u8,
                direction: self.direction,
            }),
        }
    }

    /// Handle a mutation command
    fn handle_mutation(&mut self, cmd: MutationCommand) {
        match cmd {
            MutationCommand::SetPosition { x, y } => {
                self.position = (x, y);
            }
            MutationCommand::ModifyNeeds(needs) => {
                self.needs = needs;
            }
            MutationCommand::ModifyEmotions(emotions) => {
                self.emotions = emotions;
            }
            MutationCommand::AddMemory(memory) => {
                self.add_memory(memory);
            }
            MutationCommand::SetActivity(activity) => {
                self.current_activity = activity;
            }
        }
    }

    /// Add a memory to the stream
    fn add_memory(&mut self, memory: Memory) {
        self.importance_accumulator += memory.importance;
        self.memories.push_front(memory);

        // Trim old memories if needed
        while self.memories.len() > 1000 {
            self.memories.pop_back();
        }
    }

    /// Update needs (decay)
    pub fn update_needs(&mut self, config: &RuntimeConfig) {
        self.needs.decay(config.need_decay);
    }

    /// Update emotions (decay toward neutral)
    pub fn update_emotions(&mut self, decay_factor: f32) {
        self.emotions.decay(decay_factor);
        self.emotions.clamp();
    }

    /// Execute current activity (simple simulation)
    pub fn execute_activity(&mut self) {
        if let Some(ref activity) = self.current_activity {
            // Simple activity effects
            if activity.contains("eat") {
                self.needs.physiological = (self.needs.physiological + 0.1).min(1.0);
            } else if activity.contains("sleep") {
                self.needs.physiological = (self.needs.physiological + 0.05).min(1.0);
                self.needs.safety = (self.needs.safety + 0.02).min(1.0);
            } else if activity.contains("work") {
                self.needs.financial = (self.needs.financial + 0.02).min(1.0);
                self.needs.esteem = (self.needs.esteem + 0.01).min(1.0);
            } else if activity.contains("socialize") || activity.contains("talk") {
                self.needs.social = (self.needs.social + 0.05).min(1.0);
            }
        }

        // Simple random movement for demo
        if self.current_activity.as_ref().map(|a| a.contains("walk")).unwrap_or(false) {
            let dx = (rand::random::<f32>() - 0.5) * 2.0;
            let dy = (rand::random::<f32>() - 0.5) * 2.0;
            self.position.0 += dx;
            self.position.1 += dy;

            // Update direction based on movement
            let angle = dy.atan2(dx);
            self.direction = ((angle + std::f32::consts::PI) / (std::f32::consts::PI / 4.0)) as u8 % 8;
        }
    }

    /// Get brief state for viewport
    pub fn brief_state(&self) -> AgentBriefState {
        AgentBriefState {
            id: self.core.id,
            x: self.position.0,
            y: self.position.1,
            state_icon: self.state_icon() as u8,
            direction: self.direction,
        }
    }
}
