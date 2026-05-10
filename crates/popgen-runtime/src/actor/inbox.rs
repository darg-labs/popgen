//! Agent message inbox

use popgen_core::{AgentId, AnyEvent};
use crate::scheduler::TickContext;

/// Messages that can be sent to an agent actor
#[derive(Debug)]
pub enum AgentMessage {
    /// Tick update from scheduler
    Tick(TickContext),

    /// Message from another agent
    FromAgent {
        from: AgentId,
        content: String,
        conversation_id: Option<popgen_core::ConversationId>,
    },

    /// External event affecting this agent
    Event(AnyEvent),

    /// Query request (for API/debugging) - NOT CLONABLE
    Query(QueryKind, tokio::sync::oneshot::Sender<QueryResponse>),

    /// Force state mutation (from API)
    Mutate(MutationCommand),

    /// Request to shutdown
    Shutdown,
}

impl Clone for AgentMessage {
    fn clone(&self) -> Self {
        match self {
            Self::Tick(ctx) => Self::Tick(ctx.clone()),
            Self::FromAgent { from, content, conversation_id } => Self::FromAgent {
                from: *from,
                content: content.clone(),
                conversation_id: *conversation_id,
            },
            Self::Event(event) => Self::Event(event.clone()),
            Self::Query(_, _) => panic!("Cannot clone Query message"),
            Self::Mutate(cmd) => Self::Mutate(cmd.clone()),
            Self::Shutdown => Self::Shutdown,
        }
    }
}

/// Query types for inspecting agent state
#[derive(Debug, Clone)]
pub enum QueryKind {
    /// Get full agent state
    FullState,
    /// Get core agent state (for persistence)
    CoreState,
    /// Get position only
    Position,
    /// Get memories with limit
    Memories { limit: usize },
    /// Get relationships
    Relationships,
    /// Get current activity
    CurrentActivity,
    /// Get brief state for viewport
    Brief,
}

/// Response to a query
#[derive(Debug, Clone)]
pub enum QueryResponse {
    /// Full state response
    FullState(Box<AgentFullState>),
    /// Core state response (for persistence)
    CoreState(Box<popgen_core::agent::CoreState>),
    /// Position response
    Position { x: f32, y: f32, direction: u8 },
    /// Memories response
    Memories(Vec<popgen_core::Memory>),
    /// Relationships response
    Relationships(Vec<popgen_core::Relationship>),
    /// Current activity response
    CurrentActivity(Option<String>),
    /// Brief state for viewport
    Brief(AgentBriefState),
    /// Error response
    Error(String),
}

/// Full agent state for queries
#[derive(Debug, Clone)]
pub struct AgentFullState {
    pub id: AgentId,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub state_icon: u8,
    pub direction: u8,
    pub emotions: popgen_core::cognitive::EmotionalState,
    pub needs: popgen_core::cognitive::NeedState,
    pub traits: popgen_core::Traits,
    pub current_activity: Option<String>,
    pub relationships_count: usize,
    pub memories_count: usize,
}

/// Brief agent state for viewport streaming
#[derive(Debug, Clone, Copy)]
pub struct AgentBriefState {
    pub id: AgentId,
    pub x: f32,
    pub y: f32,
    pub state_icon: u8,
    pub direction: u8,
}

/// Commands for mutating agent state
#[derive(Debug, Clone)]
pub enum MutationCommand {
    /// Set agent position
    SetPosition { x: f32, y: f32 },
    /// Modify needs
    ModifyNeeds(popgen_core::cognitive::NeedState),
    /// Modify emotions
    ModifyEmotions(popgen_core::cognitive::EmotionalState),
    /// Add a memory
    AddMemory(popgen_core::Memory),
    /// Set current activity
    SetActivity(Option<String>),
}

/// Create an inbox channel pair
pub fn create_inbox(capacity: usize) -> (InboxSender, InboxReceiver) {
    let (tx, rx) = async_channel::bounded(capacity);
    (InboxSender(tx), InboxReceiver(rx))
}

/// Sender side of an inbox
#[derive(Clone)]
pub struct InboxSender(async_channel::Sender<AgentMessage>);

impl InboxSender {
    /// Try to send a message without blocking
    pub fn try_send(&self, msg: AgentMessage) -> Result<(), async_channel::TrySendError<AgentMessage>> {
        self.0.try_send(msg)
    }

    /// Send a message, waiting if necessary
    pub async fn send(&self, msg: AgentMessage) -> Result<(), async_channel::SendError<AgentMessage>> {
        self.0.send(msg).await
    }

    /// Check if the inbox is full
    pub fn is_full(&self) -> bool {
        self.0.is_full()
    }

    /// Get current message count
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Receiver side of an inbox
pub struct InboxReceiver(async_channel::Receiver<AgentMessage>);

impl InboxReceiver {
    /// Try to receive a message without blocking
    pub fn try_recv(&self) -> Result<AgentMessage, async_channel::TryRecvError> {
        self.0.try_recv()
    }

    /// Receive a message, waiting if necessary
    pub async fn recv(&self) -> Result<AgentMessage, async_channel::RecvError> {
        self.0.recv().await
    }

    /// Get current message count
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
