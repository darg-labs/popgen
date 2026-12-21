//! Agent actor implementation

use crate::actor::inbox::{
    AgentBriefState, AgentFullState, AgentMessage, InboxReceiver, MutationCommand, QueryKind,
    QueryResponse,
};
use crate::config::RuntimeConfig;
use crate::integration::{Decision, DecisionRequest};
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

    /// Dyadic interaction memory (last N (partner, my-action, their-action,
    /// tick) tuples). Populated by the runtime's pairing scheduler when the
    /// reciprocity / row-3 experiment is enabled; otherwise stays empty.
    /// The LLM tier reads this to do tit-for-tat; the heuristic tier cannot.
    pub dyadic: super::dyadic::DyadicHistory,

    /// Scripted-action override for adversarial-partner experiments. When
    /// `Some(s)`, Pass C sets the agent's `current_activity` to `s` instead
    /// of calling `apply_decision` / `decide_activity`. Heuristic and LLM
    /// decisions are bypassed entirely for this agent.
    pub scripted_action: Option<String>,

    /// Optional stateful scripted policy (`"grim_trigger"` or `"wsls"`).
    /// When set, the runtime recomputes `scripted_action` at the start of
    /// each tick based on the current pairing and this agent's dyadic
    /// history with that partner. Mutually exclusive with a fixed
    /// `scripted_action`; if both are set, the policy wins.
    pub scripted_policy: Option<String>,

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
            dyadic: super::dyadic::DyadicHistory::default(),
            scripted_action: None,
            scripted_policy: None,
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
            dyadic: super::dyadic::DyadicHistory::default(),
            scripted_action: None,
            scripted_policy: None,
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
            AnyEvent::RelationshipChange {
                agent_a,
                agent_b,
                delta,
            } => {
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
                if self
                    .core
                    .relationships
                    .iter()
                    .any(|r| &r.other_id == agent_id)
                {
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
                if self
                    .core
                    .relationships
                    .iter()
                    .any(|r| &r.other_id == agent_id)
                {
                    trace!(agent_id = %self.core.id, other = %agent_id, "Known agent moved to {:?}", to);
                }
            }

            AnyEvent::ConversationStart {
                participants,
                topic: _,
            } => {
                if participants.contains(&self.core.id) {
                    self.emotions.arousal += 0.1;
                    self.emotions.clamp();
                }
            }

            AnyEvent::ConversationEnd {
                participants,
                summary: Some(summary),
            } if participants.contains(&self.core.id) => {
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
                traits: self.core.traits,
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

    /// Couple emotional state to need satisfaction (Maslow → affect): chronically
    /// unmet needs depress mood. Mean need 0.5 → neutral; low needs pull pleasure
    /// and arousal down (sadness/lethargy → depression risk); high needs lift
    /// pleasure. This makes *decision quality* (how well an agent keeps its needs
    /// satisfied) feed the mental-health condition systems, so the choice of
    /// decision-maker (heuristic vs LLM) can affect emergent macro-statistics.
    pub fn apply_need_pressure(&mut self) {
        let mean = (self.needs.physiological
            + self.needs.safety
            + self.needs.social
            + self.needs.esteem
            + self.needs.financial)
            / 5.0;
        // Pleasure relaxes toward a need-driven target (inertia 0.9).
        let target_pleasure = ((mean - 0.5) * 2.0).clamp(-1.0, 1.0);
        self.emotions.pleasure = 0.9 * self.emotions.pleasure + 0.1 * target_pleasure;
        // Sustained deprivation → low arousal (withdrawal), the depression path.
        let target_arousal = if mean < 0.4 { -0.4 } else { 0.0 };
        self.emotions.arousal = 0.9 * self.emotions.arousal + 0.1 * target_arousal;
        self.emotions.clamp();
    }

    /// Canonical action vocabulary, matching the keywords [`Self::execute_activity`]
    /// recognizes. Kept here so the heuristic, the LLM prompt, and the activity
    /// executor agree on the same set.
    pub const ACTIONS: [&'static str; 5] = ["eat", "sleep", "talk", "work", "walk"];

    /// Compact structured features for clustering / learned routing.
    pub fn features(&self) -> crate::integration::AgentFeatures {
        crate::integration::AgentFeatures {
            needs: [
                self.needs.physiological,
                self.needs.safety,
                self.needs.social,
                self.needs.esteem,
                self.needs.financial,
            ],
            pleasure: self.emotions.pleasure,
            arousal: self.emotions.arousal,
            extraversion: self.core.traits.extraversion,
        }
    }

    /// Build an owned decision request snapshot for LLM-tier routing.
    ///
    /// `available_actions` is the menu offered to the LLM (which may be richer
    /// than the heuristic's need-only vocabulary). `extras`, if `Some`, are
    /// merged into the request's `context` map — used by routing to surface
    /// per-agent signals (neighbor-action histogram for the conformity study;
    /// partner-interaction history for the reciprocity study). Owns all its
    /// data so the runtime can drop the agent-map lock before awaiting LLM
    /// calls.
    pub fn build_decision_request(
        &self,
        available_actions: &[String],
        extras: Option<&HashMap<String, String>>,
    ) -> DecisionRequest {
        let t = &self.core.traits;
        let system_prompt = format!(
            "You are {}, a person in a small town. Personality (Big Five, 0-1): \
             openness {:.1}, conscientiousness {:.1}, extraversion {:.1}, \
             agreeableness {:.1}, neuroticism {:.1}. Act in character: let your \
             personality and the people around you shape your choice, not only \
             your own needs.",
            self.core.name,
            t.openness,
            t.conscientiousness,
            t.extraversion,
            t.agreeableness,
            t.neuroticism,
        );

        let (urgent_need, urgent_val) = self.needs.most_urgent();
        let needs_summary = format!(
            "physiological={:.2}, safety={:.2}, social={:.2}, esteem={:.2}, financial={:.2}; \
             most urgent: {} ({:.2})",
            self.needs.physiological,
            self.needs.safety,
            self.needs.social,
            self.needs.esteem,
            self.needs.financial,
            urgent_need,
            urgent_val,
        );

        let situation = match &self.current_activity {
            Some(a) => format!("You are currently {}. Decide what to do next.", a),
            None => "Decide what to do next.".to_string(),
        };

        let memories = self
            .memories
            .iter()
            .take(5)
            .map(|m| m.description.clone())
            .collect();

        let mut context = HashMap::new();
        if let Some(e) = extras {
            for (k, v) in e {
                context.insert(k.clone(), v.clone());
            }
        }

        DecisionRequest {
            agent_id: self.core.id,
            archetype: self.core.archetype,
            features: self.features(),
            system_prompt,
            situation,
            memories,
            needs_summary,
            emotions_summary: self.emotions.describe().to_string(),
            available_actions: available_actions.to_vec(),
            context,
        }
    }

    /// Mirror the actor's live emotional state into `core.properties` so that
    /// condition systems (which read string properties, not the actor's struct
    /// fields) see the current mood. Writes only the `emotion_*` keys, leaving
    /// system-managed properties (age, employed, savings, …) intact.
    pub fn sync_properties(&mut self) {
        self.core.properties.insert(
            "emotion_pleasure".to_string(),
            self.emotions.pleasure.to_string(),
        );
        self.core.properties.insert(
            "emotion_arousal".to_string(),
            self.emotions.arousal.to_string(),
        );
        self.core.properties.insert(
            "emotion_dominance".to_string(),
            self.emotions.dominance.to_string(),
        );
    }

    /// Apply an LLM decision by setting the agent's current activity.
    ///
    /// `execute_activity` interprets the action string via its keyword matching,
    /// so well-formed decisions use the [`Self::ACTIONS`] vocabulary.
    pub fn apply_decision(&mut self, decision: &Decision) {
        self.current_activity = Some(decision.action.clone());
    }

    /// Choose the next activity based on the agent's most pressing need.
    ///
    /// This is a lightweight, deterministic stand-in for full LLM-driven
    /// decision making. When all needs are comfortably satisfied the agent
    /// wanders ("walk"); otherwise it pursues the activity that restores its
    /// most urgent need. Combined with [`Self::execute_activity`] this creates
    /// a need → activity → satisfaction feedback loop that produces observable,
    /// shifting behavior across the population.
    pub fn decide_activity(&mut self) {
        self.current_activity = Some(self.needs.heuristic_action().to_string());
    }

    /// Execute current activity (simple simulation).
    ///
    /// Takes an explicit RNG so movement is reproducible: callers pass a
    /// per-agent, per-tick seeded RNG derived from the runtime's master seed.
    pub fn execute_activity(&mut self, rng: &mut impl rand::Rng) {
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
            } else if activity.contains("help") {
                // Prosocial action: self-worth (esteem) and belonging (social).
                self.needs.esteem = (self.needs.esteem + 0.05).min(1.0);
                self.needs.social = (self.needs.social + 0.03).min(1.0);
            } else if activity.contains("attend_event") {
                // Conformity / public-attendance action — small social bump,
                // intentionally close to need-neutral so the heuristic has no
                // need-driven reason to pick it. The "right" reason is the
                // neighbor signal, which only the LLM tier sees.
                self.needs.social = (self.needs.social + 0.02).min(1.0);
            } else if activity.contains("stay_home") {
                // Private alternative to attend_event: small safety bump,
                // similarly need-neutral.
                self.needs.safety = (self.needs.safety + 0.02).min(1.0);
            } else if activity.contains("cooperate") {
                // Reciprocity / IPD experiment (row 3). Both cooperate and
                // defect carry deliberately-tiny need bumps so the heuristic
                // has no need-driven reason to prefer either; the "right"
                // reason to cooperate or defect is the agent's partner-
                // interaction history, which only the LLM tier sees.
                self.needs.social = (self.needs.social + 0.01).min(1.0);
            } else if activity.contains("defect") {
                // Symmetric small bump on a different need so the choice is
                // not need-pinned.
                self.needs.esteem = (self.needs.esteem + 0.01).min(1.0);
            }
        }

        // Simple random movement for demo
        if self
            .current_activity
            .as_ref()
            .map(|a| a.contains("walk"))
            .unwrap_or(false)
        {
            let dx = (rng.gen::<f32>() - 0.5) * 2.0;
            let dy = (rng.gen::<f32>() - 0.5) * 2.0;
            self.position.0 += dx;
            self.position.1 += dy;

            // Update direction based on movement
            let angle = dy.atan2(dx);
            self.direction =
                ((angle + std::f32::consts::PI) / (std::f32::consts::PI / 4.0)) as u8 % 8;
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn walking_agent() -> AgentActor {
        let (_tx, rx) = crate::actor::create_inbox(8);
        let mut a = AgentActor::with_position(CoreState::default(), rx, 100.0, 100.0);
        a.current_activity = Some("walk".to_string());
        a
    }

    #[test]
    fn movement_is_reproducible_under_equal_seeds() {
        let (mut a, mut b) = (walking_agent(), walking_agent());
        let mut ra = rand::rngs::StdRng::seed_from_u64(123);
        let mut rb = rand::rngs::StdRng::seed_from_u64(123);
        for _ in 0..50 {
            a.execute_activity(&mut ra);
            b.execute_activity(&mut rb);
        }
        assert_eq!(
            a.position, b.position,
            "same seed must yield identical movement"
        );

        // A different seed should (overwhelmingly likely) diverge.
        let mut c = walking_agent();
        let mut rc = rand::rngs::StdRng::seed_from_u64(999);
        for _ in 0..50 {
            c.execute_activity(&mut rc);
        }
        assert_ne!(a.position, c.position, "different seed should diverge");
    }
}
