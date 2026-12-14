//! Anxiety system - anxiety disorders based on stress and emotional state

use crate::common::{
    check_probability, get_property_bool, get_property_f32, set_property, system_rng,
    ANXIETY_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles anxiety onset and management
pub struct AnxietySystem {
    /// Arousal threshold above which anxiety risk increases
    pub arousal_threshold: f32,
    /// Dominance threshold below which anxiety risk increases (feeling out of control)
    pub dominance_threshold: f32,
    /// Daily probability of anxiety onset when at risk
    pub onset_rate: f32,
    /// Daily recovery probability when conditions improve
    pub recovery_rate: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for AnxietySystem {
    fn default() -> Self {
        Self {
            arousal_threshold: 0.5,    // High arousal
            dominance_threshold: -0.3, // Feeling out of control
            onset_rate: 0.1,           // 10% daily onset when at risk
            recovery_rate: 0.05,       // 5% daily recovery
            ticks_per_day: 1440,
        }
    }
}

impl AnxietySystem {
    /// Check if current emotional state indicates anxiety risk
    fn is_at_risk(&self, state: &CoreState) -> bool {
        let arousal = get_property_f32(state, "emotion_arousal").unwrap_or(0.0);
        let dominance = get_property_f32(state, "emotion_dominance").unwrap_or(0.0);

        arousal > self.arousal_threshold && dominance < self.dominance_threshold
    }

    /// Check if agent is currently anxious
    fn is_anxious(&self, state: &CoreState) -> bool {
        get_property_bool(state, "anxious").unwrap_or(false)
    }

    /// Get current anxiety level (0.0 to 1.0)
    fn get_anxiety_level(&self, state: &CoreState) -> f32 {
        get_property_f32(state, "anxiety_level").unwrap_or(0.0)
    }
}

impl ConditionSystem for AnxietySystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: ANXIETY_SYSTEM_ID,
            name: "anxiety".to_string(),
            version: "1.0.0".to_string(),
            description: "Anxiety onset and management".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, _state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        ConditionCheckResult::Active
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut rng = system_rng(ctx, state, ANXIETY_SYSTEM_ID.0.as_u128() as u64);
        let mut events = vec![];

        if self.is_anxious(state) {
            // Check for recovery
            if !self.is_at_risk(state) && check_probability(&mut rng, self.recovery_rate) {
                set_property(state, "anxious", "false");
                set_property(state, "anxiety_level", 0.0);
                events.push(AnyEvent::EmotionChange {
                    agent_id: state.id,
                    description: "anxiety reduced".to_string(),
                });
            } else {
                // Anxiety persists, may fluctuate
                let level = self.get_anxiety_level(state);
                let new_level = if self.is_at_risk(state) {
                    (level + 0.1).min(1.0)
                } else {
                    (level - 0.05).max(0.3)
                };
                set_property(state, "anxiety_level", new_level);
            }
        } else if self.is_at_risk(state) {
            // Check for onset
            if check_probability(&mut rng, self.onset_rate) {
                set_property(state, "anxious", "true");
                set_property(state, "anxiety_level", 0.5);
                events.push(AnyEvent::EmotionChange {
                    agent_id: state.id,
                    description: "experiencing anxiety".to_string(),
                });
            }
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;

    use uuid::Uuid;

    fn make_agent(arousal: f32, dominance: f32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state
            .properties
            .insert("emotion_arousal".to_string(), arousal.to_string());
        state
            .properties
            .insert("emotion_dominance".to_string(), dominance.to_string());
        state
    }

    #[test]
    fn test_anxiety_risk() {
        let system = AnxietySystem::default();

        // High arousal, low dominance - at risk
        let state = make_agent(0.7, -0.5);
        assert!(system.is_at_risk(&state));

        // Normal state - not at risk
        let state = make_agent(0.2, 0.3);
        assert!(!system.is_at_risk(&state));
    }
}
