//! Depression system - mood disorders based on emotional state

use crate::common::{
    get_property_bool, get_property_f32, set_property, system_rng, DEPRESSION_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles depression onset and recovery
pub struct DepressionSystem {
    /// Pleasure threshold below which depression risk increases
    pub pleasure_threshold: f32,
    /// Arousal threshold below which depression risk increases
    pub arousal_threshold: f32,
    /// Number of consecutive low days before depression onset
    pub onset_days: u32,
    /// Daily recovery probability when conditions improve
    pub recovery_rate: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for DepressionSystem {
    fn default() -> Self {
        Self {
            pleasure_threshold: -0.3,
            arousal_threshold: 0.0,
            onset_days: 14, // Two weeks of low mood
            recovery_rate: 0.05,
            ticks_per_day: 1440,
        }
    }
}

impl DepressionSystem {
    /// Check if current emotional state indicates depression risk
    fn is_at_risk(&self, state: &CoreState) -> bool {
        let pleasure = get_property_f32(state, "emotion_pleasure").unwrap_or(0.0);
        let arousal = get_property_f32(state, "emotion_arousal").unwrap_or(0.0);

        pleasure < self.pleasure_threshold && arousal < self.arousal_threshold
    }

    /// Check if agent is currently depressed
    fn is_depressed(&self, state: &CoreState) -> bool {
        get_property_bool(state, "depressed").unwrap_or(false)
    }

    /// Get consecutive low mood days
    fn get_low_days(&self, state: &CoreState) -> u32 {
        get_property_f32(state, "low_mood_days")
            .map(|f| f as u32)
            .unwrap_or(0)
    }
}

impl ConditionSystem for DepressionSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: DEPRESSION_SYSTEM_ID,
            name: "depression".to_string(),
            version: "1.0.0".to_string(),
            description: "Depression onset and recovery".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, _state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Always active for mental health monitoring
        ConditionCheckResult::Active
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut events = vec![];

        if self.is_depressed(state) {
            // Check for recovery
            if !self.is_at_risk(state) {
                let mut rng = system_rng(ctx, state, DEPRESSION_SYSTEM_ID.0.as_u128() as u64);
                if crate::common::check_probability(&mut rng, self.recovery_rate) {
                    set_property(state, "depressed", "false");
                    set_property(state, "low_mood_days", 0);
                    events.push(AnyEvent::EmotionChange {
                        agent_id: state.id,
                        description: "recovered from depression".to_string(),
                    });
                }
            }
        } else {
            // Check for onset
            if self.is_at_risk(state) {
                let low_days = self.get_low_days(state) + 1;
                set_property(state, "low_mood_days", low_days);

                if low_days >= self.onset_days {
                    set_property(state, "depressed", "true");
                    events.push(AnyEvent::EmotionChange {
                        agent_id: state.id,
                        description: "experiencing depressive episode".to_string(),
                    });
                }
            } else {
                // Reset counter if mood improves
                set_property(state, "low_mood_days", 0);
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

    fn make_agent(pleasure: f32, arousal: f32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state
            .properties
            .insert("emotion_pleasure".to_string(), pleasure.to_string());
        state
            .properties
            .insert("emotion_arousal".to_string(), arousal.to_string());
        state
    }

    #[test]
    fn test_depression_risk() {
        let system = DepressionSystem::default();

        // Low pleasure, low arousal - at risk
        let state = make_agent(-0.5, -0.2);
        assert!(system.is_at_risk(&state));

        // Normal mood - not at risk
        let state = make_agent(0.2, 0.3);
        assert!(!system.is_at_risk(&state));
    }
}
