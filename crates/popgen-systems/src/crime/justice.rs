//! Justice system - legal consequences for offenses

use crate::common::{
    check_probability, get_property, get_property_bool, get_property_f32, set_property, system_rng,
    JUSTICE_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles legal consequences
pub struct JusticeSystem {
    /// Probability of getting caught for theft
    pub theft_catch_rate: f32,
    /// Probability of getting caught for assault
    pub assault_catch_rate: f32,
    /// Sentence length in days for theft
    pub theft_sentence_days: u32,
    /// Sentence length in days for assault
    pub assault_sentence_days: u32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for JusticeSystem {
    fn default() -> Self {
        Self {
            theft_catch_rate: 0.3,      // 30% chance of getting caught
            assault_catch_rate: 0.5,    // 50% chance of getting caught
            theft_sentence_days: 30,    // 30 day sentence
            assault_sentence_days: 180, // 180 day sentence
            ticks_per_day: 1440,
        }
    }
}

impl JusticeSystem {
    /// Check if agent has a pending offense
    fn has_pending_offense(&self, state: &CoreState) -> bool {
        get_property(state, "pending_offense").is_some()
    }

    /// Check if agent is incarcerated
    fn is_incarcerated(&self, state: &CoreState) -> bool {
        get_property_bool(state, "incarcerated").unwrap_or(false)
    }

    /// Get remaining sentence days
    fn get_sentence_remaining(&self, state: &CoreState) -> u32 {
        get_property_f32(state, "sentence_remaining")
            .map(|f| f as u32)
            .unwrap_or(0)
    }
}

impl ConditionSystem for JusticeSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: JUSTICE_SYSTEM_ID,
            name: "justice".to_string(),
            version: "1.0.0".to_string(),
            description: "Legal consequences for offenses".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Active if pending offense or incarcerated
        if self.has_pending_offense(state) || self.is_incarcerated(state) {
            ConditionCheckResult::Active
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut rng = system_rng(ctx, state, JUSTICE_SYSTEM_ID.0.as_u128() as u64);
        let mut events = vec![];

        // Handle pending offense
        if let Some(offense) = get_property(state, "pending_offense").cloned() {
            // Clear the pending offense
            state.properties.remove("pending_offense");

            // Determine catch probability and sentence
            let (catch_rate, sentence) = match offense.as_str() {
                "theft" => (self.theft_catch_rate, self.theft_sentence_days),
                "assault" => (self.assault_catch_rate, self.assault_sentence_days),
                _ => (0.2, 30), // Default
            };

            // Check if caught
            if check_probability(&mut rng, catch_rate) {
                set_property(state, "incarcerated", "true");
                set_property(state, "sentence_remaining", sentence);

                events.push(AnyEvent::PluginEvent {
                    source: JUSTICE_SYSTEM_ID,
                    kind: "arrested".to_string(),
                    affected_agents: vec![state.id],
                    data: offense.as_bytes().to_vec(),
                });
            }
        }

        // Handle incarceration
        if self.is_incarcerated(state) {
            let remaining = self.get_sentence_remaining(state);

            if remaining <= 1 {
                // Release from prison
                set_property(state, "incarcerated", "false");
                set_property(state, "sentence_remaining", 0);

                events.push(AnyEvent::PluginEvent {
                    source: JUSTICE_SYSTEM_ID,
                    kind: "released".to_string(),
                    affected_agents: vec![state.id],
                    data: vec![],
                });
            } else {
                // Decrement sentence
                set_property(state, "sentence_remaining", remaining - 1);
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

    fn make_agent(incarcerated: bool, sentence: u32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state
            .properties
            .insert("incarcerated".to_string(), incarcerated.to_string());
        state
            .properties
            .insert("sentence_remaining".to_string(), sentence.to_string());
        state
    }

    fn make_ctx(tick: u64) -> TickContext {
        TickContext {
            time: jiff::Timestamp::now(),
            delta: std::time::Duration::from_millis(100),
            tick,
            seed: 0,
        }
    }

    #[test]
    fn test_release_from_prison() {
        let system = JusticeSystem::default();
        let mut state = make_agent(true, 1);
        let ctx = make_ctx(0);

        let events = system.apply(&mut state, &ctx);

        // Should be released
        assert!(!system.is_incarcerated(&state));
        assert!(!events.is_empty());
    }

    #[test]
    fn test_sentence_countdown() {
        let system = JusticeSystem::default();
        let mut state = make_agent(true, 5);
        let ctx = make_ctx(0);

        system.apply(&mut state, &ctx);

        // Should still be incarcerated with reduced sentence
        assert!(system.is_incarcerated(&state));
        assert_eq!(system.get_sentence_remaining(&state), 4);
    }
}
