//! Aging system - age progression and life stage transitions

use crate::common::{get_agent_age, set_property, AGING_SYSTEM_ID};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles agent aging and life stage transitions
pub struct AgingSystem {
    /// Ticks per simulated day (aging happens daily)
    pub ticks_per_day: u64,
    /// Simulation days per year (for age increments)
    pub days_per_year: u32,
}

impl Default for AgingSystem {
    fn default() -> Self {
        Self {
            ticks_per_day: 1440, // 1 tick per minute, 1440 minutes per day
            days_per_year: 365,
        }
    }
}

impl AgingSystem {
    /// Create a new aging system
    pub fn new(ticks_per_day: u64, days_per_year: u32) -> Self {
        Self {
            ticks_per_day,
            days_per_year,
        }
    }

    /// Check if it's a birthday (time to age)
    fn is_birthday(&self, state: &CoreState, ctx: &TickContext) -> bool {
        // Get birth day from properties, or use tick-based calculation
        if let Some(birth_day) = state.properties.get("birth_day") {
            if let Ok(day) = birth_day.parse::<u64>() {
                let current_day = ctx.tick / self.ticks_per_day;
                return current_day % self.days_per_year as u64 == day % self.days_per_year as u64;
            }
        }

        // Fallback: age on day 0 of each year
        let current_day = ctx.tick / self.ticks_per_day;
        current_day % self.days_per_year as u64 == 0
    }
}

impl ConditionSystem for AgingSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: AGING_SYSTEM_ID,
            name: "aging".to_string(),
            version: "1.0.0".to_string(),
            description: "Age progression and life stage transitions".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only trigger on birthdays
        if self.is_birthday(state, ctx) && get_agent_age(state).is_some() {
            ConditionCheckResult::Triggered
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut events = vec![];

        if let Some(age) = get_agent_age(state) {
            let new_age = age + 1;
            set_property(state, "age", new_age);

            // Emit life stage transition events
            match new_age {
                13 => {
                    events.push(AnyEvent::PluginEvent {
                        source: AGING_SYSTEM_ID,
                        kind: "became_teenager".to_string(),
                        affected_agents: vec![state.id],
                        data: vec![],
                    });
                }
                18 => {
                    events.push(AnyEvent::PluginEvent {
                        source: AGING_SYSTEM_ID,
                        kind: "became_adult".to_string(),
                        affected_agents: vec![state.id],
                        data: vec![],
                    });
                }
                65 => {
                    events.push(AnyEvent::PluginEvent {
                        source: AGING_SYSTEM_ID,
                        kind: "became_elderly".to_string(),
                        affected_agents: vec![state.id],
                        data: vec![],
                    });
                }
                _ => {}
            }

            // Birthday event
            events.push(AnyEvent::PluginEvent {
                source: AGING_SYSTEM_ID,
                kind: "birthday".to_string(),
                affected_agents: vec![state.id],
                data: new_age.to_le_bytes().to_vec(),
            });
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;
    use std::collections::HashMap;
    use uuid::Uuid;

    fn make_agent(age: u32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state.properties.insert("age".to_string(), age.to_string());
        state
    }

    fn make_ctx(tick: u64) -> TickContext {
        TickContext {
            time: chrono::Utc::now(),
            delta: std::time::Duration::from_millis(100),
            tick,
            seed: 0,
        }
    }

    #[test]
    fn test_aging_on_birthday() {
        let system = AgingSystem::default();
        let mut state = make_agent(17);
        let ctx = make_ctx(0); // Day 0 = birthday

        let result = system.check(&state, &ctx);
        assert!(matches!(result, ConditionCheckResult::Triggered));

        let events = system.apply(&mut state, &ctx);

        // Should have aged
        assert_eq!(get_agent_age(&state), Some(18));

        // Should have birthday and became_adult events
        assert!(!events.is_empty());
    }
}
