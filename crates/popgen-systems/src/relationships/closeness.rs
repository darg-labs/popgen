//! Closeness system - relationship depth and intimacy

use crate::common::{get_property_f32, CLOSENESS_SYSTEM_ID};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles relationship closeness/depth
pub struct ClosenessSystem {
    /// Time spent together increases closeness
    pub time_together_bonus: f32,
    /// Shared experiences increase closeness
    pub shared_experience_bonus: f32,
    /// Natural decay without contact
    pub decay_rate: f32,
    /// Threshold for relationship milestone
    pub milestone_threshold: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for ClosenessSystem {
    fn default() -> Self {
        Self {
            time_together_bonus: 0.01,
            shared_experience_bonus: 0.05,
            decay_rate: 0.002,
            milestone_threshold: 0.25, // 25% change triggers milestone
            ticks_per_day: 1440,
        }
    }
}

impl ClosenessSystem {
    /// Get average closeness across all relationships
    fn get_average_closeness(&self, state: &CoreState) -> f32 {
        get_property_f32(state, "avg_relationship_closeness").unwrap_or(0.0)
    }

    /// Check if agent has any active relationships
    fn has_relationships(&self, state: &CoreState) -> bool {
        let count: usize = state
            .properties
            .get("relationship_count")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        count > 0
    }
}

impl ConditionSystem for ClosenessSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: CLOSENESS_SYSTEM_ID,
            name: "closeness".to_string(),
            version: "1.0.0".to_string(),
            description: "Relationship depth and intimacy".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Active if agent has relationships
        if self.has_relationships(state) {
            ConditionCheckResult::Active
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, _ctx: &TickContext) -> Vec<AnyEvent> {
        let mut events = vec![];
        let old_closeness = self.get_average_closeness(state);

        // Apply natural decay to average closeness
        let new_closeness = (old_closeness - self.decay_rate).max(0.0);

        state.properties.insert(
            "avg_relationship_closeness".to_string(),
            new_closeness.to_string(),
        );

        // Check for significant change (relationship milestone)
        let change = (new_closeness - old_closeness).abs();
        if change > self.milestone_threshold {
            events.push(AnyEvent::PluginEvent {
                source: CLOSENESS_SYSTEM_ID,
                kind: if new_closeness > old_closeness {
                    "relationship_deepened".to_string()
                } else {
                    "relationship_faded".to_string()
                },
                affected_agents: vec![state.id],
                data: vec![],
            });
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;

    use uuid::Uuid;

    fn make_agent(relationship_count: usize, closeness: f32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state.properties.insert(
            "relationship_count".to_string(),
            relationship_count.to_string(),
        );
        state.properties.insert(
            "avg_relationship_closeness".to_string(),
            closeness.to_string(),
        );
        state
    }

    #[test]
    fn test_relationship_check() {
        let system = ClosenessSystem::default();

        // Has relationships
        let state = make_agent(3, 0.5);
        assert!(system.has_relationships(&state));

        // No relationships
        let state = make_agent(0, 0.0);
        assert!(!system.has_relationships(&state));
    }

    #[test]
    fn test_closeness_decay() {
        let system = ClosenessSystem::default();
        let mut state = make_agent(1, 0.5);
        let ctx = TickContext {
            time: jiff::Timestamp::now(),
            delta: std::time::Duration::from_millis(100),
            tick: 0,
            seed: 0,
        };

        system.apply(&mut state, &ctx);

        let new_closeness = system.get_average_closeness(&state);
        assert!(new_closeness < 0.5);
    }
}
