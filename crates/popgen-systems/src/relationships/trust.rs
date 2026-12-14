//! Trust system - trust building and erosion in relationships

use crate::common::TRUST_SYSTEM_ID;
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles trust dynamics in relationships
pub struct TrustSystem {
    /// Natural trust decay rate per day (relationships fade without interaction)
    pub decay_rate: f32,
    /// Trust gained per positive interaction
    pub positive_interaction_gain: f32,
    /// Trust lost per negative interaction
    pub negative_interaction_loss: f32,
    /// Threshold for significant relationship change event
    pub change_threshold: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for TrustSystem {
    fn default() -> Self {
        Self {
            decay_rate: 0.001,
            positive_interaction_gain: 0.05,
            negative_interaction_loss: 0.1,
            change_threshold: 0.1,
            ticks_per_day: 1440,
        }
    }
}

impl TrustSystem {
    /// Get interaction count from state
    fn get_interaction_count(&self, state: &CoreState) -> usize {
        state
            .properties
            .get("recent_interaction_count")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    }

    /// Check if agent had recent interactions
    fn had_interactions(&self, state: &CoreState) -> bool {
        self.get_interaction_count(state) > 0
    }
}

impl ConditionSystem for TrustSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: TRUST_SYSTEM_ID,
            name: "trust".to_string(),
            version: "1.0.0".to_string(),
            description: "Trust building and erosion".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Active if there were recent interactions
        if self.had_interactions(state) {
            ConditionCheckResult::Active
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, _ctx: &TickContext) -> Vec<AnyEvent> {
        // Note: In a full implementation, this would process individual
        // relationship records. For now, we emit a placeholder event
        // indicating trust processing occurred.

        // Clear interaction count
        state
            .properties
            .insert("recent_interaction_count".to_string(), "0".to_string());

        // In practice, the runtime would track relationships separately
        // and this system would update them based on interaction logs

        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;

    use uuid::Uuid;

    fn make_agent(interactions: usize) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state.properties.insert(
            "recent_interaction_count".to_string(),
            interactions.to_string(),
        );
        state
    }

    #[test]
    fn test_interaction_check() {
        let system = TrustSystem::default();

        // Has interactions
        let state = make_agent(5);
        assert!(system.had_interactions(&state));

        // No interactions
        let state = make_agent(0);
        assert!(!system.had_interactions(&state));
    }
}
