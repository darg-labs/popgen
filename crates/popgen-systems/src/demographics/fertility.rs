//! Fertility system - birth and family formation

use crate::common::{
    age_adjusted_probability, annual_to_daily_probability, check_probability, get_agent_age,
    get_property_bool, system_rng, FERTILITY_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles fertility and childbirth
pub struct FertilitySystem {
    /// Base annual fertility rate at peak age
    pub base_rate: f32,
    /// Peak fertility age
    pub peak_age: u32,
    /// Spread of fertility curve
    pub spread: f32,
    /// Minimum age for fertility
    pub min_age: u32,
    /// Maximum age for fertility
    pub max_age: u32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for FertilitySystem {
    fn default() -> Self {
        Self {
            base_rate: 0.1,   // 10% annual fertility at peak
            peak_age: 28,     // Peak fertility at 28
            spread: 8.0,      // Spread of curve
            min_age: 18,      // Minimum age for fertility
            max_age: 45,      // Maximum age for fertility
            ticks_per_day: 1440,
        }
    }
}

impl FertilitySystem {
    /// Calculate fertility rate for a given age
    fn calculate_fertility_rate(&self, age: u32) -> f32 {
        if age < self.min_age || age > self.max_age {
            return 0.0;
        }

        age_adjusted_probability(self.base_rate, age, self.peak_age, self.spread)
    }

    /// Check if agent is eligible for fertility check
    fn is_eligible(&self, state: &CoreState) -> bool {
        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return false,
        };

        // Must be within fertile age range
        if age < self.min_age || age > self.max_age {
            return false;
        }

        // Check if female (if gender is tracked)
        if let Some(gender) = state.properties.get("gender") {
            if gender != "female" && gender != "F" {
                return false;
            }
        }

        // Check if already pregnant
        if get_property_bool(state, "pregnant").unwrap_or(false) {
            return false;
        }

        true
    }
}

impl ConditionSystem for FertilitySystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: FERTILITY_SYSTEM_ID,
            name: "fertility".to_string(),
            version: "1.0.0".to_string(),
            description: "Birth and family formation".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if ctx.tick % self.ticks_per_day != 0 {
            return ConditionCheckResult::Inactive;
        }

        if self.is_eligible(state) {
            ConditionCheckResult::Active
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut rng = system_rng(ctx, state, FERTILITY_SYSTEM_ID.0.as_u128() as u64);

        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return vec![],
        };

        let annual_rate = self.calculate_fertility_rate(age);
        let daily_rate = annual_to_daily_probability(annual_rate);

        if check_probability(&mut rng, daily_rate) {
            // Birth event - actual agent creation handled by runtime
            vec![AnyEvent::Birth {
                agent_id: state.id, // This will be replaced with new agent's ID by runtime
                parents: Some((state.id, state.id)), // Placeholder - partner should be tracked
                location: state.location,
            }]
        } else {
            vec![]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fertility_rate_calculation() {
        let system = FertilitySystem::default();

        // Below minimum age
        assert_eq!(system.calculate_fertility_rate(15), 0.0);

        // Above maximum age
        assert_eq!(system.calculate_fertility_rate(50), 0.0);

        // At peak age
        let rate_at_peak = system.calculate_fertility_rate(28);
        assert!((rate_at_peak - 0.1).abs() < 0.01);

        // Away from peak
        let rate_at_35 = system.calculate_fertility_rate(35);
        assert!(rate_at_35 < rate_at_peak);
    }
}
