//! Mortality system - death from age and illness

use crate::common::{
    annual_to_daily_probability, check_probability, get_agent_age, system_rng, MORTALITY_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles agent mortality
pub struct MortalitySystem {
    /// Base annual mortality rate (for young adults)
    pub base_rate: f32,
    /// Age at which mortality starts increasing
    pub mortality_onset_age: u32,
    /// Rate of increase per year after onset
    pub increase_per_year: f32,
    /// Maximum annual mortality rate
    pub max_rate: f32,
    /// Ticks per day (mortality checked daily)
    pub ticks_per_day: u64,
}

impl Default for MortalitySystem {
    fn default() -> Self {
        Self {
            base_rate: 0.001, // 0.1% annual mortality for young adults
            mortality_onset_age: 50,
            increase_per_year: 0.005, // 0.5% increase per year after 50
            max_rate: 0.25,           // 25% max annual mortality
            ticks_per_day: 1440,
        }
    }
}

impl MortalitySystem {
    /// Calculate mortality rate for a given age
    fn calculate_mortality_rate(&self, age: u32) -> f32 {
        if age < 5 {
            // Infant/toddler mortality slightly higher
            self.base_rate * 2.0
        } else if age < self.mortality_onset_age {
            self.base_rate
        } else {
            let years_over = age - self.mortality_onset_age;
            let rate = self.base_rate + (years_over as f32 * self.increase_per_year);
            rate.min(self.max_rate)
        }
    }

    /// Determine cause of death based on age
    fn determine_cause(&self, age: u32, rng: &mut impl rand::Rng) -> String {
        if age < 1 {
            "sudden_infant_death".to_string()
        } else if age < 18 {
            "accident".to_string()
        } else if age < 50 {
            // Random causes for adults
            let causes = ["accident", "illness", "heart_disease"];
            causes[rng.gen::<usize>() % causes.len()].to_string()
        } else if age < 70 {
            let causes = ["heart_disease", "cancer", "stroke", "illness"];
            causes[rng.gen::<usize>() % causes.len()].to_string()
        } else {
            "natural_causes".to_string()
        }
    }
}

impl ConditionSystem for MortalitySystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: MORTALITY_SYSTEM_ID,
            name: "mortality".to_string(),
            version: "1.0.0".to_string(),
            description: "Death from age and illness".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Must have age to die
        if get_agent_age(state).is_none() {
            return ConditionCheckResult::Inactive;
        }

        ConditionCheckResult::Active
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut rng = system_rng(ctx, state, MORTALITY_SYSTEM_ID.0.as_u128() as u64);

        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return vec![],
        };

        let annual_rate = self.calculate_mortality_rate(age);
        let daily_rate = annual_to_daily_probability(annual_rate);

        if check_probability(&mut rng, daily_rate) {
            let cause = self.determine_cause(age, &mut rng);
            vec![AnyEvent::Death {
                agent_id: state.id,
                cause,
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
    fn test_mortality_rate_calculation() {
        let system = MortalitySystem::default();

        // Young adult
        let rate_30 = system.calculate_mortality_rate(30);
        assert!((rate_30 - 0.001).abs() < 0.0001);

        // After onset
        let rate_60 = system.calculate_mortality_rate(60);
        assert!(rate_60 > 0.001);

        // Very old - should be capped
        let rate_100 = system.calculate_mortality_rate(100);
        assert!(rate_100 <= 0.25);
    }

    #[test]
    fn test_infant_mortality() {
        let system = MortalitySystem::default();
        let rate = system.calculate_mortality_rate(0);
        assert!(rate > system.base_rate); // Higher for infants
    }
}
