//! Employment system - jobs, employment status, job seeking

use crate::common::{
    check_probability, get_agent_age, get_property_bool, is_working_age, set_property, system_rng,
    EMPLOYMENT_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles employment status changes
pub struct EmploymentSystem {
    /// Daily probability of finding a job when unemployed
    pub job_find_rate: f32,
    /// Daily probability of losing a job when employed
    pub job_loss_rate: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for EmploymentSystem {
    fn default() -> Self {
        Self {
            job_find_rate: 0.02,  // 2% daily chance of finding job
            job_loss_rate: 0.001, // 0.1% daily chance of losing job
            ticks_per_day: 1440,
        }
    }
}

impl EmploymentSystem {
    /// Check if agent should be seeking employment
    fn should_seek_job(&self, state: &CoreState) -> bool {
        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return false,
        };

        // Must be working age and not employed
        is_working_age(age) && !get_property_bool(state, "employed").unwrap_or(false)
    }

    /// Check if agent is currently employed
    fn is_employed(&self, state: &CoreState) -> bool {
        get_property_bool(state, "employed").unwrap_or(false)
    }
}

impl ConditionSystem for EmploymentSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: EMPLOYMENT_SYSTEM_ID,
            name: "employment".to_string(),
            version: "1.0.0".to_string(),
            description: "Job seeking and employment status".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return ConditionCheckResult::Inactive,
        };

        if !is_working_age(age) {
            return ConditionCheckResult::Inactive;
        }

        ConditionCheckResult::Active
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut rng = system_rng(ctx, state, EMPLOYMENT_SYSTEM_ID.0.as_u128() as u64);
        let mut events = vec![];

        if self.is_employed(state) {
            // Check for job loss
            if check_probability(&mut rng, self.job_loss_rate) {
                set_property(state, "employed", "false");
                events.push(AnyEvent::PluginEvent {
                    source: EMPLOYMENT_SYSTEM_ID,
                    kind: "job_lost".to_string(),
                    affected_agents: vec![state.id],
                    data: vec![],
                });
            }
        } else if self.should_seek_job(state) {
            // Check for finding a job
            if check_probability(&mut rng, self.job_find_rate) {
                set_property(state, "employed", "true");
                events.push(AnyEvent::PluginEvent {
                    source: EMPLOYMENT_SYSTEM_ID,
                    kind: "job_found".to_string(),
                    affected_agents: vec![state.id],
                    data: vec![],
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

    fn make_agent(age: u32, employed: bool) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state.properties.insert("age".to_string(), age.to_string());
        state
            .properties
            .insert("employed".to_string(), employed.to_string());
        state
    }

    #[test]
    fn test_employment_eligibility() {
        let system = EmploymentSystem::default();

        // Working age, unemployed - should seek job
        let state = make_agent(30, false);
        assert!(system.should_seek_job(&state));

        // Working age, employed - should not seek job
        let state = make_agent(30, true);
        assert!(!system.should_seek_job(&state));

        // Too young
        let state = make_agent(15, false);
        assert!(!system.should_seek_job(&state));

        // Too old
        let state = make_agent(70, false);
        assert!(!system.should_seek_job(&state));
    }
}
