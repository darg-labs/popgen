//! Income system - wages, expenses, and savings

use crate::common::{get_property_bool, get_property_f32, set_property, INCOME_SYSTEM_ID};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// System that handles income and expenses
pub struct IncomeSystem {
    /// Base daily income when employed
    pub base_income: f32,
    /// Base daily expenses
    pub base_expenses: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for IncomeSystem {
    fn default() -> Self {
        Self {
            base_income: 100.0,  // Daily income when employed
            base_expenses: 50.0, // Daily expenses
            ticks_per_day: 1440,
        }
    }
}

impl IncomeSystem {
    /// Get current savings
    fn get_savings(&self, state: &CoreState) -> f32 {
        get_property_f32(state, "savings").unwrap_or(0.0)
    }

    /// Check if employed
    fn is_employed(&self, state: &CoreState) -> bool {
        get_property_bool(state, "employed").unwrap_or(false)
    }
}

impl ConditionSystem for IncomeSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: INCOME_SYSTEM_ID,
            name: "income".to_string(),
            version: "1.0.0".to_string(),
            description: "Income, expenses, and savings".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, _state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only process once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        ConditionCheckResult::Active
    }

    fn apply(&self, state: &mut CoreState, _ctx: &TickContext) -> Vec<AnyEvent> {
        let mut events = vec![];
        let mut savings = self.get_savings(state);
        let old_savings = savings;

        // Add income if employed
        if self.is_employed(state) {
            savings += self.base_income;
        }

        // Subtract expenses
        savings -= self.base_expenses;

        // Update savings
        set_property(state, "savings", savings);

        // Emit event if savings changed significantly
        let change = savings - old_savings;
        if change.abs() > 10.0 {
            events.push(AnyEvent::NeedChange {
                agent_id: state.id,
                need: "financial".to_string(),
                value: savings,
            });
        }

        // Check for financial distress
        if savings < -100.0 && old_savings >= -100.0 {
            events.push(AnyEvent::PluginEvent {
                source: INCOME_SYSTEM_ID,
                kind: "financial_distress".to_string(),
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

    fn make_agent(employed: bool, savings: f32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state
            .properties
            .insert("employed".to_string(), employed.to_string());
        state
            .properties
            .insert("savings".to_string(), savings.to_string());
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
    fn test_income_when_employed() {
        let system = IncomeSystem::default();
        let mut state = make_agent(true, 100.0);
        let ctx = make_ctx(0);

        system.apply(&mut state, &ctx);

        let new_savings = get_property_f32(&state, "savings").unwrap();
        // 100 + 100 (income) - 50 (expenses) = 150
        assert!((new_savings - 150.0).abs() < 0.01);
    }

    #[test]
    fn test_expenses_when_unemployed() {
        let system = IncomeSystem::default();
        let mut state = make_agent(false, 100.0);
        let ctx = make_ctx(0);

        system.apply(&mut state, &ctx);

        let new_savings = get_property_f32(&state, "savings").unwrap();
        // 100 + 0 (no income) - 50 (expenses) = 50
        assert!((new_savings - 50.0).abs() < 0.01);
    }
}
