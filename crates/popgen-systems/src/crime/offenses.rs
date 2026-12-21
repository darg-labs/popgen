//! Offense system - criminal behavior based on needs and circumstances

use crate::common::system_rng;
use crate::common::{
    check_probability, get_agent_age, get_property_bool, get_property_f32, is_adult,
    OFFENSE_SYSTEM_ID,
};
use popgen_core::agent::CoreState;
use popgen_core::plugin::{
    AnyEvent, ConditionCheckResult, ConditionSystem, PluginMeta, TickContext,
};

/// Types of offenses
#[derive(Debug, Clone, Copy)]
pub enum OffenseType {
    /// Theft due to financial need
    Theft,
    /// Assault due to aggression/anger
    Assault,
    /// Vandalism
    #[allow(dead_code)] // not produced by the offense model yet
    Vandalism,
}

/// System that handles criminal behavior
pub struct OffenseSystem {
    /// Financial threshold below which theft risk increases
    pub financial_threshold: f32,
    /// Base daily probability of theft when financially desperate
    pub theft_rate: f32,
    /// Aggression threshold for assault risk
    pub aggression_threshold: f32,
    /// Base daily probability of assault when aggressive
    pub assault_rate: f32,
    /// Ticks per day
    pub ticks_per_day: u64,
}

impl Default for OffenseSystem {
    fn default() -> Self {
        Self {
            financial_threshold: -200.0, // Very negative savings
            theft_rate: 0.01,            // 1% daily when desperate
            aggression_threshold: 0.7,   // High arousal + negative dominance
            assault_rate: 0.005,         // 0.5% daily when aggressive
            ticks_per_day: 1440,
        }
    }
}

impl OffenseSystem {
    /// Check if agent is at risk of theft
    fn is_theft_risk(&self, state: &CoreState) -> bool {
        let savings = get_property_f32(state, "savings").unwrap_or(0.0);
        let incarcerated = get_property_bool(state, "incarcerated").unwrap_or(false);

        savings < self.financial_threshold && !incarcerated
    }

    /// Check if agent is at risk of assault
    fn is_assault_risk(&self, state: &CoreState) -> bool {
        let arousal = get_property_f32(state, "emotion_arousal").unwrap_or(0.0);
        let pleasure = get_property_f32(state, "emotion_pleasure").unwrap_or(0.0);
        let incarcerated = get_property_bool(state, "incarcerated").unwrap_or(false);

        arousal > self.aggression_threshold && pleasure < 0.0 && !incarcerated
    }

    /// Determine which offense occurs
    fn commit_offense(&self, state: &CoreState, ctx: &TickContext) -> Option<OffenseType> {
        let mut rng = system_rng(ctx, state, OFFENSE_SYSTEM_ID.0.as_u128() as u64);

        // Check theft first (more common)
        if self.is_theft_risk(state) && check_probability(&mut rng, self.theft_rate) {
            return Some(OffenseType::Theft);
        }

        // Check assault
        if self.is_assault_risk(state) && check_probability(&mut rng, self.assault_rate) {
            return Some(OffenseType::Assault);
        }

        None
    }
}

impl ConditionSystem for OffenseSystem {
    fn metadata(&self) -> PluginMeta {
        PluginMeta {
            id: OFFENSE_SYSTEM_ID,
            name: "offenses".to_string(),
            version: "1.0.0".to_string(),
            description: "Criminal behavior based on circumstances".to_string(),
            author: "popgen".to_string(),
        }
    }

    fn check(&self, state: &CoreState, ctx: &TickContext) -> ConditionCheckResult {
        // Only check once per day
        if !ctx.tick.is_multiple_of(self.ticks_per_day) {
            return ConditionCheckResult::Inactive;
        }

        // Only adults can commit offenses
        let age = match get_agent_age(state) {
            Some(a) => a,
            None => return ConditionCheckResult::Inactive,
        };

        if !is_adult(age) {
            return ConditionCheckResult::Inactive;
        }

        // Check if any risk factors present
        if self.is_theft_risk(state) || self.is_assault_risk(state) {
            ConditionCheckResult::Active
        } else {
            ConditionCheckResult::Inactive
        }
    }

    fn apply(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let mut events = vec![];

        if let Some(offense) = self.commit_offense(state, ctx) {
            let offense_kind = match offense {
                OffenseType::Theft => "theft",
                OffenseType::Assault => "assault",
                OffenseType::Vandalism => "vandalism",
            };

            events.push(AnyEvent::PluginEvent {
                source: OFFENSE_SYSTEM_ID,
                kind: format!("offense_{}", offense_kind),
                affected_agents: vec![state.id],
                data: vec![],
            });

            // Mark that an offense was committed (for justice system)
            state
                .properties
                .insert("pending_offense".to_string(), offense_kind.to_string());
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;

    use uuid::Uuid;

    fn make_agent(savings: f32, arousal: f32, pleasure: f32) -> CoreState {
        let mut state = CoreState {
            id: AgentId(Uuid::new_v4()),
            name: "Test Agent".to_string(),
            ..Default::default()
        };
        state.properties.insert("age".to_string(), "30".to_string());
        state
            .properties
            .insert("savings".to_string(), savings.to_string());
        state
            .properties
            .insert("emotion_arousal".to_string(), arousal.to_string());
        state
            .properties
            .insert("emotion_pleasure".to_string(), pleasure.to_string());
        state
    }

    #[test]
    fn test_theft_risk() {
        let system = OffenseSystem::default();

        // Financially desperate
        let state = make_agent(-300.0, 0.0, 0.0);
        assert!(system.is_theft_risk(&state));

        // Financially stable
        let state = make_agent(100.0, 0.0, 0.0);
        assert!(!system.is_theft_risk(&state));
    }

    #[test]
    fn test_assault_risk() {
        let system = OffenseSystem::default();

        // Highly aggressive
        let state = make_agent(0.0, 0.8, -0.5);
        assert!(system.is_assault_risk(&state));

        // Calm
        let state = make_agent(0.0, 0.2, 0.3);
        assert!(!system.is_assault_risk(&state));
    }
}
