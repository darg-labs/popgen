//! Common utilities for condition systems

use popgen_core::agent::CoreState;
use popgen_core::ids::ConditionId;
use popgen_core::plugin::TickContext;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use uuid::uuid;

// System IDs - deterministic UUIDs for each built-in system
// Using namespace-based UUIDs for consistency

/// Aging system ID
pub const AGING_SYSTEM_ID: ConditionId = ConditionId(uuid!("00000000-0000-0000-0000-000000000001"));
/// Mortality system ID
pub const MORTALITY_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000002"));
/// Fertility system ID
pub const FERTILITY_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000003"));
/// Employment system ID
pub const EMPLOYMENT_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000010"));
/// Income system ID
pub const INCOME_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000011"));
/// Depression system ID
pub const DEPRESSION_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000020"));
/// Anxiety system ID
pub const ANXIETY_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000021"));
/// Offense system ID
pub const OFFENSE_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000030"));
/// Justice system ID
pub const JUSTICE_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000031"));
/// Trust system ID
pub const TRUST_SYSTEM_ID: ConditionId = ConditionId(uuid!("00000000-0000-0000-0000-000000000040"));
/// Closeness system ID
pub const CLOSENESS_SYSTEM_ID: ConditionId =
    ConditionId(uuid!("00000000-0000-0000-0000-000000000041"));

/// Check if a probabilistic event occurs
pub fn check_probability<R: Rng>(rng: &mut R, probability: f32) -> bool {
    rng.gen::<f32>() < probability
}

/// Deterministic per-(agent, tick, system) RNG derived from the master seed.
///
/// Lets condition systems produce reproducible randomness: the same master seed
/// yields the same demographic/economic/etc. event realizations, independent of
/// agent iteration order. `salt` distinguishes systems so they don't share a
/// stream for the same agent and tick — pass the system's `ConditionId` low bits
/// (e.g. `MORTALITY_SYSTEM_ID.0.as_u128() as u64`).
pub fn system_rng(ctx: &TickContext, state: &CoreState, salt: u64) -> StdRng {
    let uuid = state.id.0.as_u128();
    let id_mix = (uuid as u64) ^ ((uuid >> 64) as u64);
    let seed = ctx.seed
        ^ ctx.tick.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ id_mix.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ salt.wrapping_mul(0xCA5A_8E2D_3F1B_47C9);
    StdRng::seed_from_u64(seed)
}

/// Calculate age-adjusted probability using a bell curve
/// - `base`: Base probability at peak age
/// - `age`: Current age
/// - `peak_age`: Age at which probability is highest
/// - `spread`: How quickly probability decreases from peak (higher = slower decay)
pub fn age_adjusted_probability(base: f32, age: u32, peak_age: u32, spread: f32) -> f32 {
    let age_diff = (age as f32 - peak_age as f32).abs();
    let factor = (-age_diff * age_diff / (2.0 * spread * spread)).exp();
    base * factor
}

/// Get agent age from core state properties
pub fn get_agent_age(state: &CoreState) -> Option<u32> {
    state.properties.get("age").and_then(|v| v.parse().ok())
}

/// Get agent property as string
pub fn get_property<'a>(state: &'a CoreState, key: &str) -> Option<&'a String> {
    state.properties.get(key)
}

/// Get agent property as f32
pub fn get_property_f32(state: &CoreState, key: &str) -> Option<f32> {
    state.properties.get(key).and_then(|v| v.parse().ok())
}

/// Get agent property as bool
pub fn get_property_bool(state: &CoreState, key: &str) -> Option<bool> {
    state.properties.get(key).map(|v| v == "true" || v == "1")
}

/// Set agent property
pub fn set_property(state: &mut CoreState, key: &str, value: impl ToString) {
    state.properties.insert(key.to_string(), value.to_string());
}

/// Calculate daily probability from annual rate
/// Assumes 365 days per year
pub fn annual_to_daily_probability(annual_rate: f32) -> f32 {
    // P(daily) = 1 - (1 - P(annual))^(1/365)
    1.0 - (1.0 - annual_rate).powf(1.0 / 365.0)
}

/// Ages 0-12
pub fn is_child(age: u32) -> bool {
    age < 13
}

/// Ages 13-17
pub fn is_teenager(age: u32) -> bool {
    (13..18).contains(&age)
}

/// Ages 18-64
pub fn is_adult(age: u32) -> bool {
    (18..65).contains(&age)
}

/// Ages 65 and over
pub fn is_elderly(age: u32) -> bool {
    age >= 65
}

/// Ages 18-66
pub fn is_working_age(age: u32) -> bool {
    (18..67).contains(&age)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_system_rng_is_deterministic() {
        use popgen_core::agent::CoreState;
        use rand::Rng;

        let state = CoreState::default();
        let ctx = TickContext {
            time: jiff::Timestamp::now(),
            delta: std::time::Duration::from_millis(1),
            tick: 7,
            seed: 42,
        };

        // Same (seed, tick, agent, salt) → identical stream.
        let a: u64 = system_rng(&ctx, &state, 1).gen();
        let b: u64 = system_rng(&ctx, &state, 1).gen();
        assert_eq!(a, b, "same inputs must yield the same RNG output");

        // Different salt (system) or seed → different stream.
        let other_salt: u64 = system_rng(&ctx, &state, 2).gen();
        assert_ne!(a, other_salt, "different salt should diverge");
        let other_seed_ctx = TickContext {
            seed: 43,
            ..ctx.clone()
        };
        let other_seed: u64 = system_rng(&other_seed_ctx, &state, 1).gen();
        assert_ne!(a, other_seed, "different master seed should diverge");
    }

    #[test]
    fn test_check_probability() {
        let mut rng = rand::thread_rng();

        // With 100% probability, should always return true
        for _ in 0..100 {
            assert!(check_probability(&mut rng, 1.0));
        }

        // With 0% probability, should always return false
        for _ in 0..100 {
            assert!(!check_probability(&mut rng, 0.0));
        }
    }

    #[test]
    fn test_age_adjusted_probability() {
        let base = 0.1;
        let peak = 30;
        let spread = 10.0;

        // At peak age, should equal base
        let at_peak = age_adjusted_probability(base, 30, peak, spread);
        assert!((at_peak - base).abs() < 0.001);

        // Away from peak, should be less than base
        let away_from_peak = age_adjusted_probability(base, 50, peak, spread);
        assert!(away_from_peak < base);
    }

    #[test]
    fn test_life_stages() {
        assert!(is_child(10));
        assert!(!is_child(15));

        assert!(is_teenager(15));
        assert!(!is_teenager(10));

        assert!(is_adult(30));
        assert!(!is_adult(10));

        assert!(is_elderly(70));
        assert!(!is_elderly(60));

        assert!(is_working_age(30));
        assert!(!is_working_age(70));
    }

    #[test]
    fn test_annual_to_daily() {
        // 1% annual rate
        let daily = annual_to_daily_probability(0.01);
        assert!(daily > 0.0 && daily < 0.01);

        // The compounded daily should roughly equal annual
        let compounded = 1.0 - (1.0 - daily).powi(365);
        assert!((compounded - 0.01).abs() < 0.001);
    }
}
