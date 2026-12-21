//! PopGen Systems - Built-in condition systems
//!
//! This crate provides the built-in condition systems for agent simulation:
//!
//! - **Demographics**: Age progression, mortality, fertility
//! - **Economy**: Employment, income, expenses
//! - **Mental Health**: Depression, anxiety
//! - **Crime**: Offenses, justice system
//! - **Relationships**: Trust, closeness
//!
//! Each system implements the `ConditionSystem` trait from `popgen-core`
//! and can be registered with the runtime's plugin registry.

#![warn(missing_docs)]

pub mod common;
pub mod error;

pub mod crime;
pub mod demographics;
pub mod economy;
pub mod mental_health;
pub mod relationships;

// Re-export main types
pub use crime::{JusticeSystem, OffenseSystem};
pub use demographics::{AgingSystem, FertilitySystem, MortalitySystem};
pub use economy::{EmploymentSystem, IncomeSystem};
pub use error::{SystemsError, SystemsResult};
pub use mental_health::{AnxietySystem, DepressionSystem};
pub use relationships::{ClosenessSystem, TrustSystem};

// Re-export core plugin trait for convenience
pub use popgen_core::plugin::ConditionSystem;

/// Registry of all built-in condition systems
pub struct SystemsRegistry {
    systems: Vec<Box<dyn ConditionSystem>>,
}

impl SystemsRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self { systems: vec![] }
    }

    /// Create a registry with all default systems (real-world clock:
    /// 1440 ticks/day).
    pub fn with_defaults() -> Self {
        Self::with_defaults_ticks_per_day(1440)
    }

    /// Create a registry with all default systems on a configurable day length.
    ///
    /// Most systems gate their daily logic on `tick % ticks_per_day == 0`, so a
    /// small value (e.g. 1) makes them act every tick — useful for experiments
    /// where a run spans hundreds of ticks rather than days of wall-clock.
    pub fn with_defaults_ticks_per_day(ticks_per_day: u64) -> Self {
        let mut registry = Self::new();

        // Each system exposes a public `ticks_per_day`; set it on a Default.
        macro_rules! reg {
            ($ty:ty) => {{
                let mut s = <$ty>::default();
                s.ticks_per_day = ticks_per_day;
                registry.register(Box::new(s));
            }};
        }

        // Demographics
        reg!(AgingSystem);
        reg!(MortalitySystem);
        reg!(FertilitySystem);
        // Economy
        reg!(EmploymentSystem);
        reg!(IncomeSystem);
        // Mental Health
        reg!(DepressionSystem);
        reg!(AnxietySystem);
        // Crime
        reg!(OffenseSystem);
        reg!(JusticeSystem);
        // Relationships
        reg!(TrustSystem);
        reg!(ClosenessSystem);

        registry
    }

    /// Register a condition system
    pub fn register(&mut self, system: Box<dyn ConditionSystem>) {
        self.systems.push(system);
    }

    /// Get all registered systems
    pub fn systems(&self) -> &[Box<dyn ConditionSystem>] {
        &self.systems
    }

    /// Convert registry into owned systems vector
    pub fn into_systems(self) -> Vec<Box<dyn ConditionSystem>> {
        self.systems
    }

    /// Get number of registered systems
    pub fn len(&self) -> usize {
        self.systems.len()
    }

    /// Check if registry is empty
    pub fn is_empty(&self) -> bool {
        self.systems.is_empty()
    }
}

impl Default for SystemsRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_registry() {
        let registry = SystemsRegistry::with_defaults();
        assert!(registry.len() >= 10); // At least 10 systems
    }

    #[test]
    fn test_custom_registry() {
        let mut registry = SystemsRegistry::new();
        assert!(registry.is_empty());

        registry.register(Box::new(AgingSystem::default()));
        assert_eq!(registry.len(), 1);
    }
}
