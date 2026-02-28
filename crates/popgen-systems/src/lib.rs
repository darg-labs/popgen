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

    /// Create a registry with all default systems
    pub fn with_defaults() -> Self {
        let mut registry = Self::new();

        // Demographics
        registry.register(Box::new(AgingSystem::default()));
        registry.register(Box::new(MortalitySystem::default()));
        registry.register(Box::new(FertilitySystem::default()));

        // Economy
        registry.register(Box::new(EmploymentSystem::default()));
        registry.register(Box::new(IncomeSystem::default()));

        // Mental Health
        registry.register(Box::new(DepressionSystem::default()));
        registry.register(Box::new(AnxietySystem::default()));

        // Crime
        registry.register(Box::new(OffenseSystem::default()));
        registry.register(Box::new(JusticeSystem::default()));

        // Relationships
        registry.register(Box::new(TrustSystem::default()));
        registry.register(Box::new(ClosenessSystem::default()));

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
