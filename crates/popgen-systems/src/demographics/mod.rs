//! Demographics systems: aging, mortality, fertility

mod aging;
mod mortality;
mod fertility;

pub use aging::AgingSystem;
pub use mortality::MortalitySystem;
pub use fertility::FertilitySystem;
