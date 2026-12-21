//! Demographics systems: aging, mortality, fertility

mod aging;
mod fertility;
mod mortality;

pub use aging::AgingSystem;
pub use fertility::FertilitySystem;
pub use mortality::MortalitySystem;
