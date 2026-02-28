//! Event module - event bus and routing

mod bus;
mod router;

pub use bus::{EventBus, EventBusConfig, EventEnvelope, SharedEventBus};
pub use router::{EventRouter, SharedEventRouter};
