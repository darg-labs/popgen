//! Formal state machine for simulation lifecycle
//!
//! This module provides a `SimulationState` enum with guarded transitions,
//! ensuring the simulation lifecycle is always in a valid state.

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Events that drive state transitions
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateEvent {
    /// Request to start the simulation
    Start,
    /// Runtime has finished initialization and is ready to run
    RuntimeReady,
    /// Request to pause the simulation
    Pause,
    /// Request to resume the simulation
    Resume,
    /// Request to stop the simulation
    Stop,
    /// A tick has been executed
    Tick {
        /// Tick number that was just executed.
        tick: u64,
    },
    /// An error occurred
    Error {
        /// Description of the error.
        reason: String,
    },
    /// Shutdown requested
    Shutdown,
    /// Recovery completed
    Recovered,
}

/// The simulation lifecycle state machine
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimulationState {
    /// Simulation is stopped (not started)
    Stopped,
    /// Simulation is starting up (initializing runtime, loading snapshot)
    Starting {
        /// When the start was requested.
        #[serde(with = "popgen_core::time::rfc3339")]
        since: Timestamp,
    },
    /// Simulation is running
    Running {
        /// Last executed tick.
        tick: u64,
        /// When the simulation entered this state.
        #[serde(with = "popgen_core::time::rfc3339")]
        since: Timestamp,
    },
    /// Simulation is pausing (transitioning)
    Pausing {
        /// Tick at which the pause was requested.
        tick: u64,
    },
    /// Simulation is paused
    Paused {
        /// Tick at which the simulation paused.
        tick: u64,
        /// When the simulation paused.
        #[serde(with = "popgen_core::time::rfc3339")]
        since: Timestamp,
    },
    /// Simulation is resuming (transitioning)
    Resuming,
    /// Simulation is shutting down
    ShuttingDown {
        /// When the shutdown was requested.
        #[serde(with = "popgen_core::time::rfc3339")]
        since: Timestamp,
    },
    /// Simulation is in an error state
    Error {
        /// Description of the error.
        reason: String,
        /// When the error occurred.
        #[serde(with = "popgen_core::time::rfc3339")]
        since: Timestamp,
    },
}

impl SimulationState {
    /// Create a new state machine in the Stopped state
    pub fn new() -> Self {
        Self::Stopped
    }

    /// Attempt a state transition
    pub fn transition(&mut self, event: StateEvent) -> Result<(), StateError> {
        let new_state = match (&self, event) {
            // Stopped transitions
            (SimulationState::Stopped, StateEvent::Start) => SimulationState::Starting {
                since: Timestamp::now(),
            },
            (SimulationState::Stopped, StateEvent::Shutdown) => SimulationState::ShuttingDown {
                since: Timestamp::now(),
            },

            // Starting transitions
            (SimulationState::Starting { .. }, StateEvent::RuntimeReady) => {
                SimulationState::Running {
                    tick: 0,
                    since: Timestamp::now(),
                }
            }
            (SimulationState::Starting { .. }, StateEvent::Error { reason }) => {
                SimulationState::Error {
                    reason,
                    since: Timestamp::now(),
                }
            }
            (SimulationState::Starting { .. }, StateEvent::Shutdown) => {
                SimulationState::ShuttingDown {
                    since: Timestamp::now(),
                }
            }

            // Running transitions
            (SimulationState::Running { tick, .. }, StateEvent::Pause) => {
                SimulationState::Pausing { tick: *tick }
            }
            (SimulationState::Running { .. }, StateEvent::Stop) => SimulationState::Stopped,
            (SimulationState::Running { .. }, StateEvent::Tick { tick }) => {
                SimulationState::Running {
                    tick,
                    since: Timestamp::now(),
                }
            }
            (SimulationState::Running { .. }, StateEvent::Error { reason }) => {
                SimulationState::Error {
                    reason,
                    since: Timestamp::now(),
                }
            }
            (SimulationState::Running { .. }, StateEvent::Shutdown) => {
                SimulationState::ShuttingDown {
                    since: Timestamp::now(),
                }
            }

            // Pausing transitions
            (SimulationState::Pausing { tick, .. }, StateEvent::Pause) => SimulationState::Paused {
                tick: *tick,
                since: Timestamp::now(),
            },
            (SimulationState::Pausing { .. }, StateEvent::Stop) => SimulationState::Stopped,

            // Paused transitions
            (SimulationState::Paused { .. }, StateEvent::Resume) => SimulationState::Resuming,
            (SimulationState::Paused { .. }, StateEvent::Stop) => SimulationState::Stopped,
            (SimulationState::Paused { .. }, StateEvent::Shutdown) => {
                SimulationState::ShuttingDown {
                    since: Timestamp::now(),
                }
            }

            // Resuming transitions
            (SimulationState::Resuming, StateEvent::RuntimeReady) => SimulationState::Running {
                tick: 0,
                since: Timestamp::now(),
            },
            (SimulationState::Resuming, StateEvent::Error { reason }) => SimulationState::Error {
                reason,
                since: Timestamp::now(),
            },

            // ShuttingDown transitions
            (SimulationState::ShuttingDown { .. }, StateEvent::Stop) => SimulationState::Stopped,

            // Error transitions
            (SimulationState::Error { .. }, StateEvent::Recovered) => SimulationState::Stopped,
            (SimulationState::Error { .. }, StateEvent::Shutdown) => {
                SimulationState::ShuttingDown {
                    since: Timestamp::now(),
                }
            }
            (SimulationState::Error { .. }, StateEvent::Stop) => SimulationState::Stopped,

            // Invalid transitions
            (from, event) => {
                return Err(StateError::InvalidTransition {
                    from: format!("{:?}", from),
                    event: format!("{:?}", event),
                });
            }
        };

        *self = new_state;
        Ok(())
    }

    /// Check if the simulation is in a running state (or transitioning to it)
    pub fn is_active(&self) -> bool {
        matches!(
            self,
            SimulationState::Running { .. }
                | SimulationState::Starting { .. }
                | SimulationState::Resuming
        )
    }

    /// Check if the simulation is running (not transitioning)
    pub fn is_running(&self) -> bool {
        matches!(self, SimulationState::Running { .. })
    }

    /// Check if the simulation is paused
    pub fn is_paused(&self) -> bool {
        matches!(self, SimulationState::Paused { .. })
    }

    /// Check if the simulation is stopped
    pub fn is_stopped(&self) -> bool {
        matches!(self, SimulationState::Stopped)
    }

    /// Check if the simulation is in an error state
    pub fn is_error(&self) -> bool {
        matches!(self, SimulationState::Error { .. })
    }

    /// Get the current tick if available
    pub fn tick(&self) -> Option<u64> {
        match self {
            SimulationState::Running { tick, .. } => Some(*tick),
            SimulationState::Pausing { tick, .. } => Some(*tick),
            SimulationState::Paused { tick, .. } => Some(*tick),
            _ => None,
        }
    }
}

impl Default for SimulationState {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors that can occur during state transitions
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// Attempted an invalid state transition
    InvalidTransition {
        /// The state the machine was in.
        from: String,
        /// The event that could not be applied.
        event: String,
    },
    /// State machine is in an unexpected state
    UnexpectedState {
        /// The state that was expected.
        expected: String,
        /// The state the machine was actually in.
        actual: String,
    },
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::InvalidTransition { from, event } => {
                write!(
                    f,
                    "Invalid transition: cannot apply {:?} from state {:?}",
                    event, from
                )
            }
            StateError::UnexpectedState { expected, actual } => {
                write!(
                    f,
                    "Unexpected state: expected {:?}, got {:?}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for StateError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_start_transition() {
        let mut state = SimulationState::Stopped;
        assert!(state.transition(StateEvent::Start).is_ok());
        assert!(matches!(state, SimulationState::Starting { .. }));
    }

    #[test]
    fn test_invalid_transition_running_to_start() {
        let mut state = SimulationState::Running {
            tick: 0,
            since: Timestamp::now(),
        };
        assert!(state.transition(StateEvent::Start).is_err());
    }

    #[test]
    fn test_full_lifecycle() {
        let mut state = SimulationState::Stopped;

        // Start
        state.transition(StateEvent::Start).unwrap();
        assert!(state.is_active());

        // Runtime ready
        state.transition(StateEvent::RuntimeReady).unwrap();
        assert!(state.is_running());

        // Tick
        state.transition(StateEvent::Tick { tick: 1 }).unwrap();
        assert_eq!(state.tick(), Some(1));

        // Pause
        state.transition(StateEvent::Pause).unwrap();
        assert!(matches!(state, SimulationState::Pausing { .. }));

        state.transition(StateEvent::Pause).unwrap();
        assert!(state.is_paused());

        // Resume
        state.transition(StateEvent::Resume).unwrap();
        assert!(matches!(state, SimulationState::Resuming));

        state.transition(StateEvent::RuntimeReady).unwrap();
        assert!(state.is_running());

        // Stop
        state.transition(StateEvent::Stop).unwrap();
        assert!(state.is_stopped());
    }

    #[test]
    fn test_error_recovery() {
        let mut state = SimulationState::Running {
            tick: 10,
            since: Timestamp::now(),
        };

        state
            .transition(StateEvent::Error {
                reason: "LLM timeout".to_string(),
            })
            .unwrap();
        assert!(state.is_error());

        state.transition(StateEvent::Recovered).unwrap();
        assert!(state.is_stopped());
    }
}
