//! Circuit breaker pattern for resilient API and LLM calls
//!
//! Prevents cascading failures by opening the circuit after a threshold
//! of consecutive failures, and half-opening after a timeout to test recovery.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{info, warn};

/// Circuit breaker state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    /// Normal operation - requests pass through
    Closed,
    /// Failure threshold reached - requests are rejected immediately
    Open,
    /// Testing if the downstream has recovered
    HalfOpen,
}

/// Configuration for the circuit breaker
#[derive(Debug, Clone)]
pub struct CircuitBreakerConfig {
    /// Number of consecutive failures before opening the circuit
    pub failure_threshold: u32,
    /// Duration to wait in Open state before transitioning to HalfOpen
    pub reset_timeout: Duration,
    /// Number of successes required in HalfOpen to close the circuit
    pub half_open_successes: u32,
    /// Maximum percentage of requests to allow through in HalfOpen (0-100)
    pub half_open_rate: u32,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            reset_timeout: Duration::from_secs(30),
            half_open_successes: 2,
            half_open_rate: 50,
        }
    }
}

/// Circuit breaker for protecting downstream calls
#[derive(Debug)]
pub struct CircuitBreaker {
    config: CircuitBreakerConfig,
    state: Mutex<CircuitState>,
    failure_count: AtomicU32,
    success_count: AtomicU32,
    last_failure: Mutex<Option<Instant>>,
    last_state_change: Mutex<Instant>,
    total_requests: AtomicU32,
    total_failures: AtomicU32,
    total_successes: AtomicU32,
}

impl CircuitBreaker {
    /// Create a new circuit breaker with default config
    pub fn new() -> Self {
        Self::with_config(CircuitBreakerConfig::default())
    }

    /// Create a new circuit breaker with custom config
    pub fn with_config(config: CircuitBreakerConfig) -> Self {
        Self {
            config,
            state: Mutex::new(CircuitState::Closed),
            failure_count: AtomicU32::new(0),
            success_count: AtomicU32::new(0),
            last_failure: Mutex::new(None),
            last_state_change: Mutex::new(Instant::now()),
            total_requests: AtomicU32::new(0),
            total_failures: AtomicU32::new(0),
            total_successes: AtomicU32::new(0),
        }
    }

    /// Get the current circuit state
    pub fn state(&self) -> CircuitState {
        self.check_timeout();
        *self.state.lock().unwrap()
    }

    /// Record a successful call
    pub fn record_success(&self) {
        let mut state = self.state.lock().unwrap();
        match *state {
            CircuitState::HalfOpen => {
                let successes = self.success_count.fetch_add(1, Ordering::SeqCst) + 1;
                if successes >= self.config.half_open_successes {
                    info!("Circuit breaker closed after {} successes", successes);
                    *state = CircuitState::Closed;
                    self.failure_count.store(0, Ordering::SeqCst);
                    self.success_count.store(0, Ordering::SeqCst);
                    *self.last_state_change.lock().unwrap() = Instant::now();
                }
            }
            CircuitState::Closed => {
                self.failure_count.store(0, Ordering::SeqCst);
            }
            CircuitState::Open => {}
        }
        self.total_successes.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed call
    pub fn record_failure(&self) {
        let mut state = self.state.lock().unwrap();
        let failures = self.failure_count.fetch_add(1, Ordering::SeqCst) + 1;

        match *state {
            CircuitState::Closed => {
                if failures >= self.config.failure_threshold {
                    warn!(
                        "Circuit breaker opened after {} consecutive failures",
                        failures
                    );
                    *state = CircuitState::Open;
                    *self.last_failure.lock().unwrap() = Some(Instant::now());
                    *self.last_state_change.lock().unwrap() = Instant::now();
                }
            }
            CircuitState::HalfOpen => {
                warn!("Circuit breaker re-opened after failure in half-open state");
                *state = CircuitState::Open;
                *self.last_failure.lock().unwrap() = Some(Instant::now());
                *self.last_state_change.lock().unwrap() = Instant::now();
                self.success_count.store(0, Ordering::SeqCst);
            }
            CircuitState::Open => {}
        }
        self.total_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Check if a request should be allowed through
    pub fn allow(&self) -> bool {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.check_timeout();

        let state = *self.state.lock().unwrap();
        match state {
            CircuitState::Closed => true,
            CircuitState::Open => false,
            CircuitState::HalfOpen => {
                // Allow a percentage of requests through in half-open
                let requests = self.total_requests.load(Ordering::Relaxed);
                requests % 100 < self.config.half_open_rate
            }
        }
    }

    /// Get statistics about the circuit breaker
    pub fn stats(&self) -> CircuitStats {
        CircuitStats {
            state: self.state(),
            failure_count: self.failure_count.load(Ordering::Relaxed),
            success_count: self.success_count.load(Ordering::Relaxed),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            total_failures: self.total_failures.load(Ordering::Relaxed),
            total_successes: self.total_successes.load(Ordering::Relaxed),
        }
    }

    /// Check if the timeout has expired and transition to HalfOpen
    fn check_timeout(&self) {
        let mut state = self.state.lock().unwrap();
        if *state == CircuitState::Open {
            let last_failure = *self.last_failure.lock().unwrap();
            if let Some(last) = last_failure {
                if last.elapsed() >= self.config.reset_timeout {
                    info!("Circuit breaker transitioning to half-open");
                    *state = CircuitState::HalfOpen;
                    self.success_count.store(0, Ordering::SeqCst);
                    *self.last_state_change.lock().unwrap() = Instant::now();
                }
            }
        }
    }
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics for the circuit breaker
#[derive(Debug, Clone, Copy)]
pub struct CircuitStats {
    /// Current circuit state.
    pub state: CircuitState,
    /// Consecutive failures since the last success or state change.
    pub failure_count: u32,
    /// Consecutive successes while half-open.
    pub success_count: u32,
    /// Requests checked since creation.
    pub total_requests: u32,
    /// Failures recorded since creation.
    pub total_failures: u32,
    /// Successes recorded since creation.
    pub total_successes: u32,
}

/// A circuit breaker that can be shared across tasks
pub type SharedCircuitBreaker = Arc<CircuitBreaker>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_circuit_opens_after_failures() {
        let cb = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: 3,
            reset_timeout: Duration::from_secs(60),
            half_open_successes: 2,
            half_open_rate: 100,
        });

        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.allow());

        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.allow());
    }

    #[test]
    fn test_circuit_closes_after_successes() {
        let cb = CircuitBreaker::with_config(CircuitBreakerConfig {
            failure_threshold: 1,
            reset_timeout: Duration::from_millis(500),
            half_open_successes: 2,
            half_open_rate: 100,
        });

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // Force half-open by setting last failure to past
        *cb.last_failure.lock().unwrap() = Some(Instant::now() - Duration::from_secs(1));
        cb.check_timeout();
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        cb.record_success();
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        cb.record_success();
        assert_eq!(cb.state(), CircuitState::Closed);
    }
}
