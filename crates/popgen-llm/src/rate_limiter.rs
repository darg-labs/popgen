//! Rate limiter for API requests

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Token bucket rate limiter
pub struct RateLimiter {
    /// Request timestamps (for RPM limiting)
    request_times: Mutex<VecDeque<Instant>>,
    /// Token usage timestamps and counts (for TPM limiting)
    token_usage: Mutex<VecDeque<(Instant, usize)>>,
    /// Maximum requests per minute
    rpm_limit: u32,
    /// Maximum tokens per minute
    tpm_limit: u32,
    /// Window duration (1 minute)
    window: Duration,
}

impl RateLimiter {
    /// Create a new rate limiter
    pub fn new(rpm_limit: u32, tpm_limit: u32) -> Self {
        Self {
            request_times: Mutex::new(VecDeque::new()),
            token_usage: Mutex::new(VecDeque::new()),
            rpm_limit,
            tpm_limit,
            window: Duration::from_secs(60),
        }
    }

    /// Check if a request can be made (without recording it)
    pub fn can_request(&self, estimated_tokens: usize) -> bool {
        let now = Instant::now();

        // Check RPM
        let request_times = self.request_times.lock();
        let recent_requests = request_times
            .iter()
            .filter(|t| now.duration_since(**t) < self.window)
            .count();

        if recent_requests >= self.rpm_limit as usize {
            return false;
        }
        drop(request_times);

        // Check TPM
        let token_usage = self.token_usage.lock();
        let recent_tokens: usize = token_usage
            .iter()
            .filter(|(t, _)| now.duration_since(*t) < self.window)
            .map(|(_, tokens)| *tokens)
            .sum();

        recent_tokens + estimated_tokens <= self.tpm_limit as usize
    }

    /// Try to acquire permission for a request
    /// Returns Ok(()) if allowed, Err(wait_time) if rate limited
    pub fn try_acquire(&self, estimated_tokens: usize) -> Result<(), Duration> {
        let now = Instant::now();

        // Clean old entries and check RPM
        let mut request_times = self.request_times.lock();
        while request_times
            .front()
            .map(|t| now.duration_since(*t) >= self.window)
            .unwrap_or(false)
        {
            request_times.pop_front();
        }

        if request_times.len() >= self.rpm_limit as usize {
            let oldest = request_times.front().unwrap();
            let wait = self.window - now.duration_since(*oldest);
            return Err(wait);
        }
        drop(request_times);

        // Clean old entries and check TPM
        let mut token_usage = self.token_usage.lock();
        while token_usage
            .front()
            .map(|(t, _)| now.duration_since(*t) >= self.window)
            .unwrap_or(false)
        {
            token_usage.pop_front();
        }

        let current_tokens: usize = token_usage.iter().map(|(_, t)| *t).sum();
        if current_tokens + estimated_tokens > self.tpm_limit as usize {
            if let Some((oldest, _)) = token_usage.front() {
                let wait = self.window - now.duration_since(*oldest);
                return Err(wait);
            }
        }

        Ok(())
    }

    /// Record a request (call after successful acquire)
    pub fn record_request(&self, tokens_used: usize) {
        let now = Instant::now();

        self.request_times.lock().push_back(now);
        self.token_usage.lock().push_back((now, tokens_used));
    }

    /// Get current usage statistics
    pub fn stats(&self) -> RateLimiterStats {
        let now = Instant::now();

        let request_times = self.request_times.lock();
        let requests_in_window = request_times
            .iter()
            .filter(|t| now.duration_since(**t) < self.window)
            .count();

        let token_usage = self.token_usage.lock();
        let tokens_in_window: usize = token_usage
            .iter()
            .filter(|(t, _)| now.duration_since(*t) < self.window)
            .map(|(_, tokens)| *tokens)
            .sum();

        RateLimiterStats {
            requests_in_window,
            tokens_in_window,
            rpm_limit: self.rpm_limit,
            tpm_limit: self.tpm_limit,
            rpm_remaining: self.rpm_limit.saturating_sub(requests_in_window as u32),
            tpm_remaining: self.tpm_limit.saturating_sub(tokens_in_window as u32),
        }
    }
}

/// Rate limiter statistics
#[derive(Debug, Clone)]
pub struct RateLimiterStats {
    /// Requests made in current window
    pub requests_in_window: usize,
    /// Tokens used in current window
    pub tokens_in_window: usize,
    /// RPM limit
    pub rpm_limit: u32,
    /// TPM limit
    pub tpm_limit: u32,
    /// Remaining requests allowed
    pub rpm_remaining: u32,
    /// Remaining tokens allowed
    pub tpm_remaining: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rate_limiter_allows_initial_requests() {
        let limiter = RateLimiter::new(10, 1000);
        assert!(limiter.can_request(100));
        assert!(limiter.try_acquire(100).is_ok());
    }

    #[test]
    fn test_rate_limiter_respects_rpm() {
        let limiter = RateLimiter::new(2, 10000);

        assert!(limiter.try_acquire(10).is_ok());
        limiter.record_request(10);

        assert!(limiter.try_acquire(10).is_ok());
        limiter.record_request(10);

        // Third request should be rate limited
        assert!(limiter.try_acquire(10).is_err());
    }

    #[test]
    fn test_rate_limiter_respects_tpm() {
        let limiter = RateLimiter::new(100, 500);

        assert!(limiter.try_acquire(400).is_ok());
        limiter.record_request(400);

        // Request that would exceed TPM
        assert!(limiter.try_acquire(200).is_err());

        // Smaller request should work
        assert!(limiter.try_acquire(50).is_ok());
    }

    #[test]
    fn test_stats() {
        let limiter = RateLimiter::new(10, 1000);

        limiter.try_acquire(100).unwrap();
        limiter.record_request(100);

        let stats = limiter.stats();
        assert_eq!(stats.requests_in_window, 1);
        assert_eq!(stats.tokens_in_window, 100);
        assert_eq!(stats.rpm_remaining, 9);
        assert_eq!(stats.tpm_remaining, 900);
    }
}
