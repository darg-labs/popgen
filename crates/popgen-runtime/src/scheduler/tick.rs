//! Tick loop implementation - main simulation loop

use crate::actor::{AgentMessage, AgentPool};
use crate::config::RuntimeConfig;
use crate::error::RuntimeError;
use crate::scheduler::phase::{TickContext, TickPhase};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use parking_lot::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tracing::{debug, info, trace, warn};

/// Tick loop state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickLoopState {
    /// Not started
    Stopped,
    /// Running simulation
    Running,
    /// Paused (can resume)
    Paused,
}

/// Tick statistics
#[derive(Debug, Clone, Default)]
pub struct TickStats {
    /// Total ticks executed
    pub total_ticks: u64,
    /// Average tick duration in microseconds
    pub avg_tick_us: u64,
    /// Max tick duration in microseconds
    pub max_tick_us: u64,
    /// Min tick duration in microseconds
    pub min_tick_us: u64,
    /// Ticks per second (actual)
    pub actual_tps: f64,
    /// Agents processed this tick
    pub agents_processed: usize,
}

/// Tick loop for running the simulation
pub struct TickLoop {
    /// Configuration
    config: Arc<RuntimeConfig>,

    /// Agent pool
    pool: Arc<AgentPool>,

    /// Current tick number
    tick: AtomicU64,

    /// Current simulation time
    sim_time: RwLock<DateTime<Utc>>,

    /// Loop state
    state: RwLock<TickLoopState>,

    /// Running flag (for async cancellation)
    running: AtomicBool,

    /// Pause flag
    paused: AtomicBool,

    /// Tick statistics
    stats: RwLock<TickStats>,

    /// Event broadcast channel for tick events
    tick_broadcast: broadcast::Sender<TickEvent>,
}

/// Events broadcast during tick execution
#[derive(Debug, Clone)]
pub enum TickEvent {
    /// Tick started
    TickStart {
        /// Tick number
        tick: u64,
        /// Simulation time at the start of the tick
        time: DateTime<Utc>,
    },
    /// Tick phase completed
    PhaseComplete {
        /// Tick number
        tick: u64,
        /// Phase that completed
        phase: TickPhase,
    },
    /// Tick completed
    TickComplete {
        /// Tick number
        tick: u64,
        /// Wall-clock duration of the tick, in microseconds
        duration_us: u64,
    },
    /// Loop paused
    Paused,
    /// Loop resumed
    Resumed,
    /// Loop stopped
    Stopped,
}

impl TickLoop {
    /// Create a new tick loop
    pub fn new(config: Arc<RuntimeConfig>, pool: Arc<AgentPool>) -> Self {
        let (tick_broadcast, _) = broadcast::channel(128);

        Self {
            config,
            pool,
            tick: AtomicU64::new(0),
            sim_time: RwLock::new(Utc::now()),
            state: RwLock::new(TickLoopState::Stopped),
            running: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            stats: RwLock::new(TickStats::default()),
            tick_broadcast,
        }
    }

    /// Subscribe to tick events
    pub fn subscribe(&self) -> broadcast::Receiver<TickEvent> {
        self.tick_broadcast.subscribe()
    }

    /// Get current tick number
    pub fn current_tick(&self) -> u64 {
        self.tick.load(Ordering::Relaxed)
    }

    /// Get current simulation time
    pub fn current_time(&self) -> DateTime<Utc> {
        *self.sim_time.read()
    }

    /// Get loop state
    pub fn state(&self) -> TickLoopState {
        *self.state.read()
    }

    /// Get tick statistics
    pub fn stats(&self) -> TickStats {
        self.stats.read().clone()
    }

    /// Start the tick loop (runs until stopped)
    pub async fn run(&self) -> Result<(), RuntimeError> {
        // Set running state
        {
            let mut state = self.state.write();
            if *state == TickLoopState::Running {
                return Err(RuntimeError::InvalidState(
                    "Tick loop already running".into(),
                ));
            }
            *state = TickLoopState::Running;
        }
        self.running.store(true, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);

        info!(
            tps = self.config.ticks_per_second,
            time_scale = self.config.time_scale,
            agents = self.pool.len(),
            "Starting tick loop"
        );

        let tick_duration = Duration::from_secs_f64(1.0 / self.config.ticks_per_second as f64);
        let sim_delta = ChronoDuration::milliseconds(
            (tick_duration.as_millis() as f64 * self.config.time_scale) as i64,
        );

        let mut last_tick_time = Instant::now();
        let mut tick_times: Vec<u64> = Vec::with_capacity(60);

        while self.running.load(Ordering::SeqCst) {
            // Check for pause
            if self.paused.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(100)).await;
                last_tick_time = Instant::now();
                continue;
            }

            let tick_start = Instant::now();
            let tick_num = self.tick.fetch_add(1, Ordering::SeqCst);

            // Update simulation time
            let sim_time = {
                let mut time = self.sim_time.write();
                *time += sim_delta;
                *time
            };

            // Create tick context
            let ctx = TickContext::new(
                tick_num,
                sim_time,
                Duration::from_millis(sim_delta.num_milliseconds() as u64),
            );

            // Broadcast tick start
            let _ = self.tick_broadcast.send(TickEvent::TickStart {
                tick: tick_num,
                time: sim_time,
            });

            // Execute tick phases
            self.execute_tick(&ctx).await?;

            // Calculate tick duration
            let tick_duration_us = tick_start.elapsed().as_micros() as u64;
            tick_times.push(tick_duration_us);
            if tick_times.len() > 60 {
                tick_times.remove(0);
            }

            // Update statistics
            {
                let mut stats = self.stats.write();
                stats.total_ticks = tick_num + 1;
                stats.agents_processed = self.pool.len();

                if !tick_times.is_empty() {
                    let sum: u64 = tick_times.iter().sum();
                    stats.avg_tick_us = sum / tick_times.len() as u64;
                    stats.max_tick_us = *tick_times.iter().max().unwrap_or(&0);
                    stats.min_tick_us = *tick_times.iter().min().unwrap_or(&0);

                    let elapsed = last_tick_time.elapsed().as_secs_f64();
                    if elapsed > 0.0 {
                        stats.actual_tps = tick_times.len() as f64 / elapsed;
                    }
                    if tick_times.len() >= 60 {
                        last_tick_time = Instant::now();
                        tick_times.clear();
                    }
                }
            }

            // Broadcast tick complete
            let _ = self.tick_broadcast.send(TickEvent::TickComplete {
                tick: tick_num,
                duration_us: tick_duration_us,
            });

            // Sleep to maintain target TPS
            let elapsed = tick_start.elapsed();
            if elapsed < tick_duration {
                tokio::time::sleep(tick_duration - elapsed).await;
            } else {
                trace!(
                    tick = tick_num,
                    elapsed_us = elapsed.as_micros(),
                    target_us = tick_duration.as_micros(),
                    "Tick took longer than target"
                );
            }
        }

        // Cleanup
        *self.state.write() = TickLoopState::Stopped;
        let _ = self.tick_broadcast.send(TickEvent::Stopped);
        info!("Tick loop stopped");

        Ok(())
    }

    /// Execute a single tick (all phases)
    async fn execute_tick(&self, ctx: &TickContext) -> Result<(), RuntimeError> {
        // Phase 1: Perception - agents process their inboxes
        self.execute_phase(ctx, TickPhase::Perception).await?;

        // Phase 2: State Update - needs decay, emotions decay
        self.execute_phase(ctx, TickPhase::StateUpdate).await?;

        // Phase 3: Decision - would involve LLM calls (batched)
        self.execute_phase(ctx, TickPhase::Decision).await?;

        // Phase 4: Action - execute current activities
        self.execute_phase(ctx, TickPhase::Action).await?;

        // Phase 5: Emit - sync state, broadcast events
        self.execute_phase(ctx, TickPhase::Emit).await?;

        Ok(())
    }

    /// Execute a single phase
    async fn execute_phase(&self, ctx: &TickContext, phase: TickPhase) -> Result<(), RuntimeError> {
        let phase_ctx = ctx.with_phase(phase);

        match phase {
            TickPhase::Perception => {
                // Send tick message to all agents
                self.broadcast_tick(&phase_ctx).await;
            }
            TickPhase::StateUpdate => {
                // State updates happen when agents process their ticks
                // This is a sync point
            }
            TickPhase::Decision => {
                // LLM decisions would be batched here
                // For now, no-op until LLM service is integrated
            }
            TickPhase::Action => {
                // Actions are executed as agents process their messages
            }
            TickPhase::Emit => {
                // State sync happens via StateSync (to be integrated)
            }
        }

        let _ = self.tick_broadcast.send(TickEvent::PhaseComplete {
            tick: ctx.tick,
            phase,
        });

        trace!(tick = ctx.tick, ?phase, "Phase complete");
        Ok(())
    }

    /// Broadcast tick message to all agents
    async fn broadcast_tick(&self, ctx: &TickContext) {
        let msg = AgentMessage::Tick(ctx.clone());

        // Process shards in parallel
        let shard_count = self.pool.shard_count();
        let mut handles = Vec::with_capacity(shard_count);

        for shard_idx in 0..shard_count {
            let pool = self.pool.clone();
            let msg = msg.clone();

            handles.push(tokio::spawn(async move {
                let mut sent = 0;
                let mut failed = 0;

                for handle in pool.shard_iter(shard_idx) {
                    if handle.try_send(msg.clone()).is_ok() {
                        sent += 1;
                    } else {
                        failed += 1;
                    }
                }

                (sent, failed)
            }));
        }

        let mut total_sent = 0;
        let mut total_failed = 0;

        for handle in handles {
            if let Ok((sent, failed)) = handle.await {
                total_sent += sent;
                total_failed += failed;
            }
        }

        if total_failed > 0 {
            warn!(
                tick = ctx.tick,
                sent = total_sent,
                failed = total_failed,
                "Some agents had full inboxes"
            );
        }
    }

    /// Pause the tick loop
    pub fn pause(&self) {
        if self.running.load(Ordering::SeqCst) {
            self.paused.store(true, Ordering::SeqCst);
            *self.state.write() = TickLoopState::Paused;
            let _ = self.tick_broadcast.send(TickEvent::Paused);
            info!("Tick loop paused");
        }
    }

    /// Resume the tick loop
    pub fn resume(&self) {
        if self.paused.load(Ordering::SeqCst) {
            self.paused.store(false, Ordering::SeqCst);
            *self.state.write() = TickLoopState::Running;
            let _ = self.tick_broadcast.send(TickEvent::Resumed);
            info!("Tick loop resumed");
        }
    }

    /// Stop the tick loop
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        debug!("Tick loop stop requested");
    }

    /// Check if running
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    /// Check if paused
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    /// Run a single tick (for testing/stepping)
    pub async fn step(&self) -> Result<u64, RuntimeError> {
        let tick_num = self.tick.fetch_add(1, Ordering::SeqCst);
        let sim_delta = ChronoDuration::milliseconds(
            (1000.0 / self.config.ticks_per_second as f64 * self.config.time_scale) as i64,
        );

        let sim_time = {
            let mut time = self.sim_time.write();
            *time += sim_delta;
            *time
        };

        let ctx = TickContext::new(
            tick_num,
            sim_time,
            Duration::from_millis(sim_delta.num_milliseconds() as u64),
        );

        self.execute_tick(&ctx).await?;

        Ok(tick_num)
    }

    /// Set simulation time (for loading saves)
    pub fn set_time(&self, time: DateTime<Utc>) {
        *self.sim_time.write() = time;
    }

    /// Set tick number (for loading saves)
    pub fn set_tick(&self, tick: u64) {
        self.tick.store(tick, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor::{create_inbox, AgentHandle};
    use popgen_core::AgentId;
    use uuid::Uuid;

    #[tokio::test]
    async fn test_tick_loop_step() {
        let config = Arc::new(RuntimeConfig::default());
        let pool = Arc::new(AgentPool::new(4));

        // Add a test agent
        let id = AgentId(Uuid::new_v4());
        let (sender, _receiver) = create_inbox(64);
        let handle = AgentHandle::new(id, sender);
        pool.insert(handle);

        let tick_loop = TickLoop::new(config, pool);

        // Run a single step
        let tick = tick_loop.step().await.unwrap();
        assert_eq!(tick, 0);

        // Run another step
        let tick = tick_loop.step().await.unwrap();
        assert_eq!(tick, 1);

        assert_eq!(tick_loop.current_tick(), 2);
    }

    #[tokio::test]
    async fn test_tick_loop_pause_resume() {
        let config = Arc::new(RuntimeConfig::default());
        let pool = Arc::new(AgentPool::new(4));

        let tick_loop = Arc::new(TickLoop::new(config, pool));

        // Start loop in background
        let loop_clone = tick_loop.clone();
        let handle = tokio::spawn(async move { loop_clone.run().await });

        // Wait for at least one tick to occur (with timeout)
        let start = std::time::Instant::now();
        while tick_loop.current_tick() == 0 && start.elapsed() < Duration::from_millis(500) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            tick_loop.current_tick() > 0,
            "Tick loop should have advanced"
        );

        // Pause
        tick_loop.pause();
        assert!(tick_loop.is_paused());
        assert_eq!(tick_loop.state(), TickLoopState::Paused);

        let tick_at_pause = tick_loop.current_tick();
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Should not have advanced while paused
        assert_eq!(tick_loop.current_tick(), tick_at_pause);

        // Resume
        tick_loop.resume();
        assert!(!tick_loop.is_paused());

        // Wait for tick to advance after resume (with timeout)
        let start = std::time::Instant::now();
        while tick_loop.current_tick() <= tick_at_pause
            && start.elapsed() < Duration::from_millis(500)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Should have advanced after resume
        assert!(
            tick_loop.current_tick() > tick_at_pause,
            "Tick loop should have advanced after resume"
        );

        // Stop
        tick_loop.stop();
        handle.await.unwrap().unwrap();

        assert_eq!(tick_loop.state(), TickLoopState::Stopped);
    }
}
