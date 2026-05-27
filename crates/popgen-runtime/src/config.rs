//! Runtime configuration

use popgen_core::cognitive::NeedDecayFactors;
use std::time::Duration;

/// Runtime configuration
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    /// Target tick rate (ticks per second of simulation time)
    pub ticks_per_second: u32,

    /// Real-time scale (1.0 = real-time, 2.0 = 2x speed)
    pub time_scale: f64,

    /// Number of agent shards for parallel processing
    pub shard_count: usize,

    /// Maximum agents to process per batch
    pub batch_size: usize,

    /// Inbox capacity per agent
    pub inbox_capacity: usize,

    /// LLM call timeout
    pub llm_timeout: Duration,

    /// Whether to enable parallel agent updates
    pub parallel_updates: bool,

    /// Need decay factors per tick
    pub need_decay: NeedDecayFactors,

    /// Emotion decay factor per tick (toward neutral)
    pub emotion_decay_factor: f32,

    /// Memory importance threshold for triggering reflection
    pub reflection_threshold: f32,

    /// Maximum memories to keep per agent
    pub max_memories: usize,

    /// Master RNG seed for reproducible runs.
    ///
    /// Per-agent, per-tick RNGs are derived deterministically from this seed so
    /// that runs are reproducible regardless of agent iteration order.
    pub seed: u64,

    /// Action vocabulary offered to the LLM in decision prompts. The heuristic
    /// tier always uses only the need-driven actions; giving the LLM a richer
    /// menu (e.g. a prosocial "help") lets it represent decisions the heuristic
    /// structurally cannot, which is the positive ("consequential") case.
    pub decision_actions: Vec<String>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            ticks_per_second: 60,
            time_scale: 1.0,
            shard_count: num_cpus::get().max(1),
            batch_size: 1000,
            inbox_capacity: 64,
            llm_timeout: Duration::from_secs(30),
            parallel_updates: true,
            need_decay: NeedDecayFactors::default(),
            emotion_decay_factor: 0.99,
            reflection_threshold: 150.0,
            max_memories: 1000,
            seed: 0,
            decision_actions: ["eat", "sleep", "talk", "work", "walk"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        }
    }
}

impl RuntimeConfig {
    /// Create a new config builder
    pub fn builder() -> RuntimeConfigBuilder {
        RuntimeConfigBuilder::default()
    }

    /// Get tick duration based on ticks per second and time scale
    pub fn tick_duration(&self) -> Duration {
        Duration::from_secs_f64(1.0 / (self.ticks_per_second as f64 * self.time_scale))
    }

    /// Get simulation time delta per tick
    pub fn sim_delta(&self) -> Duration {
        Duration::from_secs_f64(1.0 / self.ticks_per_second as f64)
    }
}

/// Builder for RuntimeConfig
#[derive(Default)]
pub struct RuntimeConfigBuilder {
    config: RuntimeConfig,
}

impl RuntimeConfigBuilder {
    pub fn ticks_per_second(mut self, tps: u32) -> Self {
        self.config.ticks_per_second = tps;
        self
    }

    pub fn time_scale(mut self, scale: f64) -> Self {
        self.config.time_scale = scale;
        self
    }

    pub fn shard_count(mut self, count: usize) -> Self {
        self.config.shard_count = count.max(1);
        self
    }

    pub fn batch_size(mut self, size: usize) -> Self {
        self.config.batch_size = size;
        self
    }

    pub fn inbox_capacity(mut self, capacity: usize) -> Self {
        self.config.inbox_capacity = capacity;
        self
    }

    pub fn parallel_updates(mut self, enabled: bool) -> Self {
        self.config.parallel_updates = enabled;
        self
    }

    pub fn need_decay(mut self, factors: NeedDecayFactors) -> Self {
        self.config.need_decay = factors;
        self
    }

    pub fn emotion_decay_factor(mut self, factor: f32) -> Self {
        self.config.emotion_decay_factor = factor;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    pub fn build(self) -> RuntimeConfig {
        self.config
    }
}
