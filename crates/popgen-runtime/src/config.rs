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

    /// Optional social-context signal injected into each LLM decision prompt:
    /// the count of nearby agents currently doing `signal_action` and the total
    /// count of agents within `radius`. The heuristic tier cannot see this; the
    /// LLM tier can. Used for the Schelling-style conformity experiment (row 4
    /// of the decision taxonomy).
    pub social_signal: Option<SocialSignalConfig>,

    /// Optional dyadic-pairing scheduler (row-3 / reciprocity study). When
    /// `Some`, each tick pairs agents up randomly and surfaces partner
    /// interaction history into paired agents' prompts. The heuristic tier
    /// is stateless and ignores this.
    pub dyadic_pairing: Option<DyadicPairingConfig>,
}

/// Configuration for the neighbor-action social signal (row 4 / Schelling
/// study). When set on a scenario, runtime Pass A computes, for each agent,
/// how many other agents within `radius` are currently doing `signal_action`
/// and surfaces the count into the agent's decision-request context.
#[derive(Clone, Debug)]
pub struct SocialSignalConfig {
    /// The action whose neighbor prevalence is reported (e.g. `"attend_event"`).
    pub signal_action: String,
    /// Euclidean radius for "nearby" in world units.
    pub radius: f32,
}

/// Configuration for the per-tick dyadic pairing scheduler (row-3 /
/// reciprocity / IPD study). When set, runtime Pass A pairs agents up
/// deterministically (seeded by `(seed, tick)`), surfaces each paired
/// agent's recent interaction history with its current partner into the
/// LLM's decision-request context, and Pass C logs the resulting (paired)
/// actions into both agents' dyadic histories.
#[derive(Clone, Debug)]
pub struct DyadicPairingConfig {
    /// How many recent interactions with the current partner to surface in
    /// the LLM's prompt (typically 3).
    pub history_depth: usize,
    /// Optional prompt-framing variant for the partner-history context line.
    /// One of `"neutral"` (default; equivalent to None), `"strategic"`
    /// (explicit game-theoretic framing), `"adversarial"` (warns the model
    /// about adversarial counterparties), `"maximise"` (maximise-own-reward),
    /// `"fair"` (be fair / cooperative). Used for prompt-framing ablations.
    pub prompt_framing: Option<String>,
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
            social_signal: None,
            dyadic_pairing: None,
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
    /// Set the target tick rate (ticks per second of simulation time).
    pub fn ticks_per_second(mut self, tps: u32) -> Self {
        self.config.ticks_per_second = tps;
        self
    }

    /// Set the real-time scale (1.0 = real time, 2.0 = twice as fast).
    pub fn time_scale(mut self, scale: f64) -> Self {
        self.config.time_scale = scale;
        self
    }

    /// Set the number of agent shards for parallel processing.
    pub fn shard_count(mut self, count: usize) -> Self {
        self.config.shard_count = count.max(1);
        self
    }

    /// Set the maximum number of agents processed per batch.
    pub fn batch_size(mut self, size: usize) -> Self {
        self.config.batch_size = size;
        self
    }

    /// Set the inbox capacity per agent.
    pub fn inbox_capacity(mut self, capacity: usize) -> Self {
        self.config.inbox_capacity = capacity;
        self
    }

    /// Enable or disable parallel agent updates.
    pub fn parallel_updates(mut self, enabled: bool) -> Self {
        self.config.parallel_updates = enabled;
        self
    }

    /// Set the per-tick need decay factors.
    pub fn need_decay(mut self, factors: NeedDecayFactors) -> Self {
        self.config.need_decay = factors;
        self
    }

    /// Set the per-tick emotion decay factor (toward neutral).
    pub fn emotion_decay_factor(mut self, factor: f32) -> Self {
        self.config.emotion_decay_factor = factor;
        self
    }

    /// Set the master seed from which per-agent, per-tick RNGs are derived.
    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Finish building the configuration.
    pub fn build(self) -> RuntimeConfig {
        self.config
    }
}
