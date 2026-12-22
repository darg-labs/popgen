//! PopGen RL environment core: a synchronous `reset` / `step` facade over the
//! PopGen runtime.
//!
//! The runtime normally *calls* its decision-makers (heuristic or LLM tiers).
//! This crate inverts that for a few **focal** agents: before every tick the
//! driver writes each focal agent's chosen action into the actor's
//! `scripted_action` slot (the runtime's own override mechanism), advances the
//! world by exactly one tick with [`Runtime::step_tick`], and reads the outcome
//! back from simulator state. Every other agent is a seeded **background**
//! agent run by the simulator itself: the need-driven heuristic, or one of the
//! runtime's scripted social policies (`grim_trigger`, `wsls`, fixed
//! `cooperate` / `defect`).
//!
//! Two task families are defined:
//!
//! - [`Task::Wellbeing`]: each focal agent picks an activity
//!   (`eat`/`sleep`/`talk`/`work`/`walk`). Reward per tick is the mean of the
//!   agent's five need levels after the tick, as updated by the simulator's
//!   own need-decay and activity-effect code.
//! - [`Task::Reciprocity`]: the runtime's dyadic-pairing scheduler pairs every
//!   agent with a partner each tick; each focal agent picks `cooperate` or
//!   `defect`. Reward is the prisoner's-dilemma payoff of the interaction as
//!   recorded in the focal agent's dyadic history by the runtime.
//!
//! Determinism: given the same [`EnvConfig`], seed and action sequence, the
//! observations, rewards and info are identical. No wall-clock time, thread
//! scheduling or hash-map iteration order enters the dynamics: simulation time
//! is a fixed epoch plus one second per tick, all randomness comes from
//! `StdRng`s derived from the seed and (where the runtime needs per-agent
//! randomness) from the agent id, and agent iteration order does not affect
//! any agent's update.

#![warn(missing_docs)]

pub mod city;
pub mod commute;
pub mod spatial;

use jiff::Timestamp;
use popgen_core::agent::CoreState;
use popgen_core::cognitive::NeedState;
use popgen_core::traits::Traits;
use popgen_core::AgentId;
use popgen_runtime::config::DyadicPairingConfig;
use popgen_runtime::{dyadic_pairing_for_tick, Runtime, RuntimeBuilder, RuntimeConfig};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

/// Wellbeing action vocabulary, in action-index order. These are the
/// simulator's canonical activity keywords (`AgentActor::ACTIONS`).
pub const ACTIVITIES: [&str; 5] = ["eat", "sleep", "talk", "work", "walk"];

/// Reciprocity action vocabulary, in action-index order.
pub const IPD_ACTIONS: [&str; 2] = ["cooperate", "defect"];

/// Observation length for [`Task::Wellbeing`].
pub const WELLBEING_OBS_DIM: usize = 13;

/// Observation length for [`Task::Reciprocity`] with history depth `k`.
pub const fn reciprocity_obs_dim(k: usize) -> usize {
    3 * k + 5
}

/// Mixed into the reset seed before deriving the world-construction RNG, so
/// that the construction stream differs from the runtime's per-tick streams.
const BUILD_SALT: u64 = 0x504F_5047_454E_0001;

/// The task family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Keep the focal agent's needs satisfied.
    Wellbeing,
    /// Iterated prisoner's dilemma against a background population.
    Reciprocity,
}

impl Task {
    /// Parse `"wellbeing"` or `"reciprocity"`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wellbeing" => Some(Self::Wellbeing),
            "reciprocity" => Some(Self::Reciprocity),
            _ => None,
        }
    }
}

/// A background agent's behaviour. All are implemented by the runtime itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Background {
    /// The runtime's need-driven heuristic tier (`NeedState::heuristic_action`).
    Heuristic,
    /// Runtime scripted policy `grim_trigger`: cooperate with a partner until
    /// that partner's defection appears in this agent's dyadic history, then
    /// defect against it. The history is a 64-entry ring buffer across all
    /// partners, so a defection is forgotten once it falls out of the window.
    GrimTrigger,
    /// Runtime scripted policy `wsls` (win-stay, lose-shift), per partner;
    /// cooperates on first contact.
    Wsls,
    /// Fixed scripted action `defect`.
    AlwaysDefect,
    /// Fixed scripted action `cooperate`.
    AlwaysCooperate,
}

impl Background {
    /// Stable name used in configs and info.
    pub fn name(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::GrimTrigger => "grim_trigger",
            Self::Wsls => "wsls",
            Self::AlwaysDefect => "always_defect",
            Self::AlwaysCooperate => "always_cooperate",
        }
    }

    /// Parse a name produced by [`Self::name`].
    pub fn parse(s: &str) -> Option<Self> {
        [
            Self::Heuristic,
            Self::GrimTrigger,
            Self::Wsls,
            Self::AlwaysDefect,
            Self::AlwaysCooperate,
        ]
        .into_iter()
        .find(|b| b.name() == s)
    }

    /// `(scripted_action, scripted_policy)` passed to the runtime at spawn.
    fn script(self) -> (Option<String>, Option<String>) {
        match self {
            Self::Heuristic => (None, None),
            Self::GrimTrigger => (None, Some("grim_trigger".into())),
            Self::Wsls => (None, Some("wsls".into())),
            Self::AlwaysDefect => (Some("defect".into()), None),
            Self::AlwaysCooperate => (Some("cooperate".into()), None),
        }
    }
}

/// How the background population is composed for each episode.
#[derive(Clone, Debug)]
pub enum Composition {
    /// Exactly these types (length must equal `n_background`), assigned to the
    /// background agents in a seed-shuffled order.
    Fixed(Vec<Background>),
    /// Each background agent's type is drawn independently and uniformly from
    /// this list, per episode, from the seed.
    Iid(Vec<Background>),
}

/// Prisoner's-dilemma payoffs to the focal agent.
#[derive(Clone, Copy, Debug)]
pub struct Payoff {
    /// I defect, partner cooperates.
    pub temptation: f32,
    /// Both cooperate.
    pub reward: f32,
    /// Both defect.
    pub punishment: f32,
    /// I cooperate, partner defects.
    pub sucker: f32,
}

impl Default for Payoff {
    /// Axelrod's T = 5, R = 3, P = 1, S = 0.
    fn default() -> Self {
        Self {
            temptation: 5.0,
            reward: 3.0,
            punishment: 1.0,
            sucker: 0.0,
        }
    }
}

impl Payoff {
    /// Payoff to an agent that played `me_coop` against `them_coop`.
    pub fn of(&self, me_coop: bool, them_coop: bool) -> f32 {
        match (me_coop, them_coop) {
            (true, true) => self.reward,
            (true, false) => self.sucker,
            (false, true) => self.temptation,
            (false, false) => self.punishment,
        }
    }
}

/// Full environment configuration.
#[derive(Clone, Debug)]
pub struct EnvConfig {
    /// Task family.
    pub task: Task,
    /// Number of externally controlled (focal) agents.
    pub n_focal: usize,
    /// Number of simulator-controlled background agents.
    pub n_background: usize,
    /// Episode length in ticks (one action per focal agent per tick).
    pub horizon: u64,
    /// Background composition.
    pub composition: Composition,
    /// Prisoner's-dilemma payoffs ([`Task::Reciprocity`] only).
    pub payoff: Payoff,
    /// Number of past interactions with the current partner in the
    /// observation ([`Task::Reciprocity`] only).
    pub history_depth: usize,
}

impl EnvConfig {
    /// Check the configuration is usable.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_focal == 0 {
            return Err("n_focal must be at least 1".into());
        }
        if self.horizon == 0 {
            return Err("horizon must be at least 1".into());
        }
        let pool = match &self.composition {
            Composition::Fixed(v) => {
                if v.len() != self.n_background {
                    return Err(format!(
                        "fixed composition lists {} types but n_background is {}",
                        v.len(),
                        self.n_background
                    ));
                }
                v
            }
            Composition::Iid(v) => {
                if v.is_empty() && self.n_background > 0 {
                    return Err("iid composition needs at least one type".into());
                }
                v
            }
        };
        if self.task == Task::Reciprocity {
            if (self.n_focal + self.n_background) & 1 == 1 {
                return Err("reciprocity needs an even population so every agent is paired".into());
            }
            if pool.contains(&Background::Heuristic) {
                return Err(
                    "reciprocity backgrounds must play cooperate/defect; 'heuristic' does not"
                        .into(),
                );
            }
        }
        Ok(())
    }

    /// Observation length per focal agent.
    pub fn obs_dim(&self) -> usize {
        match self.task {
            Task::Wellbeing => WELLBEING_OBS_DIM,
            Task::Reciprocity => reciprocity_obs_dim(self.history_depth),
        }
    }

    /// Number of discrete actions per focal agent.
    pub fn n_actions(&self) -> usize {
        match self.task {
            Task::Wellbeing => ACTIVITIES.len(),
            Task::Reciprocity => IPD_ACTIONS.len(),
        }
    }
}

/// Per-step diagnostics. Vectors are indexed by focal agent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepInfo {
    /// Ticks completed so far in this episode.
    pub tick: u64,
    /// The activity each focal agent ended the last tick with (`None` at reset).
    pub applied_action: Vec<Option<String>>,
    /// Slot of the partner the runtime recorded for each focal agent on the
    /// last tick (Reciprocity; `None` at reset or if unpaired).
    pub recorded_partner: Vec<Option<usize>>,
    /// The partner's recorded action on the last tick (Reciprocity).
    pub partner_action: Vec<Option<String>>,
    /// Slot of the partner each focal agent faces on the *next* tick
    /// (Reciprocity). Slots `0..n_focal` are focal agents, the rest background.
    pub next_partner: Vec<Option<usize>>,
    /// Mean of each focal agent's five needs after the last tick.
    pub focal_mean_need: Vec<f32>,
    /// Mean need level over background agents after the last tick.
    pub background_mean_need: f32,
    /// Fraction of all agents whose last-tick action was `cooperate`
    /// (Reciprocity; 0 for Wellbeing).
    pub population_coop_rate: f32,
}

/// The result of one [`PopEnv::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    /// Next observation per focal agent.
    pub obs: Vec<Vec<f32>>,
    /// Reward per focal agent for the tick just simulated.
    pub rewards: Vec<f32>,
    /// True once `horizon` ticks have been simulated.
    pub done: bool,
    /// Diagnostics.
    pub info: StepInfo,
}

struct World {
    runtime: Runtime,
    seed: u64,
    tick: u64,
    /// Agent id by slot: focal agents first, then background.
    ids: Vec<AgentId>,
    slot_of: HashMap<AgentId, usize>,
    /// Background type by slot (`None` for focal slots).
    types: Vec<Option<Background>>,
    /// Interaction history (I cooperated, partner cooperated), chronological,
    /// keyed by (focal slot, partner slot). Built from the runtime's dyadic
    /// records, one entry per tick.
    history: HashMap<(usize, usize), Vec<(bool, bool)>>,
    next_partner: Vec<Option<usize>>,
    last_action: Vec<Option<usize>>,
    done: bool,
}

/// The environment. Create with [`PopEnv::new`], then [`PopEnv::reset`].
pub struct PopEnv {
    cfg: EnvConfig,
    world: Option<World>,
}

fn epoch() -> Timestamp {
    // 2026-01-01T00:00:00Z
    Timestamp::constant(1_767_225_600, 0)
}

fn mean_need(n: &NeedState) -> f32 {
    (n.physiological + n.safety + n.social + n.esteem + n.financial) / 5.0
}

fn is_coop(action: &str) -> bool {
    action.contains("cooperate")
}

impl PopEnv {
    /// Validate `cfg` and create an environment (call [`Self::reset`] next).
    pub fn new(cfg: EnvConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, world: None })
    }

    /// The configuration.
    pub fn config(&self) -> &EnvConfig {
        &self.cfg
    }

    /// Build a fresh world from `seed` and return the initial observations.
    pub fn reset(&mut self, seed: u64) -> Result<(Vec<Vec<f32>>, StepInfo), String> {
        let cfg = &self.cfg;
        let recip = cfg.task == Task::Reciprocity;
        let config = RuntimeConfig {
            seed,
            ticks_per_second: 1,
            shard_count: 1,
            dyadic_pairing: recip.then_some(DyadicPairingConfig {
                history_depth: cfg.history_depth,
                prompt_framing: None,
            }),
            ..RuntimeConfig::default()
        };
        let runtime = RuntimeBuilder::new()
            .config(config)
            .build()
            .map_err(|e| e.to_string())?;

        let mut rng = StdRng::seed_from_u64(seed ^ BUILD_SALT);
        let bg_types: Vec<Background> = match &cfg.composition {
            Composition::Fixed(v) => {
                let mut v = v.clone();
                v.shuffle(&mut rng);
                v
            }
            Composition::Iid(v) => (0..cfg.n_background)
                .map(|_| *v.choose(&mut rng).expect("validated non-empty"))
                .collect(),
        };
        let n_total = cfg.n_focal + cfg.n_background;
        let mut ids = Vec::with_capacity(n_total);
        let mut types = Vec::with_capacity(n_total);
        for slot in 0..n_total {
            let id = AgentId::from_rng(&mut rng);
            let traits = Traits::random(&mut rng);
            let needs = if recip {
                NeedState::default()
            } else {
                NeedState {
                    physiological: rng.gen_range(0.2..0.8),
                    safety: rng.gen_range(0.2..0.8),
                    social: rng.gen_range(0.2..0.8),
                    esteem: rng.gen_range(0.2..0.8),
                    financial: rng.gen_range(0.2..0.8),
                }
            };
            let (x, y) = (rng.gen_range(0.0..100.0), rng.gen_range(0.0..100.0));
            let bg = slot.checked_sub(cfg.n_focal).map(|i| bg_types[i]);
            let name = match bg {
                None => format!("focal_{slot}"),
                Some(_) => format!("background_{}", slot - cfg.n_focal),
            };
            let core = CoreState {
                id,
                name,
                traits,
                ..CoreState::default()
            };
            let (forced_action, forced_policy) = bg.map(Background::script).unwrap_or((None, None));
            runtime.spawn_agent_full_scripted(
                core,
                x,
                y,
                Some(needs),
                None,
                forced_action,
                forced_policy,
            );
            ids.push(id);
            types.push(bg);
        }
        let slot_of = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let mut world = World {
            runtime,
            seed,
            tick: 0,
            ids,
            slot_of,
            types,
            history: HashMap::new(),
            next_partner: vec![None; cfg.n_focal],
            last_action: vec![None; cfg.n_focal],
            done: false,
        };
        Self::plan_next_tick(cfg, &mut world);
        let mut info = StepInfo {
            tick: 0,
            applied_action: vec![None; cfg.n_focal],
            recorded_partner: vec![None; cfg.n_focal],
            partner_action: vec![None; cfg.n_focal],
            ..StepInfo::default()
        };
        Self::fill_population_info(cfg, &world, &mut info);
        info.next_partner = world.next_partner.clone();
        let obs = (0..cfg.n_focal)
            .map(|i| Self::observe(cfg, &world, i))
            .collect();
        self.world = Some(world);
        Ok((obs, info))
    }

    /// Apply one action per focal agent, simulate one tick, and return the
    /// next observations, rewards and diagnostics.
    pub fn step(&mut self, actions: &[usize]) -> Result<StepResult, String> {
        let cfg = &self.cfg;
        let world = self.world.as_mut().ok_or("call reset() before step()")?;
        if world.done {
            return Err("episode is over; call reset()".into());
        }
        if actions.len() != cfg.n_focal {
            return Err(format!(
                "expected {} actions, got {}",
                cfg.n_focal,
                actions.len()
            ));
        }
        let vocab: &[&str] = match cfg.task {
            Task::Wellbeing => &ACTIVITIES,
            Task::Reciprocity => &IPD_ACTIONS,
        };
        for &a in actions {
            if a >= vocab.len() {
                return Err(format!("action {a} out of range 0..{}", vocab.len()));
            }
        }

        // 1. Write each focal agent's action into the runtime's override slot.
        for (i, &a) in actions.iter().enumerate() {
            world.runtime.with_agent_mut(&world.ids[i], |actor| {
                actor.scripted_action = Some(vocab[a].to_string());
            });
            world.last_action[i] = Some(a);
        }

        // 2. Simulate exactly one tick at a fixed, clock-free timestamp.
        let tick = world.tick;
        let time = epoch() + jiff::SignedDuration::from_secs(tick as i64);
        let outcome = futures::executor::block_on(world.runtime.step_tick(tick, time));

        // 3. Rewards, read back from simulator state.
        let mut info = StepInfo {
            applied_action: vec![None; cfg.n_focal],
            recorded_partner: vec![None; cfg.n_focal],
            partner_action: vec![None; cfg.n_focal],
            ..StepInfo::default()
        };
        let mut rewards = vec![0.0f32; cfg.n_focal];
        for (i, reward) in rewards.iter_mut().enumerate() {
            let id = world.ids[i];
            let (activity, needs, entry) = world
                .runtime
                .with_agent(&id, |a| {
                    let entry = a
                        .dyadic
                        .entries()
                        .last()
                        .filter(|e| e.tick == tick)
                        .map(|e| (e.partner, e.my_action.clone(), e.partner_action.clone()));
                    (a.current_activity.clone(), a.needs, entry)
                })
                .ok_or("focal agent missing from the runtime")?;
            info.applied_action[i] = activity;
            match cfg.task {
                Task::Wellbeing => *reward = mean_need(&needs),
                Task::Reciprocity => {
                    if let Some((partner, mine, theirs)) = entry {
                        let pslot = world.slot_of[&partner];
                        let (me_c, them_c) = (is_coop(&mine), is_coop(&theirs));
                        *reward = cfg.payoff.of(me_c, them_c);
                        world
                            .history
                            .entry((i, pslot))
                            .or_default()
                            .push((me_c, them_c));
                        info.recorded_partner[i] = Some(pslot);
                        info.partner_action[i] = Some(theirs);
                    }
                }
            }
        }
        let n = outcome.decisions.len().max(1) as f32;
        info.population_coop_rate = match cfg.task {
            Task::Reciprocity => {
                outcome
                    .decisions
                    .iter()
                    .filter(|d| is_coop(&d.action))
                    .count() as f32
                    / n
            }
            Task::Wellbeing => 0.0,
        };

        world.tick += 1;
        world.done = world.tick >= cfg.horizon;
        Self::plan_next_tick(cfg, world);
        Self::fill_population_info(cfg, world, &mut info);
        info.tick = world.tick;
        info.next_partner = world.next_partner.clone();
        let obs = (0..cfg.n_focal)
            .map(|i| Self::observe(cfg, world, i))
            .collect();
        Ok(StepResult {
            obs,
            rewards,
            done: world.done,
            info,
        })
    }

    /// The action index the simulator's own need-driven heuristic
    /// (`NeedState::heuristic_action`) would choose for each focal agent now
    /// (Wellbeing only; `None` for Reciprocity).
    pub fn sim_heuristic_actions(&self) -> Option<Vec<usize>> {
        let world = self.world.as_ref()?;
        if self.cfg.task != Task::Wellbeing {
            return None;
        }
        Some(
            (0..self.cfg.n_focal)
                .map(|i| {
                    let act = world
                        .runtime
                        .with_agent(&world.ids[i], |a| a.needs.heuristic_action())
                        .unwrap_or("walk");
                    ACTIVITIES.iter().position(|x| *x == act).unwrap_or(4)
                })
                .collect(),
        )
    }

    /// **Privileged** (for reference policies and analysis only; not part of
    /// the observation): the type of the partner each focal agent faces next
    /// (`"learner"` for another focal agent; `None` if unpaired or Wellbeing).
    pub fn partner_types(&self) -> Vec<Option<&'static str>> {
        let Some(world) = self.world.as_ref() else {
            return vec![None; self.cfg.n_focal];
        };
        world
            .next_partner
            .iter()
            .map(|p| p.map(|s| world.types[s].map(Background::name).unwrap_or("learner")))
            .collect()
    }

    /// Background type by background index (privileged; for analysis).
    pub fn background_types(&self) -> Vec<&'static str> {
        self.world
            .as_ref()
            .map(|w| w.types.iter().flatten().map(|b| b.name()).collect())
            .unwrap_or_default()
    }

    /// Ticks completed in the current episode.
    pub fn tick(&self) -> u64 {
        self.world.as_ref().map(|w| w.tick).unwrap_or(0)
    }

    fn plan_next_tick(cfg: &EnvConfig, world: &mut World) {
        if cfg.task != Task::Reciprocity {
            return;
        }
        let pairs = dyadic_pairing_for_tick(world.seed, world.tick, world.runtime.agent_ids());
        for i in 0..cfg.n_focal {
            world.next_partner[i] = pairs.get(&world.ids[i]).map(|p| world.slot_of[p]);
        }
    }

    fn fill_population_info(cfg: &EnvConfig, world: &World, info: &mut StepInfo) {
        info.focal_mean_need = (0..cfg.n_focal)
            .map(|i| {
                world
                    .runtime
                    .with_agent(&world.ids[i], |a| mean_need(&a.needs))
                    .unwrap_or(0.0)
            })
            .collect();
        let bg: Vec<f32> = world.ids[cfg.n_focal..]
            .iter()
            .filter_map(|id| world.runtime.with_agent(id, |a| mean_need(&a.needs)))
            .collect();
        info.background_mean_need = if bg.is_empty() {
            0.0
        } else {
            bg.iter().sum::<f32>() / bg.len() as f32
        };
    }

    fn observe(cfg: &EnvConfig, world: &World, i: usize) -> Vec<f32> {
        let t_frac = (world.tick as f32 / cfg.horizon as f32).min(1.0);
        let mut obs = Vec::with_capacity(cfg.obs_dim());
        match cfg.task {
            Task::Wellbeing => {
                let (needs, emo) = world
                    .runtime
                    .with_agent(&world.ids[i], |a| (a.needs, a.emotions))
                    .expect("focal agent exists");
                obs.extend([
                    needs.physiological,
                    needs.safety,
                    needs.social,
                    needs.esteem,
                    needs.financial,
                    ((emo.pleasure + 1.0) / 2.0).clamp(0.0, 1.0),
                    ((emo.arousal + 1.0) / 2.0).clamp(0.0, 1.0),
                ]);
                for a in 0..ACTIVITIES.len() {
                    obs.push(if world.last_action[i] == Some(a) {
                        1.0
                    } else {
                        0.0
                    });
                }
                obs.push(t_frac);
            }
            Task::Reciprocity => {
                let empty = Vec::new();
                let hist = world.next_partner[i]
                    .and_then(|p| world.history.get(&(i, p)))
                    .unwrap_or(&empty);
                for k in 0..cfg.history_depth {
                    match hist.len().checked_sub(k + 1).map(|j| hist[j]) {
                        Some((me, them)) => obs.extend([1.0, me as u8 as f32, them as u8 as f32]),
                        None => obs.extend([0.0, 0.0, 0.0]),
                    }
                }
                let m = hist.len();
                let rate = |f: fn(&(bool, bool)) -> bool| {
                    if m == 0 {
                        0.5
                    } else {
                        hist.iter().filter(|e| f(e)).count() as f32 / m as f32
                    }
                };
                obs.extend([
                    if m == 0 { 1.0 } else { 0.0 },
                    (m.min(10) as f32) / 10.0,
                    rate(|e| e.1),
                    rate(|e| e.0),
                    t_frac,
                ]);
            }
        }
        obs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_is_2026_01_01_utc() {
        let expected: Timestamp = "2026-01-01T00:00:00Z".parse().unwrap();
        assert_eq!(epoch(), expected);
        assert_eq!(
            popgen_core::time::to_rfc3339_z(&(epoch() + jiff::SignedDuration::from_secs(299))),
            "2026-01-01T00:04:59Z"
        );
    }

    fn wellbeing() -> EnvConfig {
        EnvConfig {
            task: Task::Wellbeing,
            n_focal: 1,
            n_background: 15,
            horizon: 50,
            composition: Composition::Iid(vec![Background::Heuristic]),
            payoff: Payoff::default(),
            history_depth: 4,
        }
    }

    fn reciprocity(n_focal: usize, mix: Vec<Background>) -> EnvConfig {
        EnvConfig {
            task: Task::Reciprocity,
            n_focal,
            n_background: mix.len(),
            horizon: 120,
            composition: Composition::Fixed(mix),
            payoff: Payoff::default(),
            history_depth: 4,
        }
    }

    fn mix() -> Vec<Background> {
        use Background::*;
        vec![
            GrimTrigger,
            GrimTrigger,
            Wsls,
            Wsls,
            AlwaysDefect,
            AlwaysDefect,
            AlwaysCooperate,
        ]
    }

    fn rollout(cfg: EnvConfig, seed: u64) -> Vec<StepResult> {
        let mut env = PopEnv::new(cfg).unwrap();
        env.reset(seed).unwrap();
        let mut rng = StdRng::seed_from_u64(99);
        let n_actions = env.config().n_actions();
        let n_focal = env.config().n_focal;
        let mut out = Vec::new();
        loop {
            let a: Vec<usize> = (0..n_focal).map(|_| rng.gen_range(0..n_actions)).collect();
            let r = env.step(&a).unwrap();
            let done = r.done;
            out.push(r);
            if done {
                return out;
            }
        }
    }

    #[test]
    fn same_seed_and_actions_replay_exactly() {
        for cfg in [
            wellbeing(),
            reciprocity(1, mix()),
            reciprocity(3, {
                let mut m = mix();
                m.truncate(5);
                m
            }),
        ] {
            let a = rollout(cfg.clone(), 7);
            let b = rollout(cfg.clone(), 7);
            assert_eq!(a, b, "{:?}", cfg.task);
            let c = rollout(cfg, 8);
            assert_ne!(a, c, "different seeds should differ");
        }
    }

    #[test]
    fn predicted_partner_is_the_partner_the_runtime_records() {
        let mut env = PopEnv::new(reciprocity(2, mix()[..6].to_vec())).unwrap();
        let (_, mut info) = env.reset(3).unwrap();
        for _ in 0..60 {
            let predicted = info.next_partner.clone();
            let r = env.step(&[0, 1]).unwrap();
            assert_eq!(r.info.recorded_partner, predicted);
            assert!(predicted.iter().all(Option::is_some));
            info = r.info;
        }
    }

    #[test]
    fn scripted_backgrounds_behave_as_named() {
        let mut env = PopEnv::new(reciprocity(1, mix())).unwrap();
        let (_, mut info) = env.reset(11).unwrap();
        let mut defected_on_grim: std::collections::HashSet<usize> = Default::default();
        for t in 0..120 {
            let ptype = env.partner_types()[0].unwrap();
            let partner = info.next_partner[0].unwrap();
            // Defect against everyone on odd ticks.
            let action = if t % 2 == 1 { 1 } else { 0 };
            let r = env.step(&[action]).unwrap();
            let theirs = r.info.partner_action[0].clone().unwrap();
            match ptype {
                "always_cooperate" => assert_eq!(theirs, "cooperate"),
                "always_defect" => assert_eq!(theirs, "defect"),
                "grim_trigger" => {
                    if defected_on_grim.contains(&partner) {
                        // Within grim's 64-interaction window it never forgives.
                        if t < 64 {
                            assert_eq!(theirs, "defect");
                        }
                    } else {
                        assert_eq!(theirs, "cooperate");
                    }
                    if action == 1 {
                        defected_on_grim.insert(partner);
                    }
                }
                _ => {}
            }
            let expected = Payoff::default().of(action == 0, theirs == "cooperate");
            assert_eq!(r.rewards[0], expected);
            info = r.info;
        }
    }

    #[test]
    fn wellbeing_reward_is_the_focal_mean_need() {
        let mut env = PopEnv::new(wellbeing()).unwrap();
        let (obs, _) = env.reset(5).unwrap();
        assert_eq!(obs[0].len(), WELLBEING_OBS_DIM);
        for a in [0, 1, 2, 3, 4, 0, 0] {
            let r = env.step(&[a]).unwrap();
            assert_eq!(r.info.applied_action[0].as_deref(), Some(ACTIVITIES[a]));
            assert!((r.rewards[0] - r.info.focal_mean_need[0]).abs() < 1e-6);
            let needs_mean: f32 = r.obs[0][..5].iter().sum::<f32>() / 5.0;
            assert!((r.rewards[0] - needs_mean).abs() < 1e-6);
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        assert!(
            PopEnv::new(reciprocity(2, mix())).is_err(),
            "odd population"
        );
        let mut env = PopEnv::new(wellbeing()).unwrap();
        assert!(env.step(&[0]).is_err(), "step before reset");
        env.reset(0).unwrap();
        assert!(env.step(&[5]).is_err());
        assert!(env.step(&[0, 0]).is_err());
    }

    #[test]
    fn episode_ends_at_the_horizon() {
        let steps = rollout(wellbeing(), 1);
        assert_eq!(steps.len(), 50);
        assert!(steps.last().unwrap().done);
        assert!(steps[..49].iter().all(|s| !s.done));
    }
}
