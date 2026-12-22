//! Spatial reciprocity: the iterated prisoner's dilemma on a road graph,
//! where partners are met by proximity and partner types cluster by district.
//!
//! Every agent stands on an intersection of a seeded [`City`]. Each tick the
//! environment pairs agents by proximity (greedy nearest-neighbour matching
//! within `radius_blocks`, in a seeded order) and hands that pairing to the
//! runtime ([`popgen_runtime::Runtime::step_tick_with_pairing`]). The runtime
//! resolves the scripted background policies against it, plays the tick and
//! records each interaction in both agents' dyadic histories; the focal
//! agent's reward is the payoff of its recorded interaction (0 if it had no
//! partner within reach). Then everyone moves: each focal agent one hop along
//! the fastest route to the hub of the district it chose (or stays), each
//! background agent a seeded random walk inside its home district.
//!
//! Background types are drawn per agent from its district's *profile*, and
//! the profiles are assigned to districts in a seeded order, so where the
//! good partners are must be found by visiting districts.

use crate::city::{City, CityConfig, N_DISTRICTS};
use crate::{epoch, is_coop, mean_need, Background, Payoff, IPD_ACTIONS};
use popgen_core::agent::CoreState;
use popgen_core::cognitive::NeedState;
use popgen_core::traits::Traits;
use popgen_core::AgentId;
use popgen_runtime::config::DyadicPairingConfig;
use popgen_runtime::{Runtime, RuntimeBuilder, RuntimeConfig};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

const SPATIAL_SALT: u64 = 0x5350_4154_4941_4C01;
const PAIR_SALT: u64 = 0x5041_4952_5300_0001;
const WALK_SALT: u64 = 0x5741_4C4B_0000_0001;

/// Number of movement choices: stay, or head for the hub of district 0..4.
pub const N_MOVES: usize = 1 + N_DISTRICTS;

/// Observation length (history depth 4).
pub const SPATIAL_OBS_DIM: usize = 33;

/// A district profile: background types with sampling weights.
pub type Profile = Vec<(Background, f32)>;

/// Configuration of a spatial reciprocity task.
#[derive(Clone, Debug)]
pub struct SpatialConfig {
    /// The city generator.
    pub city: CityConfig,
    /// Externally controlled agents.
    pub n_focal: usize,
    /// Simulator-controlled agents (homed round-robin over the districts).
    pub n_background: usize,
    /// Episode length in ticks.
    pub horizon: u64,
    /// One profile per district, assigned to districts in a seeded order.
    pub profiles: Vec<Profile>,
    /// Probability that a background agent moves on a given tick.
    pub move_prob: f32,
    /// Pairing radius in blocks (1.0: same or adjacent intersection).
    pub radius_blocks: f32,
    /// Prisoner's-dilemma payoffs.
    pub payoff: Payoff,
}

impl SpatialConfig {
    /// Check the configuration is usable.
    pub fn validate(&self) -> Result<(), String> {
        self.city.validate()?;
        if self.n_focal == 0 || self.horizon == 0 {
            return Err("n_focal and horizon must be at least 1".into());
        }
        if self.profiles.len() != N_DISTRICTS {
            return Err(format!("need {N_DISTRICTS} district profiles"));
        }
        for p in &self.profiles {
            if p.is_empty()
                || p.iter()
                    .any(|(b, w)| *w < 0.0 || *b == Background::Heuristic)
            {
                return Err("profiles need scripted IPD types with non-negative weights".into());
            }
            if p.iter().map(|(_, w)| w).sum::<f32>() <= 0.0 {
                return Err("profile weights must not all be zero".into());
            }
        }
        if self.city.cols < 2 * 2 || self.city.rows < 2 * 2 {
            return Err("spatial reciprocity needs at least 4 x 4 intersections".into());
        }
        Ok(())
    }

    /// Number of actions: `2 * N_MOVES` (`action = 2 * move + ipd`).
    pub fn n_actions(&self) -> usize {
        2 * N_MOVES
    }
}

/// Per-step diagnostics, indexed by focal agent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpatialInfo {
    /// Ticks completed.
    pub tick: u64,
    /// The IPD action each focal agent played on the last tick.
    pub applied_action: Vec<Option<String>>,
    /// Partner slot recorded by the runtime on the last tick.
    pub recorded_partner: Vec<Option<usize>>,
    /// Partner's action on the last tick.
    pub partner_action: Vec<Option<String>>,
    /// Partner slot for the next tick (`None`: nobody within reach).
    pub next_partner: Vec<Option<usize>>,
    /// Node each focal agent stands on.
    pub node: Vec<usize>,
    /// District each focal agent stands in.
    pub district: Vec<usize>,
    /// Fraction of all agents that played `cooperate` on the last tick.
    pub population_coop_rate: f32,
    /// Fraction of agents paired on the last tick.
    pub paired_fraction: f32,
    /// Mean need of the background population.
    pub background_mean_need: f32,
}

/// One step's result.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialStep {
    /// Observation per focal agent.
    pub obs: Vec<Vec<f32>>,
    /// Reward per focal agent.
    pub rewards: Vec<f32>,
    /// Episode over.
    pub done: bool,
    /// Diagnostics.
    pub info: SpatialInfo,
}

/// (applied action, partner slot, partner action) of one focal agent's last tick.
type LastTick = (Option<String>, Option<usize>, Option<String>);

struct State {
    runtime: Runtime,
    city: City,
    seed: u64,
    tick: u64,
    ids: Vec<AgentId>,
    slot_of: HashMap<AgentId, usize>,
    types: Vec<Option<Background>>,
    home: Vec<usize>,
    node: Vec<usize>,
    profile_of_district: [usize; N_DISTRICTS],
    history: HashMap<(usize, usize), Vec<(bool, bool)>>,
    /// Per focal agent and district: (payoff sum, meetings).
    district_stats: Vec<[(f32, u32); N_DISTRICTS]>,
    pairs: HashMap<usize, usize>,
    done: bool,
}

/// The spatial reciprocity environment.
pub struct SpatialEnv {
    cfg: SpatialConfig,
    st: Option<State>,
}

impl SpatialEnv {
    /// Validate and create (call [`Self::reset`] next).
    pub fn new(cfg: SpatialConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, st: None })
    }

    /// The configuration.
    pub fn config(&self) -> &SpatialConfig {
        &self.cfg
    }

    /// Build a world from `seed`.
    pub fn reset(&mut self, seed: u64) -> Result<(Vec<Vec<f32>>, SpatialInfo), String> {
        let cfg = &self.cfg;
        let mut rng = StdRng::seed_from_u64(seed ^ SPATIAL_SALT);
        let city = City::build(&cfg.city, &mut rng)?;
        let runtime = RuntimeBuilder::new()
            .config(RuntimeConfig {
                seed,
                ticks_per_second: 1,
                shard_count: 1,
                dyadic_pairing: Some(DyadicPairingConfig {
                    history_depth: 4,
                    prompt_framing: None,
                }),
                ..RuntimeConfig::default()
            })
            .build()
            .map_err(|e| e.to_string())?;
        let mut order: Vec<usize> = (0..N_DISTRICTS).collect();
        order.shuffle(&mut rng);
        let mut profile_of_district = [0; N_DISTRICTS];
        profile_of_district.copy_from_slice(&order);

        let n_total = cfg.n_focal + cfg.n_background;
        let (mut ids, mut types, mut home, mut node) = (vec![], vec![], vec![], vec![]);
        for slot in 0..n_total {
            let id = AgentId::from_rng(&mut rng);
            let traits = Traits::random(&mut rng);
            let (bg, h, at) = if slot < cfg.n_focal {
                let at = rng.gen_range(0..city.n_nodes());
                (None, city.district[at], at)
            } else {
                let d = (slot - cfg.n_focal) % N_DISTRICTS;
                let profile = &cfg.profiles[profile_of_district[d]];
                let total: f32 = profile.iter().map(|(_, w)| w).sum();
                let mut x = rng.gen_range(0.0..total);
                let mut ty = profile[profile.len() - 1].0;
                for (b, w) in profile {
                    if x < *w {
                        ty = *b;
                        break;
                    }
                    x -= w;
                }
                let at = *city.district_nodes[d].choose(&mut rng).expect("non-empty");
                (Some(ty), d, at)
            };
            let name = match bg {
                None => format!("focal_{slot}"),
                Some(_) => format!("background_{}", slot - cfg.n_focal),
            };
            let (x, y) = city.pos(at);
            let (forced_action, forced_policy) = bg.map(Background::script).unwrap_or((None, None));
            runtime.spawn_agent_full_scripted(
                CoreState {
                    id,
                    name,
                    traits,
                    ..CoreState::default()
                },
                x,
                y,
                Some(NeedState::default()),
                None,
                forced_action,
                forced_policy,
            );
            ids.push(id);
            types.push(bg);
            home.push(h);
            node.push(at);
        }
        let slot_of = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let mut st = State {
            runtime,
            city,
            seed,
            tick: 0,
            ids,
            slot_of,
            types,
            home,
            node,
            profile_of_district,
            history: HashMap::new(),
            district_stats: vec![[(0.0, 0); N_DISTRICTS]; cfg.n_focal],
            pairs: HashMap::new(),
            done: false,
        };
        st.pairs = proximity_pairs(&st, cfg.radius_blocks);
        let info = Self::info(cfg, &st, None);
        let obs = (0..cfg.n_focal)
            .map(|i| Self::observe(cfg, &st, i))
            .collect();
        self.st = Some(st);
        Ok((obs, info))
    }

    /// One action per focal agent (`2 * move + ipd`).
    pub fn step(&mut self, actions: &[usize]) -> Result<SpatialStep, String> {
        let cfg = &self.cfg;
        let st = self.st.as_mut().ok_or("call reset() before step()")?;
        if st.done {
            return Err("episode is over; call reset()".into());
        }
        if actions.len() != cfg.n_focal {
            return Err(format!(
                "expected {} actions, got {}",
                cfg.n_focal,
                actions.len()
            ));
        }
        if let Some(a) = actions.iter().find(|&&a| a >= cfg.n_actions()) {
            return Err(format!("action {a} out of range 0..{}", cfg.n_actions()));
        }
        for (i, &a) in actions.iter().enumerate() {
            st.runtime.with_agent_mut(&st.ids[i], |actor| {
                actor.scripted_action = Some(IPD_ACTIONS[a % 2].to_string());
            });
        }
        let tick = st.tick;
        let pairs: HashMap<AgentId, AgentId> = st
            .pairs
            .iter()
            .map(|(&a, &b)| (st.ids[a], st.ids[b]))
            .collect();
        let paired_fraction = st.pairs.len() as f32 / st.ids.len() as f32;
        let time = epoch() + jiff::SignedDuration::from_secs(tick as i64);
        let outcome =
            futures::executor::block_on(st.runtime.step_tick_with_pairing(tick, time, pairs));

        let mut rewards = vec![0.0; cfg.n_focal];
        let mut last = Vec::with_capacity(cfg.n_focal);
        for (i, reward) in rewards.iter_mut().enumerate() {
            let (activity, entry) = st
                .runtime
                .with_agent(&st.ids[i], |a| {
                    let e = a
                        .dyadic
                        .entries()
                        .last()
                        .filter(|e| e.tick == tick)
                        .map(|e| (e.partner, e.my_action.clone(), e.partner_action.clone()));
                    (a.current_activity.clone(), e)
                })
                .ok_or("focal agent missing from the runtime")?;
            let mut rec = (activity, None, None);
            if let Some((partner, mine, theirs)) = entry {
                let p = st.slot_of[&partner];
                let (me_c, them_c) = (is_coop(&mine), is_coop(&theirs));
                *reward = cfg.payoff.of(me_c, them_c);
                st.history.entry((i, p)).or_default().push((me_c, them_c));
                let d = st.city.district[st.node[i]];
                st.district_stats[i][d].0 += *reward;
                st.district_stats[i][d].1 += 1;
                rec.1 = Some(p);
                rec.2 = Some(theirs);
            }
            last.push(rec);
        }
        let n = outcome.decisions.len().max(1) as f32;
        let coop = outcome
            .decisions
            .iter()
            .filter(|d| is_coop(&d.action))
            .count() as f32
            / n;

        // Movement: focal agents by their choice, background by a seeded walk.
        for (i, &a) in actions.iter().enumerate() {
            let mv = a / 2;
            if mv > 0 {
                let hub = st.city.hubs[mv - 1];
                let here = st.node[i];
                let route = st.city.route(here, hub);
                st.node[i] = route.get(1).copied().unwrap_or(here);
            }
        }
        let mut wrng =
            StdRng::seed_from_u64(st.seed ^ WALK_SALT ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for slot in cfg.n_focal..st.ids.len() {
            if wrng.gen::<f32>() < cfg.move_prob {
                let here = st.node[slot];
                let opts: Vec<usize> = st.city.out[here]
                    .iter()
                    .flatten()
                    .map(|&e| st.city.edges[e].to)
                    .filter(|&v| st.city.district[v] == st.home[slot])
                    .collect();
                if let Some(&v) = opts.choose(&mut wrng) {
                    st.node[slot] = v;
                }
            }
        }
        for slot in 0..st.ids.len() {
            let (x, y) = st.city.pos(st.node[slot]);
            st.runtime
                .with_agent_mut(&st.ids[slot], |a| a.position = (x, y));
        }
        st.tick += 1;
        st.done = st.tick >= cfg.horizon;
        st.pairs = proximity_pairs(st, cfg.radius_blocks);

        let mut info = Self::info(cfg, st, Some(&last));
        info.population_coop_rate = coop;
        info.paired_fraction = paired_fraction;
        let obs = (0..cfg.n_focal)
            .map(|i| Self::observe(cfg, st, i))
            .collect();
        Ok(SpatialStep {
            obs,
            rewards,
            done: st.done,
            info,
        })
    }

    fn info(cfg: &SpatialConfig, st: &State, last: Option<&[LastTick]>) -> SpatialInfo {
        let bg: Vec<f32> = st.ids[cfg.n_focal..]
            .iter()
            .filter_map(|id| st.runtime.with_agent(id, |a| mean_need(&a.needs)))
            .collect();
        SpatialInfo {
            tick: st.tick,
            applied_action: (0..cfg.n_focal)
                .map(|i| last.and_then(|l| l[i].0.clone()))
                .collect(),
            recorded_partner: (0..cfg.n_focal)
                .map(|i| last.and_then(|l| l[i].1))
                .collect(),
            partner_action: (0..cfg.n_focal)
                .map(|i| last.and_then(|l| l[i].2.clone()))
                .collect(),
            next_partner: (0..cfg.n_focal)
                .map(|i| st.pairs.get(&i).copied())
                .collect(),
            node: st.node[..cfg.n_focal].to_vec(),
            district: st.node[..cfg.n_focal]
                .iter()
                .map(|&v| st.city.district[v])
                .collect(),
            population_coop_rate: 0.0,
            paired_fraction: 0.0,
            background_mean_need: if bg.is_empty() {
                0.0
            } else {
                bg.iter().sum::<f32>() / bg.len() as f32
            },
        }
    }

    fn observe(cfg: &SpatialConfig, st: &State, i: usize) -> Vec<f32> {
        let mut obs = Vec::with_capacity(SPATIAL_OBS_DIM);
        let partner = st.pairs.get(&i).copied();
        let empty = Vec::new();
        let hist = partner
            .and_then(|p| st.history.get(&(i, p)))
            .unwrap_or(&empty);
        for k in 0..4 {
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
            if partner.is_some() && m == 0 {
                1.0
            } else {
                0.0
            },
            (m.min(10) as f32) / 10.0,
            rate(|e| e.1),
            rate(|e| e.0),
            if partner.is_some() { 1.0 } else { 0.0 },
        ]);
        let here = st.node[i];
        let (w, h) = st.city.size();
        let (x, y) = st.city.pos(here);
        obs.extend([x / w, y / h]);
        let d = st.city.district[here];
        for k in 0..N_DISTRICTS {
            obs.push(if k == d { 1.0 } else { 0.0 });
        }
        for &(sum, n) in &st.district_stats[i] {
            let mean = if n == 0 {
                0.0
            } else {
                sum / n as f32 / cfg.payoff.temptation.max(1e-6)
            };
            obs.extend([mean.clamp(0.0, 1.0), (n.min(20) as f32) / 20.0]);
        }
        let near = (0..st.ids.len())
            .filter(|&j| {
                j != i && st.city.dist_blocks(here, st.node[j]) <= cfg.radius_blocks + 1e-4
            })
            .count();
        obs.push((near as f32 / 8.0).min(1.0));
        obs.push((st.tick as f32 / cfg.horizon as f32).min(1.0));
        debug_assert_eq!(obs.len(), SPATIAL_OBS_DIM);
        obs
    }

    /// Ticks completed.
    pub fn tick(&self) -> u64 {
        self.st.as_ref().map(|s| s.tick).unwrap_or(0)
    }

    /// **Privileged**: type of each focal agent's next partner (`"learner"`
    /// for another focal agent, `None` if unpaired).
    pub fn partner_types(&self) -> Vec<Option<&'static str>> {
        let Some(st) = self.st.as_ref() else {
            return vec![None; self.cfg.n_focal];
        };
        (0..self.cfg.n_focal)
            .map(|i| {
                st.pairs
                    .get(&i)
                    .map(|&p| st.types[p].map(Background::name).unwrap_or("learner"))
            })
            .collect()
    }

    /// **Privileged**: background type names by background index.
    pub fn background_types(&self) -> Vec<&'static str> {
        self.st
            .as_ref()
            .map(|s| s.types.iter().flatten().map(|b| b.name()).collect())
            .unwrap_or_default()
    }

    /// **Privileged**: for every district, the type names of the background
    /// agents homed there.
    pub fn district_types(&self) -> Vec<Vec<&'static str>> {
        let mut out = vec![Vec::new(); N_DISTRICTS];
        if let Some(st) = self.st.as_ref() {
            for slot in self.cfg.n_focal..st.ids.len() {
                if let Some(t) = st.types[slot] {
                    out[st.home[slot]].push(t.name());
                }
            }
        }
        out
    }

    /// **Privileged**: index of the profile assigned to each district.
    pub fn district_profiles(&self) -> Vec<usize> {
        self.st
            .as_ref()
            .map(|s| s.profile_of_district.to_vec())
            .unwrap_or_default()
    }

    /// Positions (metres) of every agent, focal first, then background.
    pub fn positions(&self) -> Vec<(f32, f32)> {
        self.st
            .as_ref()
            .map(|s| s.node.iter().map(|&v| s.city.pos(v)).collect())
            .unwrap_or_default()
    }

    /// The city's road segments as `(x0, y0, x1, y1, arterial)` (each once),
    /// its district of every node, and its hubs; for rendering.
    pub fn map(&self) -> Option<MapView> {
        self.st.as_ref().map(|s| MapView::of(&s.city))
    }
}

/// A static view of a city, for rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct MapView {
    /// Road segments `(x0, y0, x1, y1, arterial)`, each undirected segment once.
    pub segments: Vec<(f32, f32, f32, f32, bool)>,
    /// Node positions.
    pub nodes: Vec<(f32, f32)>,
    /// District of every node.
    pub district: Vec<usize>,
    /// Hub node of every district.
    pub hubs: Vec<usize>,
    /// Width and height in metres.
    pub size: (f32, f32),
}

impl MapView {
    /// Build from a city.
    pub fn of(city: &City) -> Self {
        let segments = city
            .edges
            .iter()
            .filter(|e| e.from < e.to)
            .map(|e| {
                let (a, b) = (city.pos(e.from), city.pos(e.to));
                (a.0, a.1, b.0, b.1, e.arterial)
            })
            .collect();
        Self {
            segments,
            nodes: (0..city.n_nodes()).map(|v| city.pos(v)).collect(),
            district: city.district.clone(),
            hubs: city.hubs.to_vec(),
            size: city.size(),
        }
    }
}

/// Greedy nearest-neighbour matching within `radius` blocks, in an order
/// shuffled by `(seed, tick)`; ties go to the lower slot. Both directions are
/// in the map.
fn proximity_pairs(st: &State, radius: f32) -> HashMap<usize, usize> {
    let n = st.ids.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng =
        StdRng::seed_from_u64(st.seed ^ PAIR_SALT ^ st.tick.wrapping_mul(0xD1B5_4A32_D192_ED03));
    order.shuffle(&mut rng);
    let mut pairs = HashMap::new();
    for &a in &order {
        if pairs.contains_key(&a) {
            continue;
        }
        let mut best: Option<(f32, usize)> = None;
        for b in 0..n {
            if b == a || pairs.contains_key(&b) {
                continue;
            }
            let d = st.city.dist_blocks(st.node[a], st.node[b]);
            if d <= radius + 1e-4 && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, b));
            }
        }
        if let Some((_, b)) = best {
            pairs.insert(a, b);
            pairs.insert(b, a);
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use Background::*;

    pub(crate) fn config(n_focal: usize) -> SpatialConfig {
        SpatialConfig {
            city: CityConfig {
                cols: 6,
                rows: 6,
                block: 100.0,
                arterial_every: 3,
                arterial_ticks: 1,
                street_ticks: 1,
                drop_streets: 0.0,
            },
            n_focal,
            n_background: 23,
            horizon: 80,
            profiles: vec![
                vec![(AlwaysCooperate, 0.6), (GrimTrigger, 0.4)],
                vec![(Wsls, 0.5), (GrimTrigger, 0.5)],
                vec![
                    (AlwaysCooperate, 1.0),
                    (Wsls, 1.0),
                    (AlwaysDefect, 1.0),
                    (GrimTrigger, 1.0),
                ],
                vec![(AlwaysDefect, 0.7), (Wsls, 0.3)],
            ],
            move_prob: 0.5,
            radius_blocks: 1.0,
            payoff: Payoff::default(),
        }
    }

    fn rollout(cfg: SpatialConfig, seed: u64) -> Vec<SpatialStep> {
        let mut env = SpatialEnv::new(cfg).unwrap();
        env.reset(seed).unwrap();
        let mut rng = StdRng::seed_from_u64(5);
        let (nf, na) = (env.config().n_focal, env.config().n_actions());
        let mut out = vec![];
        loop {
            let a: Vec<usize> = (0..nf).map(|_| rng.gen_range(0..na)).collect();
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
        for nf in [1, 3] {
            let a = rollout(config(nf), 4);
            assert_eq!(a, rollout(config(nf), 4));
            assert_ne!(a, rollout(config(nf), 5));
        }
    }

    #[test]
    fn reward_is_the_payoff_the_runtime_recorded_with_the_predicted_partner() {
        let mut env = SpatialEnv::new(config(1)).unwrap();
        let (obs, mut info) = env.reset(9).unwrap();
        assert_eq!(obs[0].len(), SPATIAL_OBS_DIM);
        let mut paired = 0;
        for t in 0..80 {
            let predicted = info.next_partner[0];
            let ipd = t % 2;
            let r = env.step(&[2 + ipd]).unwrap();
            assert_eq!(r.info.recorded_partner[0], predicted);
            match predicted {
                Some(_) => {
                    paired += 1;
                    let theirs = r.info.partner_action[0].as_deref() == Some("cooperate");
                    assert_eq!(r.rewards[0], Payoff::default().of(ipd == 0, theirs));
                }
                None => assert_eq!(r.rewards[0], 0.0),
            }
            info = r.info;
        }
        assert!(paired > 40, "focal agent was paired only {paired} times");
    }

    #[test]
    fn heading_for_a_hub_reaches_it_and_background_stays_home() {
        let mut env = SpatialEnv::new(config(1)).unwrap();
        env.reset(2).unwrap();
        let hub = env.st.as_ref().unwrap().city.hubs[3];
        for _ in 0..12 {
            env.step(&[2 * 4]).unwrap();
        }
        let st = env.st.as_ref().unwrap();
        assert_eq!(st.node[0], hub);
        for slot in 1..st.ids.len() {
            assert_eq!(st.city.district[st.node[slot]], st.home[slot]);
        }
    }

    #[test]
    fn district_types_follow_the_assigned_profiles() {
        let mut env = SpatialEnv::new(config(1)).unwrap();
        env.reset(1).unwrap();
        let profiles = env.district_profiles();
        for (d, types) in env.district_types().iter().enumerate() {
            let allowed: Vec<&str> = env.cfg.profiles[profiles[d]]
                .iter()
                .map(|(b, _)| b.name())
                .collect();
            assert!(types.iter().all(|t| allowed.contains(t)));
        }
    }
}
