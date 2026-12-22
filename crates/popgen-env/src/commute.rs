//! Commute: cross a seeded city whose background commuters congest the roads.
//!
//! The focal agent starts at a home intersection and must reach a
//! destination in the central business district (CBD) by a deadline. The
//! background population, spawned in the runtime like every other PopGen
//! agent, commutes from homes outside the CBD to workplaces inside it, with
//! seeded departure times around a rush-hour peak, along the free-flow
//! fastest route from `popgen_world::astar`.
//!
//! **Congestion.** A directed road segment `e` with free-flow time `t0(e)`
//! ticks and capacity `cap(e)` agents takes
//! `ceil(t0 · (1 + alpha · (load / cap)^2))` ticks (capped at `8 · t0`) to
//! traverse for an agent that enters it while `load` background agents are
//! on it. The background does not react to the focal agent, so its
//! trajectories, and every segment's load at every tick, are a function of
//! the seed; they are computed at reset.
//!
//! **Decisions.** One step is one decision at an intersection: wait one tick,
//! or take the segment to the north, east, south or west. The step lasts as
//! many ticks as the traversal; the runtime advances tick by tick throughout.
//!
//! **Reward** (all from simulator state): `-time_cost` per tick elapsed,
//! `-crowd_cost · load / cap` per tick spent on a segment, and on arrival
//! `arrival_bonus` minus `late_cost` per tick after the deadline (floored at
//! 0). The episode ends on arrival or once `horizon` ticks have elapsed.

use crate::city::{City, CityConfig, DIRECTIONS};
use crate::{epoch, mean_need};
use popgen_core::agent::CoreState;
use popgen_core::cognitive::NeedState;
use popgen_core::traits::Traits;
use popgen_core::AgentId;
use popgen_runtime::{Runtime, RuntimeBuilder, RuntimeConfig};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

const COMMUTE_SALT: u64 = 0x434F_4D4D_5554_4501;

/// Actions: 0 wait, 1 north, 2 east, 3 south, 4 west.
pub const COMMUTE_ACTIONS: [&str; 5] = ["wait", "north", "east", "south", "west"];

/// Observation length.
pub const COMMUTE_OBS_DIM: usize = 36;

const MAX_SLOWDOWN: u32 = 8;
const TOGO_NORM: f32 = 128.0;

/// Configuration of a commute task.
#[derive(Clone, Debug)]
pub struct CommuteConfig {
    /// The city generator.
    pub city: CityConfig,
    /// Background commuters.
    pub n_background: usize,
    /// Episode limit in ticks.
    pub horizon: u64,
    /// Agents an arterial segment carries before it slows (per direction).
    pub arterial_capacity: f32,
    /// Agents a side-street segment carries before it slows (per direction).
    pub street_capacity: f32,
    /// Congestion strength `alpha`.
    pub alpha: f32,
    /// Half-width (in intersections, from the centre) of the CBD square.
    pub cbd_radius: usize,
    /// Mean background departure tick (relative to the focal agent's start).
    pub depart_mean: f32,
    /// Standard deviation of background departure ticks.
    pub depart_sd: f32,
    /// Ticks simulated before the focal agent starts (background only).
    pub warmup: u64,
    /// Deadline = `deadline_factor ×` the free-flow trip time.
    pub deadline_factor: f32,
    /// Minimum focal trip length in free-flow ticks.
    pub min_trip_ticks: u32,
    /// Cost per tick elapsed.
    pub time_cost: f32,
    /// Cost per tick per unit of load / capacity on the focal agent's segment.
    pub crowd_cost: f32,
    /// Reward for arriving by the deadline.
    pub arrival_bonus: f32,
    /// Bonus lost per tick late.
    pub late_cost: f32,
}

impl CommuteConfig {
    /// Check the configuration is usable.
    pub fn validate(&self) -> Result<(), String> {
        self.city.validate()?;
        if self.horizon == 0 {
            return Err("horizon must be at least 1".into());
        }
        if self.arterial_capacity <= 0.0 || self.street_capacity <= 0.0 {
            return Err("capacities must be positive".into());
        }
        let core = 2 * self.cbd_radius + 1;
        if core >= self.city.cols || core >= self.city.rows {
            return Err("the CBD must leave room for homes".into());
        }
        Ok(())
    }
}

/// Per-step diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommuteInfo {
    /// Ticks elapsed.
    pub tick: u64,
    /// Ticks the last step took.
    pub step_ticks: u64,
    /// The action applied (`"wait"` if the chosen direction has no road).
    pub applied_action: String,
    /// Valid actions (wait is always valid).
    pub action_mask: Vec<u8>,
    /// Node the focal agent stands on.
    pub node: usize,
    /// Destination node.
    pub destination: usize,
    /// Deadline tick.
    pub deadline: u64,
    /// Arrived at the destination.
    pub arrived: bool,
    /// Crowding (sum over ticks of load / capacity) on the last step.
    pub crowding: f32,
    /// Background commuters on the road (not yet departed or arrived excluded).
    pub background_on_road: usize,
    /// Free-flow trip time from home, in ticks.
    pub free_flow_ticks: u32,
    /// Mean need of the background population (runtime state).
    pub background_mean_need: f32,
}

/// One step's result.
#[derive(Clone, Debug, PartialEq)]
pub struct CommuteStep {
    /// Observation.
    pub obs: Vec<f32>,
    /// Reward.
    pub reward: f32,
    /// Episode over.
    pub done: bool,
    /// Diagnostics.
    pub info: CommuteInfo,
}

/// One background agent's journey: legs `(edge, enter, exit)`.
struct Journey {
    home: usize,
    work: usize,
    depart: i64,
    legs: Vec<(usize, i64, i64)>,
}

struct State {
    runtime: Runtime,
    city: City,
    ids: Vec<AgentId>,
    journeys: Vec<Journey>,
    /// `load[t][e]` for t in 0..len: background agents on edge e during tick t.
    load: Vec<Vec<u16>>,
    on_road: Vec<u32>,
    tick: u64,
    node: usize,
    home: usize,
    dest: usize,
    deadline: u64,
    free_flow: Vec<u32>,
    /// Focal legs so far: (from, to, enter, exit).
    trail: Vec<(usize, usize, u64, u64)>,
    arrived: bool,
    done: bool,
    oracle: Option<Vec<Vec<(f32, u8)>>>,
}

/// The commute environment.
pub struct CommuteEnv {
    cfg: CommuteConfig,
    st: Option<State>,
}

impl CommuteEnv {
    /// Validate and create.
    pub fn new(cfg: CommuteConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, st: None })
    }

    /// The configuration.
    pub fn config(&self) -> &CommuteConfig {
        &self.cfg
    }

    fn capacity(cfg: &CommuteConfig, arterial: bool) -> f32 {
        if arterial {
            cfg.arterial_capacity
        } else {
            cfg.street_capacity
        }
    }

    fn traverse_ticks(cfg: &CommuteConfig, city: &City, e: usize, load: u16) -> u32 {
        let edge = city.edges[e];
        let ratio = load as f32 / Self::capacity(cfg, edge.arterial);
        let t = (edge.ticks as f32 * (1.0 + cfg.alpha * ratio * ratio)).ceil() as u32;
        t.clamp(edge.ticks, MAX_SLOWDOWN * edge.ticks)
    }

    /// Build the city, the commuters and their journeys from `seed`.
    pub fn reset(&mut self, seed: u64) -> Result<(Vec<f32>, CommuteInfo), String> {
        let cfg = &self.cfg;
        let mut rng = StdRng::seed_from_u64(seed ^ COMMUTE_SALT);
        let mut city = City::build(&cfg.city, &mut rng)?;
        let (cols, rows) = (cfg.city.cols, cfg.city.rows);
        let (cc, cr) = (cols / 2, rows / 2);
        let in_cbd = |v: usize| {
            (v % cols).abs_diff(cc) <= cfg.cbd_radius && (v / cols).abs_diff(cr) <= cfg.cbd_radius
        };
        let cbd: Vec<usize> = (0..city.n_nodes()).filter(|&v| in_cbd(v)).collect();
        let outer: Vec<usize> = (0..city.n_nodes()).filter(|&v| !in_cbd(v)).collect();

        // Focal trip: a home outside the CBD at least `min_trip_ticks` from a
        // CBD destination (falls back to the farthest pair tried).
        let mut best = (0, outer[0], cbd[0], Vec::new());
        for _ in 0..64 {
            let h = *outer.choose(&mut rng).expect("outer");
            let d = *cbd.choose(&mut rng).expect("cbd");
            let ff = city.cost_to_go(d, |e| city.edges[e].ticks);
            if ff[h] > best.0 {
                best = (ff[h], h, d, ff.clone());
            }
            if ff[h] >= cfg.min_trip_ticks {
                best = (ff[h], h, d, ff);
                break;
            }
        }
        let (ff_trip, home, dest, free_flow) = best;
        let deadline = (ff_trip as f32 * cfg.deadline_factor).round() as u64;

        // Background journeys, simulated tick by tick from -warmup.
        let mut journeys: Vec<Journey> = (0..cfg.n_background)
            .map(|_| {
                let home = *outer.choose(&mut rng).expect("outer");
                let work = *cbd.choose(&mut rng).expect("cbd");
                // Box-Muller normal departure.
                let (u1, u2): (f32, f32) = (rng.gen_range(1e-6..1.0), rng.gen());
                let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                let depart = (cfg.depart_mean + cfg.depart_sd * z).round() as i64;
                Journey {
                    home,
                    work,
                    depart: depart.max(-(cfg.warmup as i64)),
                    legs: Vec::new(),
                }
            })
            .collect();
        let routes: Vec<Vec<usize>> = journeys
            .iter()
            .map(|j| city.route(j.home, j.work))
            .collect();
        let max_t0 = cfg.city.arterial_ticks.max(cfg.city.street_ticks) as u64;
        let len = (cfg.horizon + MAX_SLOWDOWN as u64 * max_t0 + 2) as usize;
        let t_start = -(cfg.warmup as i64);
        let n_edges = city.edges.len();
        let mut live = vec![0u16; n_edges];
        let mut load = vec![vec![0u16; n_edges]; len];
        let mut on_road = vec![0u32; len];
        // Per agent: (route position, busy until).
        let mut cursor: Vec<(usize, i64)> = vec![(0, i64::MIN); journeys.len()];
        for t in t_start..len as i64 {
            // Exits first, so a segment frees up at the tick an agent leaves it.
            for (k, j) in journeys.iter().enumerate() {
                if let Some(&(e, _, exit)) = j.legs.last() {
                    if exit == t && cursor[k].1 == t {
                        live[e] -= 1;
                    }
                }
            }
            for (k, j) in journeys.iter_mut().enumerate() {
                let (pos, busy) = cursor[k];
                let route = &routes[k];
                if t < j.depart || pos + 1 >= route.len() || busy > t {
                    continue;
                }
                let e = city
                    .edge_between(route[pos], route[pos + 1])
                    .expect("routes follow edges");
                let dt = Self::traverse_ticks(cfg, &city, e, live[e]) as i64;
                live[e] += 1;
                j.legs.push((e, t, t + dt));
                cursor[k] = (pos + 1, t + dt);
            }
            if t >= 0 {
                load[t as usize].copy_from_slice(&live);
                on_road[t as usize] = live.iter().map(|&x| x as u32).sum();
            }
        }

        let runtime = RuntimeBuilder::new()
            .config(RuntimeConfig {
                seed,
                ticks_per_second: 1,
                shard_count: 1,
                ..RuntimeConfig::default()
            })
            .build()
            .map_err(|e| e.to_string())?;
        let mut ids = Vec::with_capacity(1 + journeys.len());
        for slot in 0..=journeys.len() {
            let id = AgentId::from_rng(&mut rng);
            let at = if slot == 0 {
                home
            } else {
                journeys[slot - 1].home
            };
            let (x, y) = city.pos(at);
            runtime.spawn_agent_full_scripted(
                CoreState {
                    id,
                    name: if slot == 0 {
                        "focal_0".into()
                    } else {
                        format!("background_{}", slot - 1)
                    },
                    traits: Traits::random(&mut rng),
                    ..CoreState::default()
                },
                x,
                y,
                Some(NeedState::default()),
                None,
                Some("sleep".into()),
                None,
            );
            ids.push(id);
        }
        let st = State {
            runtime,
            city,
            ids,
            journeys,
            load,
            on_road,
            tick: 0,
            node: home,
            home,
            dest,
            deadline,
            free_flow,
            trail: Vec::new(),
            arrived: false,
            done: false,
            oracle: None,
        };
        let info = Self::info(cfg, &st, 0, "wait", 0.0);
        let obs = Self::observe(cfg, &st);
        self.st = Some(st);
        Ok((obs, info))
    }

    fn load_at(st: &State, t: u64, e: usize) -> u16 {
        st.load
            .get(t as usize)
            .or(st.load.last())
            .map(|l| l[e])
            .unwrap_or(0)
    }

    /// Ticks and crowding of entering edge `e` at tick `t`.
    fn traversal(cfg: &CommuteConfig, st: &State, e: usize, t: u64) -> (u64, f32) {
        let k = Self::traverse_ticks(cfg, &st.city, e, Self::load_at(st, t, e)) as u64;
        let cap = Self::capacity(cfg, st.city.edges[e].arterial);
        let crowd = (t..t + k)
            .map(|tau| Self::load_at(st, tau, e) as f32 / cap)
            .sum();
        (k, crowd)
    }

    fn arrival_reward(cfg: &CommuteConfig, deadline: u64, t: u64) -> f32 {
        let late = t.saturating_sub(deadline) as f32;
        (cfg.arrival_bonus - cfg.late_cost * late).max(0.0)
    }

    /// Wait (0) or move north/east/south/west (1-4).
    pub fn step(&mut self, action: usize) -> Result<CommuteStep, String> {
        let cfg = &self.cfg;
        let st = self.st.as_mut().ok_or("call reset() before step()")?;
        if st.done {
            return Err("episode is over; call reset()".into());
        }
        if action >= COMMUTE_ACTIONS.len() {
            return Err(format!("action {action} out of range 0..5"));
        }
        let t0 = st.tick;
        let edge = (action > 0)
            .then(|| st.city.out[st.node][action - 1])
            .flatten();
        let (k, crowd, applied) = match edge {
            Some(e) => {
                let (k, crowd) = Self::traversal(cfg, st, e, t0);
                (k, crowd, COMMUTE_ACTIONS[action])
            }
            None => (1, 0.0, "wait"),
        };
        // Advance the simulator tick by tick, moving everyone.
        for t in t0..t0 + k {
            let focal_pos = match edge {
                Some(e) => {
                    let (a, b) = (
                        st.city.pos(st.city.edges[e].from),
                        st.city.pos(st.city.edges[e].to),
                    );
                    let f = (t + 1 - t0) as f32 / k as f32;
                    (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
                }
                None => st.city.pos(st.node),
            };
            let focal_act = if edge.is_some() { "commute" } else { "wait" };
            st.runtime.with_agent_mut(&st.ids[0], |a| {
                a.position = focal_pos;
                a.scripted_action = Some(focal_act.into());
            });
            for (k_bg, j) in st.journeys.iter().enumerate() {
                let (pos, act) = journey_state(&st.city, j, t as i64 + 1);
                st.runtime.with_agent_mut(&st.ids[k_bg + 1], |a| {
                    a.position = pos;
                    a.scripted_action = Some(act.into());
                });
            }
            let time = epoch() + jiff::SignedDuration::from_secs(t as i64);
            futures::executor::block_on(st.runtime.step_tick(t, time));
        }
        st.tick = t0 + k;
        let mut reward = -cfg.time_cost * k as f32 - cfg.crowd_cost * crowd;
        if let Some(e) = edge {
            let (from, to) = (st.city.edges[e].from, st.city.edges[e].to);
            st.trail.push((from, to, t0, st.tick));
            st.node = to;
        }
        if st.node == st.dest {
            st.arrived = true;
            reward += Self::arrival_reward(cfg, st.deadline, st.tick);
        }
        st.done = st.arrived || st.tick >= cfg.horizon;
        let info = Self::info(cfg, st, k, applied, crowd);
        Ok(CommuteStep {
            obs: Self::observe(cfg, st),
            reward,
            done: st.done,
            info,
        })
    }

    fn info(cfg: &CommuteConfig, st: &State, k: u64, applied: &str, crowd: f32) -> CommuteInfo {
        let mut mask = vec![1u8; 5];
        for d in 0..4 {
            mask[d + 1] = st.city.out[st.node][d].is_some() as u8;
        }
        let bg: Vec<f32> = st.ids[1..]
            .iter()
            .filter_map(|id| st.runtime.with_agent(id, |a| mean_need(&a.needs)))
            .collect();
        let _ = cfg;
        CommuteInfo {
            tick: st.tick,
            step_ticks: k,
            applied_action: applied.into(),
            action_mask: mask,
            node: st.node,
            destination: st.dest,
            deadline: st.deadline,
            arrived: st.arrived,
            crowding: crowd,
            background_on_road: Self::on_road(st) as usize,
            free_flow_ticks: st.free_flow[st.home],
            background_mean_need: if bg.is_empty() {
                0.0
            } else {
                bg.iter().sum::<f32>() / bg.len() as f32
            },
        }
    }

    fn on_road(st: &State) -> u32 {
        st.on_road
            .get(st.tick as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Live (current-load) cost-to-go to the destination from every node.
    fn live_to_go(cfg: &CommuteConfig, st: &State) -> Vec<u32> {
        st.city.cost_to_go(st.dest, |e| {
            Self::traverse_ticks(cfg, &st.city, e, Self::load_at(st, st.tick, e))
        })
    }

    fn observe(cfg: &CommuteConfig, st: &State) -> Vec<f32> {
        let mut obs = Vec::with_capacity(COMMUTE_OBS_DIM);
        let live = Self::live_to_go(cfg, st);
        let norm = |x: u32| (x as f32 / TOGO_NORM).min(1.0);
        for d in 0..4 {
            match st.city.out[st.node][d] {
                Some(e) => {
                    let edge = st.city.edges[e];
                    let l = Self::load_at(st, st.tick, e);
                    let cap = Self::capacity(cfg, edge.arterial);
                    obs.extend([
                        1.0,
                        edge.arterial as u8 as f32,
                        (edge.ticks as f32 / 16.0).min(1.0),
                        (l as f32 / cap / 4.0).min(1.0),
                        (Self::traverse_ticks(cfg, &st.city, e, l) as f32 / 32.0).min(1.0),
                        norm(st.free_flow[edge.to]),
                        norm(live[edge.to]),
                    ]);
                }
                None => obs.extend([0.0; 7]),
            }
        }
        let (w, h) = st.city.size();
        let (x, y) = st.city.pos(st.node);
        let (dx, dy) = st.city.pos(st.dest);
        let n_edges = st.city.edges.len().max(1) as f32;
        obs.extend([
            ((dx - x) / w * 0.5 + 0.5).clamp(0.0, 1.0),
            ((dy - y) / h * 0.5 + 0.5).clamp(0.0, 1.0),
            (st.tick as f32 / cfg.horizon as f32).min(1.0),
            (st.deadline.saturating_sub(st.tick) as f32 / cfg.horizon as f32).min(1.0),
            (st.tick > st.deadline) as u8 as f32,
            norm(st.free_flow[st.node]),
            norm(live[st.node]),
            (Self::on_road(st) as f32 / n_edges / cfg.arterial_capacity).min(1.0),
        ]);
        debug_assert_eq!(obs.len(), COMMUTE_OBS_DIM);
        obs
    }

    /// Ticks elapsed.
    pub fn tick(&self) -> u64 {
        self.st.as_ref().map(|s| s.tick).unwrap_or(0)
    }

    /// **Privileged** reference: the action of an optimal policy from the
    /// current state. Computed by dynamic programming over (node, tick) on the
    /// background's precomputed loads, which the focal agent cannot affect,
    /// so the policy is exactly optimal for the episode's return.
    pub fn oracle_action(&mut self) -> Option<usize> {
        let cfg = self.cfg.clone();
        let st = self.st.as_mut()?;
        if st.oracle.is_none() {
            st.oracle = Some(Self::solve(&cfg, st));
        }
        let table = st.oracle.as_ref()?;
        table
            .get(st.tick as usize)
            .map(|row| row[st.node].1 as usize)
    }

    /// **Privileged**: the optimal expected return from the reset state.
    pub fn oracle_value(&mut self) -> Option<f32> {
        let cfg = self.cfg.clone();
        let st = self.st.as_mut()?;
        if st.oracle.is_none() {
            st.oracle = Some(Self::solve(&cfg, st));
        }
        let table = st.oracle.as_ref()?;
        table.get(st.tick as usize).map(|row| row[st.node].0)
    }

    fn solve(cfg: &CommuteConfig, st: &State) -> Vec<Vec<(f32, u8)>> {
        let h = cfg.horizon as usize;
        let n = st.city.n_nodes();
        // V[t][v] for t in 0..h; V at t >= h is 0 (episode over, no bonus).
        let mut v = vec![vec![(0.0f32, 0u8); n]; h + 1];
        for t in (0..h).rev() {
            let mut row = vec![(0.0f32, 0u8); n];
            for (u, slot) in row.iter_mut().enumerate() {
                if u == st.dest {
                    continue;
                }
                let next = |tt: usize, node: usize| if tt >= h { 0.0 } else { v[tt][node].0 };
                let mut best = (-cfg.time_cost + next(t + 1, u), 0u8);
                for d in 0..4 {
                    if let Some(e) = st.city.out[u][d] {
                        let (k, crowd) = Self::traversal(cfg, st, e, t as u64);
                        let to = st.city.edges[e].to;
                        let arrive = t + k as usize;
                        let mut val = -cfg.time_cost * k as f32 - cfg.crowd_cost * crowd;
                        val += if to == st.dest {
                            Self::arrival_reward(cfg, st.deadline, arrive as u64)
                        } else {
                            next(arrive, to)
                        };
                        if val > best.0 + 1e-6 {
                            best = (val, d as u8 + 1);
                        }
                    }
                }
                *slot = best;
            }
            v[t] = row;
        }
        v
    }

    /// Positions (metres) of every agent at tick `t` (focal first), for
    /// rendering. The focal agent's position is only known up to the
    /// current tick.
    pub fn positions_at(&self, t: u64) -> Vec<(f32, f32)> {
        let Some(st) = self.st.as_ref() else {
            return vec![];
        };
        let mut out = Vec::with_capacity(1 + st.journeys.len());
        let mut focal = st.city.pos(st.home);
        for &(a, b, enter, exit) in &st.trail {
            if t >= exit {
                focal = st.city.pos(b);
            } else if t > enter {
                let (pa, pb) = (st.city.pos(a), st.city.pos(b));
                let f = (t - enter) as f32 / (exit - enter) as f32;
                focal = (pa.0 + (pb.0 - pa.0) * f, pa.1 + (pb.1 - pa.1) * f);
            }
        }
        out.push(focal);
        for j in &st.journeys {
            out.push(journey_state(&st.city, j, t as i64).0);
        }
        out
    }

    /// Background load on each directed segment at tick `t`, as
    /// `(from, to, load, capacity)`, for rendering.
    pub fn loads_at(&self, t: u64) -> Vec<(usize, usize, u16, f32)> {
        let Some(st) = self.st.as_ref() else {
            return vec![];
        };
        st.city
            .edges
            .iter()
            .enumerate()
            .map(|(e, edge)| {
                (
                    edge.from,
                    edge.to,
                    Self::load_at(st, t, e),
                    Self::capacity(&self.cfg, edge.arterial),
                )
            })
            .collect()
    }

    /// Home, destination and deadline of the current episode.
    pub fn trip(&self) -> Option<(usize, usize, u64)> {
        self.st.as_ref().map(|s| (s.home, s.dest, s.deadline))
    }

    /// Static map view for rendering.
    pub fn map(&self) -> Option<crate::spatial::MapView> {
        self.st
            .as_ref()
            .map(|s| crate::spatial::MapView::of(&s.city))
    }

    /// Direction names in action order (after `wait`).
    pub fn directions() -> [&'static str; 4] {
        DIRECTIONS
    }
}

/// Position and activity of a background commuter at tick `t`.
fn journey_state(city: &City, j: &Journey, t: i64) -> ((f32, f32), &'static str) {
    if t < j.depart || j.legs.is_empty() {
        return (city.pos(j.home), "sleep");
    }
    for &(e, enter, exit) in &j.legs {
        if t < exit {
            let edge = city.edges[e];
            if t < enter {
                return (city.pos(edge.from), "commute");
            }
            let (a, b) = (city.pos(edge.from), city.pos(edge.to));
            let f = (t - enter) as f32 / (exit - enter) as f32;
            return ((a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f), "commute");
        }
    }
    (city.pos(j.work), "work")
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn config() -> CommuteConfig {
        CommuteConfig {
            city: CityConfig {
                cols: 7,
                rows: 7,
                block: 100.0,
                arterial_every: 3,
                arterial_ticks: 2,
                street_ticks: 4,
                drop_streets: 0.0,
            },
            n_background: 120,
            horizon: 120,
            arterial_capacity: 4.0,
            street_capacity: 2.0,
            alpha: 1.0,
            cbd_radius: 1,
            depart_mean: 10.0,
            depart_sd: 10.0,
            warmup: 20,
            deadline_factor: 1.5,
            min_trip_ticks: 16,
            time_cost: 1.0,
            crowd_cost: 1.0,
            arrival_bonus: 100.0,
            late_cost: 2.0,
        }
    }

    fn rollout(
        seed: u64,
        policy: impl Fn(&mut CommuteEnv, &[f32], usize) -> usize,
    ) -> Vec<CommuteStep> {
        let mut env = CommuteEnv::new(config()).unwrap();
        let (mut obs, _) = env.reset(seed).unwrap();
        let mut out = vec![];
        for i in 0.. {
            let a = policy(&mut env, &obs, i);
            let r = env.step(a).unwrap();
            obs = r.obs.clone();
            let done = r.done;
            out.push(r);
            if done {
                break;
            }
        }
        out
    }

    #[test]
    fn same_seed_and_actions_replay_exactly() {
        let p = |_: &mut CommuteEnv, _: &[f32], i: usize| (i * 7 + 3) % 5;
        let a = rollout(3, p);
        assert_eq!(a, rollout(3, p));
        assert_ne!(a, rollout(4, p));
    }

    #[test]
    fn oracle_value_is_the_return_it_achieves_and_beats_free_flow_routing() {
        for seed in 0..6 {
            let mut env = CommuteEnv::new(config()).unwrap();
            env.reset(seed).unwrap();
            let value = env.oracle_value().unwrap();
            let steps = rollout(seed, |env, _, _| env.oracle_action().unwrap());
            let ret: f32 = steps.iter().map(|s| s.reward).sum();
            assert!((ret - value).abs() < 1e-3, "seed {seed}: {ret} vs {value}");
            assert!(steps.last().unwrap().info.arrived);
            // Free-flow routing: follow the static shortest path.
            let ff: f32 = rollout(seed, |_, obs, _| {
                (0..4)
                    .filter(|&d| obs[7 * d] > 0.5)
                    .min_by(|&a, &b| {
                        let ca = obs[7 * a + 2] * 16.0 + obs[7 * a + 5] * TOGO_NORM;
                        let cb = obs[7 * b + 2] * 16.0 + obs[7 * b + 5] * TOGO_NORM;
                        ca.total_cmp(&cb)
                    })
                    .map(|d| d + 1)
                    .unwrap()
            })
            .iter()
            .map(|s| s.reward)
            .sum();
            assert!(
                ret >= ff - 1e-3,
                "seed {seed}: oracle {ret} < free-flow {ff}"
            );
        }
    }

    #[test]
    fn congestion_slows_a_loaded_segment() {
        let cfg = config();
        let city = City::build(&cfg.city, &mut StdRng::seed_from_u64(0)).unwrap();
        let e = (0..city.edges.len())
            .find(|&e| city.edges[e].arterial)
            .unwrap();
        let free = CommuteEnv::traverse_ticks(&cfg, &city, e, 0);
        assert_eq!(free, city.edges[e].ticks);
        assert!(CommuteEnv::traverse_ticks(&cfg, &city, e, 8) > free);
        assert!(CommuteEnv::traverse_ticks(&cfg, &city, e, 1000) <= MAX_SLOWDOWN * free);
    }

    #[test]
    fn invalid_moves_wait_and_the_mask_says_so() {
        let mut env = CommuteEnv::new(config()).unwrap();
        let (_, info) = env.reset(1).unwrap();
        let bad = (1..5).find(|&a| info.action_mask[a] == 0);
        if let Some(a) = bad {
            let r = env.step(a).unwrap();
            assert_eq!(r.info.applied_action, "wait");
            assert_eq!(r.info.step_ticks, 1);
        }
        assert!(env.step(5).is_err());
    }
}
