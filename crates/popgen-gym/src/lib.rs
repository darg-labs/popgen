//! PyO3 bindings for [`popgen_env`]: the native core of the `popgen_gym`
//! Python package. The Gymnasium and PettingZoo wrappers live in
//! `python/popgen_gym`.

use popgen_env::city::CityConfig;
use popgen_env::commute::{CommuteConfig, CommuteEnv, CommuteInfo, COMMUTE_ACTIONS};
use popgen_env::spatial::{MapView, SpatialConfig, SpatialEnv, SpatialInfo};
use popgen_env::{
    Background, Composition, EnvConfig, Payoff, PopEnv, StepInfo, Task, ACTIVITIES, IPD_ACTIONS,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Obs = Vec<Vec<f32>>;

fn info_to_dict(py: Python<'_>, info: &StepInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tick", info.tick)?;
    d.set_item("applied_action", info.applied_action.clone())?;
    d.set_item("recorded_partner", info.recorded_partner.clone())?;
    d.set_item("partner_action", info.partner_action.clone())?;
    d.set_item("next_partner", info.next_partner.clone())?;
    d.set_item("focal_mean_need", info.focal_mean_need.clone())?;
    d.set_item("background_mean_need", info.background_mean_need)?;
    d.set_item("population_coop_rate", info.population_coop_rate)?;
    Ok(d.unbind())
}

/// The native environment: `n_focal` externally controlled agents inside a
/// seeded background population simulated by the PopGen runtime.
///
/// `reset(seed)` returns `(obs, info)` and `step(actions)` returns
/// `(obs, rewards, done, info)`, where `obs` holds one list of floats per focal
/// agent and `actions` one action index per focal agent.
#[pyclass(module = "popgen_gym._native", unsendable)]
struct NativeEnv {
    env: PopEnv,
}

#[pymethods]
impl NativeEnv {
    #[new]
    #[pyo3(signature = (
        task, n_focal, n_background, horizon, background, iid = false,
        history_depth = 4, payoff = (5.0, 3.0, 1.0, 0.0)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        task: &str,
        n_focal: usize,
        n_background: usize,
        horizon: u64,
        background: Vec<String>,
        iid: bool,
        history_depth: usize,
        payoff: (f32, f32, f32, f32),
    ) -> PyResult<Self> {
        let task = Task::parse(task)
            .ok_or_else(|| PyValueError::new_err(format!("unknown task '{task}'")))?;
        let types = background
            .iter()
            .map(|s| {
                Background::parse(s)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown background type '{s}'")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let composition = if iid {
            Composition::Iid(types)
        } else {
            Composition::Fixed(types)
        };
        let (temptation, reward, punishment, sucker) = payoff;
        let cfg = EnvConfig {
            task,
            n_focal,
            n_background,
            horizon,
            composition,
            payoff: Payoff {
                temptation,
                reward,
                punishment,
                sucker,
            },
            history_depth,
        };
        let env = PopEnv::new(cfg).map_err(PyValueError::new_err)?;
        Ok(Self { env })
    }

    /// Observation length per focal agent.
    #[getter]
    fn obs_dim(&self) -> usize {
        self.env.config().obs_dim()
    }

    /// Number of discrete actions per focal agent.
    #[getter]
    fn n_actions(&self) -> usize {
        self.env.config().n_actions()
    }

    /// Action names, in index order.
    #[getter]
    fn action_names(&self) -> Vec<&'static str> {
        match self.env.config().task {
            Task::Wellbeing => ACTIVITIES.to_vec(),
            Task::Reciprocity => IPD_ACTIONS.to_vec(),
        }
    }

    /// Ticks completed in the current episode.
    #[getter]
    fn tick(&self) -> u64 {
        self.env.tick()
    }

    fn reset(&mut self, py: Python<'_>, seed: u64) -> PyResult<(Obs, Py<PyDict>)> {
        let (obs, info) = self.env.reset(seed).map_err(PyRuntimeError::new_err)?;
        Ok((obs, info_to_dict(py, &info)?))
    }

    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(Obs, Vec<f32>, bool, Py<PyDict>)> {
        let r = self.env.step(&actions).map_err(PyValueError::new_err)?;
        Ok((r.obs, r.rewards, r.done, info_to_dict(py, &r.info)?))
    }

    /// The action index the simulator's own need-driven heuristic would pick
    /// for each focal agent now (Wellbeing only, else `None`).
    fn sim_heuristic_actions(&self) -> Option<Vec<usize>> {
        self.env.sim_heuristic_actions()
    }

    /// Privileged: the type of each focal agent's next partner.
    fn partner_types(&self) -> Vec<Option<&'static str>> {
        self.env.partner_types()
    }

    /// Privileged: the type of every background agent, by background index.
    fn background_types(&self) -> Vec<&'static str> {
        self.env.background_types()
    }
}

fn city_from(d: &Bound<'_, PyDict>) -> PyResult<CityConfig> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("city config needs '{k}'")))
    };
    Ok(CityConfig {
        cols: get("cols")?.extract()?,
        rows: get("rows")?.extract()?,
        block: get("block")?.extract()?,
        arterial_every: get("arterial_every")?.extract()?,
        arterial_ticks: get("arterial_ticks")?.extract()?,
        street_ticks: get("street_ticks")?.extract()?,
        drop_streets: get("drop_streets")?.extract()?,
    })
}

fn map_to_dict(py: Python<'_>, m: &MapView) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("segments", m.segments.clone())?;
    d.set_item("nodes", m.nodes.clone())?;
    d.set_item("district", m.district.clone())?;
    d.set_item("hubs", m.hubs.clone())?;
    d.set_item("size", m.size)?;
    Ok(d.unbind())
}

fn spatial_info(py: Python<'_>, info: &SpatialInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tick", info.tick)?;
    d.set_item("applied_action", info.applied_action.clone())?;
    d.set_item("recorded_partner", info.recorded_partner.clone())?;
    d.set_item("partner_action", info.partner_action.clone())?;
    d.set_item("next_partner", info.next_partner.clone())?;
    d.set_item("node", info.node.clone())?;
    d.set_item("district", info.district.clone())?;
    d.set_item("population_coop_rate", info.population_coop_rate)?;
    d.set_item("paired_fraction", info.paired_fraction)?;
    d.set_item("background_mean_need", info.background_mean_need)?;
    Ok(d.unbind())
}

/// Spatial reciprocity: `n_focal` agents on a seeded road graph, meeting
/// scripted partners by proximity. Actions are `2 * move + ipd`.
#[pyclass(module = "popgen_gym._native", unsendable)]
struct NativeSpatialEnv {
    env: SpatialEnv,
}

#[pymethods]
impl NativeSpatialEnv {
    #[new]
    #[pyo3(signature = (
        city, n_focal, n_background, horizon, profiles, move_prob = 0.5,
        radius_blocks = 1.0, payoff = (5.0, 3.0, 1.0, 0.0)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        city: &Bound<'_, PyDict>,
        n_focal: usize,
        n_background: usize,
        horizon: u64,
        profiles: Vec<Vec<(String, f32)>>,
        move_prob: f32,
        radius_blocks: f32,
        payoff: (f32, f32, f32, f32),
    ) -> PyResult<Self> {
        let profiles = profiles
            .into_iter()
            .map(|p| {
                p.into_iter()
                    .map(|(name, w)| {
                        Background::parse(&name)
                            .map(|b| (b, w))
                            .ok_or_else(|| PyValueError::new_err(format!("unknown type '{name}'")))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (temptation, reward, punishment, sucker) = payoff;
        let cfg = SpatialConfig {
            city: city_from(city)?,
            n_focal,
            n_background,
            horizon,
            profiles,
            move_prob,
            radius_blocks,
            payoff: Payoff {
                temptation,
                reward,
                punishment,
                sucker,
            },
        };
        Ok(Self {
            env: SpatialEnv::new(cfg).map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        popgen_env::spatial::SPATIAL_OBS_DIM
    }

    #[getter]
    fn n_actions(&self) -> usize {
        self.env.config().n_actions()
    }

    #[getter]
    fn tick(&self) -> u64 {
        self.env.tick()
    }

    fn reset(&mut self, py: Python<'_>, seed: u64) -> PyResult<(Obs, Py<PyDict>)> {
        let (obs, info) = self.env.reset(seed).map_err(PyRuntimeError::new_err)?;
        Ok((obs, spatial_info(py, &info)?))
    }

    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(Obs, Vec<f32>, bool, Py<PyDict>)> {
        let r = self.env.step(&actions).map_err(PyValueError::new_err)?;
        Ok((r.obs, r.rewards, r.done, spatial_info(py, &r.info)?))
    }

    /// Privileged: each focal agent's next partner type.
    fn partner_types(&self) -> Vec<Option<&'static str>> {
        self.env.partner_types()
    }

    /// Privileged: every background agent's type.
    fn background_types(&self) -> Vec<&'static str> {
        self.env.background_types()
    }

    /// Privileged: background types homed in each district.
    fn district_types(&self) -> Vec<Vec<&'static str>> {
        self.env.district_types()
    }

    /// Privileged: the profile index assigned to each district.
    fn district_profiles(&self) -> Vec<usize> {
        self.env.district_profiles()
    }

    /// Every agent's position (focal first).
    fn positions(&self) -> Vec<(f32, f32)> {
        self.env.positions()
    }

    /// The map, for rendering.
    fn map(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        self.env.map().map(|m| map_to_dict(py, &m)).transpose()
    }
}

fn commute_info(py: Python<'_>, info: &CommuteInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tick", info.tick)?;
    d.set_item("step_ticks", info.step_ticks)?;
    d.set_item("applied_action", info.applied_action.clone())?;
    d.set_item("action_mask", info.action_mask.clone())?;
    d.set_item("node", info.node)?;
    d.set_item("destination", info.destination)?;
    d.set_item("deadline", info.deadline)?;
    d.set_item("arrived", info.arrived)?;
    d.set_item("crowding", info.crowding)?;
    d.set_item("background_on_road", info.background_on_road)?;
    d.set_item("free_flow_ticks", info.free_flow_ticks)?;
    d.set_item("background_mean_need", info.background_mean_need)?;
    Ok(d.unbind())
}

/// Commute: one focal agent crossing a congested seeded city.
#[pyclass(module = "popgen_gym._native", unsendable)]
struct NativeCommuteEnv {
    env: CommuteEnv,
}

#[pymethods]
impl NativeCommuteEnv {
    #[new]
    #[pyo3(signature = (city, n_background, horizon, params))]
    fn new(
        city: &Bound<'_, PyDict>,
        n_background: usize,
        horizon: u64,
        params: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
            params
                .get_item(k)?
                .ok_or_else(|| PyValueError::new_err(format!("commute params need '{k}'")))
        };
        let cfg = CommuteConfig {
            city: city_from(city)?,
            n_background,
            horizon,
            arterial_capacity: get("arterial_capacity")?.extract()?,
            street_capacity: get("street_capacity")?.extract()?,
            alpha: get("alpha")?.extract()?,
            cbd_radius: get("cbd_radius")?.extract()?,
            depart_mean: get("depart_mean")?.extract()?,
            depart_sd: get("depart_sd")?.extract()?,
            warmup: get("warmup")?.extract()?,
            deadline_factor: get("deadline_factor")?.extract()?,
            min_trip_ticks: get("min_trip_ticks")?.extract()?,
            time_cost: get("time_cost")?.extract()?,
            crowd_cost: get("crowd_cost")?.extract()?,
            arrival_bonus: get("arrival_bonus")?.extract()?,
            late_cost: get("late_cost")?.extract()?,
        };
        Ok(Self {
            env: CommuteEnv::new(cfg).map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        popgen_env::commute::COMMUTE_OBS_DIM
    }

    #[getter]
    fn n_actions(&self) -> usize {
        COMMUTE_ACTIONS.len()
    }

    #[getter]
    fn tick(&self) -> u64 {
        self.env.tick()
    }

    fn reset(&mut self, py: Python<'_>, seed: u64) -> PyResult<(Vec<f32>, Py<PyDict>)> {
        let (obs, info) = self.env.reset(seed).map_err(PyRuntimeError::new_err)?;
        Ok((obs, commute_info(py, &info)?))
    }

    fn step(
        &mut self,
        py: Python<'_>,
        action: usize,
    ) -> PyResult<(Vec<f32>, f32, bool, Py<PyDict>)> {
        let r = self.env.step(action).map_err(PyValueError::new_err)?;
        Ok((r.obs, r.reward, r.done, commute_info(py, &r.info)?))
    }

    /// Privileged: the optimal action now (exact DP on the known loads).
    fn oracle_action(&mut self) -> Option<usize> {
        self.env.oracle_action()
    }

    /// Privileged: the optimal return from the current state.
    fn oracle_value(&mut self) -> Option<f32> {
        self.env.oracle_value()
    }

    /// Every agent's position at tick `t` (focal first).
    fn positions_at(&self, t: u64) -> Vec<(f32, f32)> {
        self.env.positions_at(t)
    }

    /// `(from, to, load, capacity)` of every directed segment at tick `t`.
    fn loads_at(&self, t: u64) -> Vec<(usize, usize, u16, f32)> {
        self.env.loads_at(t)
    }

    /// `(home, destination, deadline)`.
    fn trip(&self) -> Option<(usize, usize, u64)> {
        self.env.trip()
    }

    /// The map, for rendering.
    fn map(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        self.env.map().map(|m| map_to_dict(py, &m)).transpose()
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEnv>()?;
    m.add_class::<NativeSpatialEnv>()?;
    m.add_class::<NativeCommuteEnv>()?;
    m.add("COMMUTE_ACTIONS", COMMUTE_ACTIONS.to_vec())?;
    m.add("ACTIVITIES", ACTIVITIES.to_vec())?;
    m.add("IPD_ACTIONS", IPD_ACTIONS.to_vec())?;
    Ok(())
}
