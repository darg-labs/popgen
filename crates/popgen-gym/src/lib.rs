//! PyO3 bindings for [`popgen_env`]: the native core of the `popgen_gym`
//! Python package. The Gymnasium and PettingZoo wrappers live in
//! `python/popgen_gym`.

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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEnv>()?;
    m.add("ACTIVITIES", ACTIVITIES.to_vec())?;
    m.add("IPD_ACTIONS", IPD_ACTIONS.to_vec())?;
    Ok(())
}
