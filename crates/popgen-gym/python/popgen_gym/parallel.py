"""PettingZoo ``ParallelEnv``: several learner agents in one PopGen population.

Every learner acts on every tick, simultaneously. In ``reciprocity`` learners
are paired with each other as well as with the scripted background, so
learner-versus-learner play is part of the game. In ``wellbeing`` the learners
do not interact (the simulator's heuristic tier has no agent-to-agent
coupling), so it is a set of independent problems sharing a clock.

In ``spatial_reciprocity`` the learners share the road graph with the
scripted background: each chooses where to go as well as whether to
cooperate, they compete for the same districts and meet each other when
close.

Factories follow PettingZoo's versioned-module naming:
:func:`reciprocity_parallel_v0`, :func:`wellbeing_parallel_v0` and
:func:`spatial_reciprocity_parallel_v0`.
"""

from __future__ import annotations

import functools

import numpy as np
from gymnasium import spaces

try:
    from pettingzoo import ParallelEnv
except ImportError as exc:  # pragma: no cover
    raise ImportError("popgen_gym.parallel needs PettingZoo: pip install 'popgen-gym[multiagent]'") from exc

from popgen_gym._native import NativeEnv, NativeSpatialEnv
from popgen_gym.env import _info
from popgen_gym.spatial import _spatial_info
from popgen_gym.tasks import IPD_TYPES, SPATIAL_PROFILES, TASKS


class PopgenParallelEnv(ParallelEnv):
    """``n_learners`` externally controlled agents in a seeded background population."""

    metadata = {"render_modes": [], "name": "popgen_v0", "is_parallelizable": True}

    def __init__(
        self,
        task: str,
        n_learners: int,
        n_background: int,
        horizon: int,
        background: list[str],
        iid: bool = False,
        history_depth: int = 4,
        payoff: tuple[float, float, float, float] = (5.0, 3.0, 1.0, 0.0),
    ):
        self.native = NativeEnv(
            task, n_learners, n_background, horizon, list(background), iid, history_depth,
            tuple(payoff),
        )
        self.task = task
        self.horizon = horizon
        self.possible_agents = [f"learner_{i}" for i in range(n_learners)]
        self.agents: list[str] = []
        self._obs_space = spaces.Box(0.0, 1.0, shape=(self.native.obs_dim,), dtype=np.float32)
        self._act_space = spaces.Discrete(self.native.n_actions)
        self._rng = np.random.default_rng()
        self.episode_seed: int | None = None

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self._obs_space

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self._act_space

    def _pack(self, obs, raw):
        n = self._act_space.n
        observations = {a: np.asarray(obs[i], dtype=np.float32) for i, a in enumerate(self.possible_agents)}
        infos = {a: _info(raw, i, self.episode_seed, n) for i, a in enumerate(self.possible_agents)}
        return observations, infos

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.episode_seed = int(seed)
        else:
            self.episode_seed = int(self._rng.integers(0, 2**63 - 1))
        self.agents = list(self.possible_agents)
        obs, raw = self.native.reset(self.episode_seed)
        return self._pack(obs, raw)

    def step(self, actions: dict):
        if not self.agents:
            raise RuntimeError("episode is over; call reset()")
        acts = []
        for a in self.possible_agents:
            if a not in actions:
                raise ValueError(f"missing action for {a}")
            act = actions[a]
            if not self._act_space.contains(act):
                raise ValueError(f"invalid action {act!r} for {a}")
            acts.append(int(act))
        obs, rewards, done, raw = self.native.step(acts)
        observations, infos = self._pack(obs, raw)
        rew = {a: float(rewards[i]) for i, a in enumerate(self.possible_agents)}
        terminations = {a: bool(done) for a in self.possible_agents}
        truncations = {a: False for a in self.possible_agents}
        if done:
            self.agents = []
        return observations, rew, terminations, truncations, infos

    def partner_types(self) -> dict:
        """Privileged: each learner's next partner type (``"learner"`` for another learner)."""
        return dict(zip(self.possible_agents, self.native.partner_types()))

    def render(self):
        return None

    def close(self):
        pass


def reciprocity_parallel_v0(
    n_learners: int = 4,
    n_background: int = 12,
    horizon: int = 200,
    background: list[str] | None = None,
    iid: bool = False,
    history_depth: int = 4,
) -> PopgenParallelEnv:
    """Iterated prisoner's dilemma with ``n_learners`` learners.

    Default background: 3 each of grim-trigger, WSLS, always-defect and
    always-cooperate (12 agents), so the default population is 16.
    """
    if background is None:
        background = [t for t in IPD_TYPES for _ in range(n_background // len(IPD_TYPES))]
        background += list(IPD_TYPES[: n_background - len(background)])
    return PopgenParallelEnv(
        "reciprocity", n_learners, n_background, horizon, background, iid, history_depth
    )


def wellbeing_parallel_v0(
    n_learners: int = 4, n_background: int = 60, horizon: int = 300
) -> PopgenParallelEnv:
    """Need maintenance for ``n_learners`` independent focal agents."""
    return PopgenParallelEnv("wellbeing", n_learners, n_background, horizon, ["heuristic"], True)


class SpatialParallelEnv(PopgenParallelEnv):
    """``n_learners`` learners on the SpatialReciprocity road graph."""

    metadata = {"render_modes": [], "name": "popgen_spatial_v0", "is_parallelizable": True}

    def __init__(
        self,
        city: dict,
        n_learners: int,
        n_background: int,
        horizon: int,
        profiles: list,
        move_prob: float = 0.5,
        radius_blocks: float = 1.0,
        payoff: tuple[float, float, float, float] = (5.0, 3.0, 1.0, 0.0),
    ):
        self.native = NativeSpatialEnv(
            dict(city), n_learners, n_background, horizon, [list(map(tuple, p)) for p in profiles],
            move_prob, radius_blocks, tuple(payoff),
        )
        self.task = "spatial_reciprocity"
        self.horizon = horizon
        self.possible_agents = [f"learner_{i}" for i in range(n_learners)]
        self.agents = []
        self._obs_space = spaces.Box(0.0, 1.0, shape=(self.native.obs_dim,), dtype=np.float32)
        self._act_space = spaces.Discrete(self.native.n_actions)
        self._rng = np.random.default_rng()
        self.episode_seed = None

    def _pack(self, obs, raw):
        n = self._act_space.n
        observations = {a: np.asarray(obs[i], dtype=np.float32) for i, a in enumerate(self.possible_agents)}
        infos = {a: _spatial_info(raw, i, self.episode_seed, n) for i, a in enumerate(self.possible_agents)}
        return observations, infos

    def district_types(self) -> list[list[str]]:
        """Privileged: background types homed in each district."""
        return [list(t) for t in self.native.district_types()]


def spatial_reciprocity_parallel_v0(
    n_learners: int = 4, n_background: int = 28, horizon: int = 300
) -> SpatialParallelEnv:
    """SpatialReciprocity with ``n_learners`` learners.

    The map, district profiles and walk are those of
    ``Popgen/SpatialReciprocity-v0``; the default background is 28 agents, so
    the default population (32) matches the single-agent task.
    """
    kw = TASKS["SpatialReciprocity"]
    return SpatialParallelEnv(
        kw["city"], n_learners, n_background, horizon, SPATIAL_PROFILES,
        kw["move_prob"], kw["radius_blocks"],
    )
