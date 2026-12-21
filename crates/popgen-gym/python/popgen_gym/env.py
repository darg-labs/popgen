"""Single-focal-agent Gymnasium environment."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from popgen_gym import seeds
from popgen_gym._native import NativeEnv


def _info(raw: dict, i: int, episode_seed: int, n_actions: int) -> dict:
    """Per-agent view of the native info dict."""
    return {
        "tick": raw["tick"],
        "episode_seed": episode_seed,
        "action_mask": np.ones(n_actions, dtype=np.int8),
        "applied_action": raw["applied_action"][i],
        "partner_slot": raw["recorded_partner"][i],
        "partner_action": raw["partner_action"][i],
        "next_partner_slot": raw["next_partner"][i],
        "focal_mean_need": raw["focal_mean_need"][i],
        "background_mean_need": raw["background_mean_need"],
        "population_coop_rate": raw["population_coop_rate"],
    }


class PopgenEnv(gym.Env):
    """One focal agent inside a seeded PopGen background population.

    The constructor arguments are those of :class:`popgen_gym._native.NativeEnv`
    with ``n_focal=1``; the registered IDs (``Popgen/<Task>-v0``) fix them. See
    ``docs/environment.md`` for the observation layout, the reward and the
    determinism scope.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task: str,
        n_background: int,
        horizon: int,
        background: list[str],
        iid: bool = False,
        history_depth: int = 4,
        payoff: tuple[float, float, float, float] = (5.0, 3.0, 1.0, 0.0),
        n_focal: int = 1,
        sealed_only: bool = False,
        allow_unsealed: bool = False,
    ):
        if n_focal != 1:
            raise ValueError("PopgenEnv controls one focal agent; use popgen_gym.parallel for more")
        self.native = NativeEnv(
            task, 1, n_background, horizon, list(background), iid, history_depth, tuple(payoff)
        )
        self.task = task
        self.horizon = horizon
        # Evaluation-only variants reset on sealed seeds only (seeds.require_sealed).
        self.sealed_only = sealed_only
        self.allow_unsealed = allow_unsealed
        self.action_names: list[str] = list(self.native.action_names)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.native.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.native.n_actions)
        self.episode_seed: int | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.sealed_only and not self.allow_unsealed:
            seeds.require_sealed(seed)
        super().reset(seed=seed)
        if seed is not None:
            self.episode_seed = int(seed)
        else:
            self.episode_seed = int(self.np_random.integers(0, 2**63 - 1))
        obs, raw = self.native.reset(self.episode_seed)
        return np.asarray(obs[0], dtype=np.float32), _info(
            raw, 0, self.episode_seed, self.action_space.n
        )

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        obs, rewards, done, raw = self.native.step([int(action)])
        info = _info(raw, 0, self.episode_seed, self.action_space.n)
        # The horizon is part of the task and the elapsed fraction is in the
        # observation, so the episode end is a termination, not a truncation.
        return np.asarray(obs[0], dtype=np.float32), float(rewards[0]), bool(done), False, info

    # -- privileged / reference helpers (not part of the observation) --------

    def sim_heuristic_action(self) -> int:
        """Action the simulator's own need-driven heuristic would take (Wellbeing)."""
        acts = self.native.sim_heuristic_actions()
        if acts is None:
            raise ValueError("sim_heuristic_action is defined for the Wellbeing task only")
        return int(acts[0])

    def privileged_partner_type(self) -> str | None:
        """Type of the partner faced on the next tick (Reciprocity). Privileged."""
        return self.native.partner_types()[0]

    def background_types(self) -> list[str]:
        """Type of every background agent. Privileged."""
        return list(self.native.background_types())


def make_env(name: str, **overrides) -> gym.Env:
    """Construct a task's environment without ``gym.make`` wrappers."""
    from popgen_gym.tasks import task_kwargs

    kw = task_kwargs(name)
    kw.update(overrides)
    if kw["task"] == "spatial_reciprocity":
        from popgen_gym.spatial import SpatialReciprocityEnv

        return SpatialReciprocityEnv(**kw)
    if kw["task"] == "commute":
        from popgen_gym.spatial import CommuteEnv

        return CommuteEnv(**kw)
    return PopgenEnv(**kw)
