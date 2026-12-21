"""Gymnasium environments in which location matters.

- :class:`SpatialReciprocityEnv`: the iterated prisoner's dilemma on a seeded
  road graph. Partners are met by proximity, partner types cluster by
  district, and the action chooses where to go as well as whether to
  cooperate.
- :class:`CommuteEnv`: cross a seeded city whose background commuters congest
  the roads; the reward is time, crowding and on-time arrival.

Both are thin wrappers over the Rust cores in ``popgen-env``
(``NativeSpatialEnv``, ``NativeCommuteEnv``). Rewards come from simulator
state, never from a model. See ``docs/environment.md``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from popgen_gym import seeds
from popgen_gym._native import NativeCommuteEnv, NativeSpatialEnv

#: Movement choices of SpatialReciprocity, in order (action = 2 * move + ipd).
SPATIAL_MOVES = ("stay", "hub_0", "hub_1", "hub_2", "hub_3")


def _check_seed(seed, sealed_only: bool, allow_unsealed: bool) -> None:
    if sealed_only and not allow_unsealed:
        seeds.require_sealed(seed)


def _spatial_info(raw: dict, i: int, episode_seed: int, n_actions: int) -> dict:
    return {
        "tick": raw["tick"],
        "episode_seed": episode_seed,
        "action_mask": np.ones(n_actions, dtype=np.int8),
        "applied_action": raw["applied_action"][i],
        "partner_slot": raw["recorded_partner"][i],
        "partner_action": raw["partner_action"][i],
        "next_partner_slot": raw["next_partner"][i],
        "node": raw["node"][i],
        "district": raw["district"][i],
        "population_coop_rate": raw["population_coop_rate"],
        "paired_fraction": raw["paired_fraction"],
        "background_mean_need": raw["background_mean_need"],
    }


class SpatialReciprocityEnv(gym.Env):
    """One focal agent playing the prisoner's dilemma on a road graph.

    ``action = 2 * move + ipd`` with ``ipd`` 0 cooperate / 1 defect and
    ``move`` 0 stay or ``1 + d``: one hop along the fastest route toward the
    hub of district ``d``. The observation layout is in
    ``docs/environment.md``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task: str,
        city: dict,
        n_background: int,
        horizon: int,
        profiles: list,
        move_prob: float = 0.5,
        radius_blocks: float = 1.0,
        payoff: tuple[float, float, float, float] = (5.0, 3.0, 1.0, 0.0),
        n_focal: int = 1,
        sealed_only: bool = False,
        allow_unsealed: bool = False,
    ):
        if n_focal != 1:
            raise ValueError("SpatialReciprocityEnv controls one focal agent; use popgen_gym.parallel")
        self.native = NativeSpatialEnv(
            dict(city), 1, n_background, horizon, [list(map(tuple, p)) for p in profiles],
            move_prob, radius_blocks, tuple(payoff),
        )
        self.task = task
        self.horizon = horizon
        self.sealed_only = sealed_only
        self.allow_unsealed = allow_unsealed
        self.action_names = [f"{m}+{c}" for m in SPATIAL_MOVES for c in ("cooperate", "defect")]
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.native.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.native.n_actions)
        self.episode_seed: int | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        _check_seed(seed, self.sealed_only, self.allow_unsealed)
        super().reset(seed=seed)
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**63 - 1))
        obs, raw = self.native.reset(self.episode_seed)
        return np.asarray(obs[0], dtype=np.float32), _spatial_info(raw, 0, self.episode_seed, self.action_space.n)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        obs, rewards, done, raw = self.native.step([int(action)])
        info = _spatial_info(raw, 0, self.episode_seed, self.action_space.n)
        return np.asarray(obs[0], dtype=np.float32), float(rewards[0]), bool(done), False, info

    # -- privileged / analysis helpers (not part of the observation) --------

    def privileged_partner_type(self) -> str | None:
        """Type of the partner met on the next tick (None if nobody is in reach)."""
        return self.native.partner_types()[0]

    def background_types(self) -> list[str]:
        return list(self.native.background_types())

    def district_types(self) -> list[list[str]]:
        """Background types homed in each district."""
        return [list(t) for t in self.native.district_types()]

    def district_profiles(self) -> list[int]:
        """Profile index assigned to each district this episode."""
        return list(self.native.district_profiles())

    def positions(self) -> list[tuple[float, float]]:
        return list(self.native.positions())

    def map(self) -> dict:
        return self.native.map()


#: Actions of Commute.
COMMUTE_ACTIONS = ("wait", "north", "east", "south", "west")


class CommuteEnv(gym.Env):
    """One focal agent crossing a congested city.

    Actions: 0 wait one tick, 1-4 take the road north / east / south / west
    (an action with no road waits; ``info["action_mask"]`` marks valid ones).
    One step lasts as many ticks as the move takes. The episode ends on
    arrival or after ``horizon`` ticks.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task: str,
        city: dict,
        n_background: int,
        horizon: int,
        params: dict,
        sealed_only: bool = False,
        allow_unsealed: bool = False,
    ):
        self.native = NativeCommuteEnv(dict(city), n_background, horizon, dict(params))
        self.task = task
        self.horizon = horizon
        self.params = dict(params)
        self.sealed_only = sealed_only
        self.allow_unsealed = allow_unsealed
        self.action_names = list(COMMUTE_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.native.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.native.n_actions)
        self.episode_seed: int | None = None

    @staticmethod
    def _info(raw: dict, episode_seed: int) -> dict:
        info = dict(raw)
        info["episode_seed"] = episode_seed
        info["action_mask"] = np.array(list(raw["action_mask"]), dtype=np.int8)
        return info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        _check_seed(seed, self.sealed_only, self.allow_unsealed)
        super().reset(seed=seed)
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**63 - 1))
        obs, raw = self.native.reset(self.episode_seed)
        return np.asarray(obs, dtype=np.float32), self._info(raw, self.episode_seed)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        obs, reward, done, raw = self.native.step(int(action))
        return np.asarray(obs, dtype=np.float32), float(reward), bool(done), False, self._info(raw, self.episode_seed)

    # -- privileged / analysis helpers ---------------------------------------

    def oracle_action(self) -> int:
        """Privileged: the optimal action now (exact dynamic programme on the
        background's loads, which the focal agent cannot change)."""
        return int(self.native.oracle_action())

    def oracle_value(self) -> float:
        """Privileged: the optimal return from the current state."""
        return float(self.native.oracle_value())

    def positions_at(self, t: int) -> list[tuple[float, float]]:
        return list(self.native.positions_at(int(t)))

    def loads_at(self, t: int) -> list[tuple[int, int, int, float]]:
        return list(self.native.loads_at(int(t)))

    def trip(self) -> tuple[int, int, int]:
        return tuple(self.native.trip())

    def map(self) -> dict:
        return self.native.map()
