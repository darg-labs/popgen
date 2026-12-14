"""Named tasks and their versioned Gymnasium IDs.

Each task is a dict of :class:`popgen_gym._native.NativeEnv` constructor
arguments. A task's version is bumped whenever a change would alter
trajectories for a fixed (seed, action sequence): task parameters, observation
or reward definitions, or simulator dynamics.
"""

from __future__ import annotations

import gymnasium as gym

ENV_VERSION = 0

#: The three background policies of the iterated prisoner's dilemma that are
#: implemented by the PopGen runtime, plus the fixed scripted actions.
IPD_TYPES = ("grim_trigger", "wsls", "always_defect", "always_cooperate")

TASKS: dict[str, dict] = {
    # Easy. One focal agent chooses its activity every tick among 63 heuristic
    # background agents; reward = mean of its five need levels after the tick.
    "Wellbeing": dict(
        task="wellbeing",
        n_focal=1,
        n_background=63,
        background=["heuristic"],
        iid=True,
        horizon=300,
    ),
    # Medium. Iterated prisoner's dilemma in a population of 8: the focal agent
    # and a fixed mix of 7 scripted partners (2 grim-trigger, 2 win-stay-lose-
    # shift, 2 always-defect, 1 always-cooperate) in a seed-shuffled order.
    # About 28 meetings with each partner over 200 ticks.
    "Reciprocity": dict(
        task="reciprocity",
        n_focal=1,
        n_background=7,
        background=[
            "grim_trigger", "grim_trigger", "wsls", "wsls",
            "always_defect", "always_defect", "always_cooperate",
        ],
        iid=False,
        horizon=200,
        history_depth=4,
    ),
    # Hard. Same game in a population of 32 whose 31 background agents' types
    # are drawn i.i.d. uniformly per episode, so the mix is unknown and every
    # partner is met only about 10 times in 300 ticks.
    "ReciprocityCrowd": dict(
        task="reciprocity",
        n_focal=1,
        n_background=31,
        background=list(IPD_TYPES),
        iid=True,
        horizon=300,
        history_depth=4,
    ),
}

#: Difficulty tier of each task (by design; see docs/baselines.md for measured gaps).
DIFFICULTY = {"Wellbeing": "easy", "Reciprocity": "medium", "ReciprocityCrowd": "hard"}


def env_id(name: str, version: int = ENV_VERSION) -> str:
    """Gymnasium ID for a task name, e.g. ``Popgen/Reciprocity-v0``."""
    return f"Popgen/{name}-v{version}"


ENV_IDS: tuple[str, ...] = tuple(env_id(name) for name in TASKS)


def task_kwargs(name: str) -> dict:
    """A copy of the registered constructor arguments of a task."""
    kw = dict(TASKS[name])
    kw["background"] = list(kw["background"])
    return kw


def register_envs() -> None:
    """Register every task under its versioned ID (idempotent)."""
    for name in TASKS:
        eid = env_id(name)
        if eid not in gym.registry:
            gym.register(
                id=eid,
                entry_point="popgen_gym.env:PopgenEnv",
                kwargs=task_kwargs(name),
            )
