"""Named tasks and their versioned Gymnasium IDs.

Each task is a dict of :class:`popgen_gym._native.NativeEnv` constructor
arguments. A task's version is bumped whenever a change would alter
trajectories for a fixed (seed, action sequence): task parameters, observation
or reward definitions, or simulator dynamics.
"""

from __future__ import annotations

import copy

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

#: The original three tasks; their committed results are baselines_v0.*.
CORE_TASKS = ("Wellbeing", "Reciprocity", "ReciprocityCrowd")

#: District profiles of SpatialReciprocity: background types and sampling
#: weights. Each episode assigns the four profiles to the four districts in a
#: seeded order.
SPATIAL_PROFILES = [
    [("always_cooperate", 0.6), ("grim_trigger", 0.4)],                # friendly
    [("wsls", 0.5), ("grim_trigger", 0.5)],                            # reciprocal
    [("always_cooperate", 1.0), ("wsls", 1.0), ("always_defect", 1.0),
     ("grim_trigger", 1.0)],                                           # mixed
    [("always_defect", 0.7), ("wsls", 0.3)],                           # hostile
]

TASKS.update({
    # Spatial, hard. The prisoner's dilemma on a 6 x 6 road grid with four
    # districts. Partners are whoever is within one block (greedy nearest
    # matching); 31 background agents random-walk inside their home district,
    # and their types come from the district's profile. The focal agent
    # chooses where to go (stay, or one hop toward a district hub) and
    # whether to cooperate. 300 ticks.
    "SpatialReciprocity": dict(
        task="spatial_reciprocity",
        city=dict(cols=6, rows=6, block=100.0, arterial_every=3, arterial_ticks=1,
                  street_ticks=1, drop_streets=0.0),
        n_background=31,
        horizon=300,
        profiles=SPATIAL_PROFILES,
        move_prob=0.5,
        radius_blocks=1.0,
    ),
    # Spatial, medium. Cross a 7 x 7 grid (arterials every third row and
    # column) from a home outside the centre to a destination in it, while
    # 250 background commuters head for the centre around a rush-hour peak
    # and congest the roads. Reward: -1 per tick, -1 per tick per unit of
    # load / capacity on the focal agent's road, +100 on arrival by the
    # deadline (1.5 x the free-flow trip), 2 less per tick late. At most 120
    # ticks.
    "Commute": dict(
        task="commute",
        city=dict(cols=7, rows=7, block=100.0, arterial_every=3, arterial_ticks=2,
                  street_ticks=4, drop_streets=0.0),
        n_background=250,
        horizon=120,
        params=dict(
            arterial_capacity=4.0, street_capacity=2.0, alpha=2.0, cbd_radius=1,
            depart_mean=8.0, depart_sd=5.0, warmup=20, deadline_factor=1.5,
            min_trip_ticks=16, time_cost=1.0, crowd_cost=1.0, arrival_bonus=100.0,
            late_cost=2.0,
        ),
    ),
})

#: Tasks in which location matters; results in baselines_spatial_v0.*.
SPATIAL_TASKS = ("SpatialReciprocity", "Commute")

#: Difficulty tier of each task (by design; see docs/baselines.md for measured gaps).
DIFFICULTY = {
    "Wellbeing": "easy", "Reciprocity": "medium", "ReciprocityCrowd": "hard",
    "SpatialReciprocity": "hard", "Commute": "medium",
}

#: Gymnasium entry point of each task family.
ENTRY_POINTS = {
    "wellbeing": "popgen_gym.env:PopgenEnv",
    "reciprocity": "popgen_gym.env:PopgenEnv",
    "spatial_reciprocity": "popgen_gym.spatial:SpatialReciprocityEnv",
    "commute": "popgen_gym.spatial:CommuteEnv",
}


def env_id(name: str, version: int = ENV_VERSION) -> str:
    """Gymnasium ID for a task name, e.g. ``Popgen/Reciprocity-v0``."""
    return f"Popgen/{name}-v{version}"


ENV_IDS: tuple[str, ...] = tuple(env_id(name) for name in TASKS)


def task_kwargs(name: str) -> dict:
    """A copy of the registered constructor arguments of a task."""
    return copy.deepcopy(TASKS[name])


def register_envs() -> None:
    """Register every task under its versioned ID (idempotent)."""
    for name in TASKS:
        eid = env_id(name)
        if eid not in gym.registry:
            gym.register(
                id=eid,
                entry_point=ENTRY_POINTS[TASKS[name]["task"]],
                kwargs=task_kwargs(name),
            )
