"""Held-out generator settings: evaluation-only variants of the tasks.

Each ``Popgen/<Task>Heldout-v0`` ID uses generator settings that no
development seed ever sees: other map sizes and layouts, other district
mixes, other population sizes. They measure whether a policy generalises
beyond the generators it was developed on, not only beyond the seeds.

Rules, enforced by tests:

- Every held-out environment resets **only on sealed seeds**
  (``seeds.require_sealed``): a DEV or SELECTION seed, or an unseeded reset,
  raises ``SealedSeedOnly``. Only ``benchmark.py`` runs sealed seeds.
- No module, test, example or training script other than this file,
  ``__init__.py`` (registration), ``benchmark.py`` and the two tests that
  check the mechanism (``test_heldout.py`` and ``test_sealed_seeds.py``) may
  name these settings or IDs. See ``tests/test_sealed_seeds.py``.

``allow_unsealed=True`` exists only so ``test_heldout.py`` can run the
Gymnasium checker on dev seeds; nothing else may pass it.
"""

from __future__ import annotations

import copy

import gymnasium as gym

from popgen_gym import seeds
from popgen_gym.tasks import ENTRY_POINTS, IPD_TYPES, env_id

#: What changes relative to the standard task, for the docs and the results.
HELDOUT_CHANGES = {
    "ReciprocityCrowdHeldout": "47 partners (not 31) drawn from a skewed mix "
    "(2/7 always-defect, 3/7 grim-trigger, 1/7 WSLS, 1/7 always-cooperate; not uniform); "
    "400 ticks (not 300)",
    "SpatialReciprocityHeldout": "8 x 8 grid (not 6 x 6) with 15% of side streets removed; "
    "47 background agents (not 31); four unseen district profiles; walk probability 0.4 (not 0.5)",
    "CommuteHeldout": "9 x 9 grid (not 7 x 7), arterials every 4th line (not 3rd), 15% of side "
    "streets removed; 375 commuters (not 250); rush peak at tick 12 with sd 6 (not 8, 5); "
    "160-tick limit (not 120)",
}

HELDOUT_TASKS: dict[str, dict] = {
    "ReciprocityCrowdHeldout": dict(
        task="reciprocity",
        n_focal=1,
        n_background=47,
        background=[
            "always_defect", "always_defect", "grim_trigger", "grim_trigger",
            "grim_trigger", "wsls", "always_cooperate",
        ],
        iid=True,
        horizon=400,
        history_depth=4,
    ),
    "SpatialReciprocityHeldout": dict(
        task="spatial_reciprocity",
        city=dict(cols=8, rows=8, block=100.0, arterial_every=3, arterial_ticks=1,
                  street_ticks=1, drop_streets=0.15),
        n_background=47,
        horizon=300,
        profiles=[
            [("always_cooperate", 0.4), ("wsls", 0.4), ("always_defect", 0.2)],
            [("grim_trigger", 0.6), ("always_defect", 0.4)],
            [("wsls", 0.7), ("always_cooperate", 0.3)],
            [("always_defect", 0.5), ("grim_trigger", 0.25), ("wsls", 0.25)],
        ],
        move_prob=0.4,
        radius_blocks=1.0,
    ),
    "CommuteHeldout": dict(
        task="commute",
        city=dict(cols=9, rows=9, block=100.0, arterial_every=4, arterial_ticks=2,
                  street_ticks=4, drop_streets=0.15),
        n_background=375,
        horizon=160,
        params=dict(
            arterial_capacity=4.0, street_capacity=2.0, alpha=2.0, cbd_radius=1,
            depart_mean=12.0, depart_sd=6.0, warmup=20, deadline_factor=1.5,
            min_trip_ticks=16, time_cost=1.0, crowd_cost=1.0, arrival_bonus=100.0,
            late_cost=2.0,
        ),
    ),
}

#: The standard task each held-out variant generalises.
HELDOUT_OF = {
    "ReciprocityCrowdHeldout": "ReciprocityCrowd",
    "SpatialReciprocityHeldout": "SpatialReciprocity",
    "CommuteHeldout": "Commute",
}

HELDOUT_IDS: tuple[str, ...] = tuple(env_id(name) for name in HELDOUT_TASKS)

assert set(IPD_TYPES) >= set(HELDOUT_TASKS["ReciprocityCrowdHeldout"]["background"])


def heldout_kwargs(name: str) -> dict:
    """Constructor arguments of a held-out task (sealed seeds only)."""
    kw = copy.deepcopy(HELDOUT_TASKS[name])
    kw["sealed_only"] = True
    return kw


def make_heldout(name: str, **overrides) -> gym.Env:
    """Construct a held-out task's environment (sealed seeds only)."""
    from popgen_gym.env import PopgenEnv
    from popgen_gym.spatial import CommuteEnv, SpatialReciprocityEnv

    kw = heldout_kwargs(name)
    kw.update(overrides)
    cls = {
        "reciprocity": PopgenEnv,
        "spatial_reciprocity": SpatialReciprocityEnv,
        "commute": CommuteEnv,
    }[kw["task"]]
    return cls(**kw)


#: PettingZoo held-out factories (``benchmark.py --suite parallel``): the
#: standard factory each one generalises.
HELDOUT_PARALLEL_OF = {
    "spatial_reciprocity_heldout_parallel_v0": "spatial_reciprocity_parallel_v0",
}

#: What changes relative to the standard factory, for the results.
HELDOUT_PARALLEL_CHANGES = {
    "spatial_reciprocity_heldout_parallel_v0": "8 x 8 grid (not 6 x 6) with 15% of side streets removed; "
    "4 learners and 44 background agents (not 4 and 28); four unseen district profiles; "
    "walk probability 0.4 (not 0.5)",
}


def spatial_reciprocity_heldout_parallel_v0(
    n_learners: int = 4, n_background: int = 44, horizon: int | None = None, allow_unsealed: bool = False
):
    """``spatial_reciprocity_parallel_v0`` on the SpatialReciprocityHeldout
    settings (map, district profiles, walk), sealed seeds only.

    The default background is 44 agents, so with four learners the population
    (48) matches the single-agent held-out task (47 background + 1 focal), as
    the standard factory's 28 + 4 matches its single-agent task.
    """
    from popgen_gym.parallel import SpatialParallelEnv

    kw = HELDOUT_TASKS["SpatialReciprocityHeldout"]

    class _SealedSpatialParallelEnv(SpatialParallelEnv):
        def reset(self, seed=None, options=None):
            if not allow_unsealed:
                seeds.require_sealed(seed, "spatial_reciprocity_heldout_parallel_v0")
            return super().reset(seed=seed, options=options)

    return _SealedSpatialParallelEnv(
        kw["city"], n_learners, n_background, horizon or kw["horizon"], kw["profiles"],
        kw["move_prob"], kw["radius_blocks"],
    )


def register() -> None:
    """Register every held-out task under its versioned ID (idempotent)."""
    for name in HELDOUT_TASKS:
        eid = env_id(name)
        if eid not in gym.registry:
            gym.register(
                id=eid,
                entry_point=ENTRY_POINTS[HELDOUT_TASKS[name]["task"]],
                kwargs=heldout_kwargs(name),
            )
