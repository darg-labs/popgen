"""PopGen: focal-versus-background environments over a deterministic population simulator.

Importing this package registers the Gymnasium IDs ``Popgen/<Task>-v0``::

    import gymnasium as gym
    import popgen_gym  # noqa: F401  (registers the IDs)

    env = gym.make("Popgen/Reciprocity-v0")

Contents:

- :class:`PopgenEnv`: the single-focal-agent Gymnasium environment
  (Wellbeing, Reciprocity, ReciprocityCrowd).
- :class:`SpatialReciprocityEnv`, :class:`CommuteEnv`: the spatial tasks.
- :data:`TASKS` / :data:`ENV_IDS`: the named tasks and their IDs.
- :mod:`popgen_gym.parallel`: the PettingZoo ``ParallelEnv`` (needs ``pettingzoo``).
- :mod:`popgen_gym.policies`: random, heuristic and privileged reference policies.
"""

from importlib.metadata import PackageNotFoundError, version

from popgen_gym import heldout as _heldout
from popgen_gym._native import ACTIVITIES, IPD_ACTIONS, NativeEnv
from popgen_gym.env import PopgenEnv, make_env
from popgen_gym.spatial import CommuteEnv, SpatialReciprocityEnv
from popgen_gym.tasks import (
    CORE_TASKS, DIFFICULTY, ENV_IDS, SPATIAL_TASKS, TASKS, env_id, register_envs, task_kwargs,
)

try:
    __version__ = version("popgen-gym")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

register_envs()
_heldout.register()  # evaluation-only IDs (sealed seeds only); see heldout.py

__all__ = [
    "ACTIVITIES",
    "CORE_TASKS",
    "CommuteEnv",
    "DIFFICULTY",
    "ENV_IDS",
    "IPD_ACTIONS",
    "NativeEnv",
    "PopgenEnv",
    "SPATIAL_TASKS",
    "SpatialReciprocityEnv",
    "TASKS",
    "env_id",
    "make_env",
    "register_envs",
    "task_kwargs",
]
