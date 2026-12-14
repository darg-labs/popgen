"""PopGen: focal-versus-background environments over a deterministic population simulator.

Importing this package registers the Gymnasium IDs ``Popgen/<Task>-v0``::

    import gymnasium as gym
    import popgen_gym  # noqa: F401  (registers the IDs)

    env = gym.make("Popgen/Reciprocity-v0")

Contents:

- :class:`PopgenEnv`: the single-focal-agent Gymnasium environment.
- :data:`TASKS` / :data:`ENV_IDS`: the named tasks and their IDs.
- :mod:`popgen_gym.parallel`: the PettingZoo ``ParallelEnv`` (needs ``pettingzoo``).
- :mod:`popgen_gym.policies`: random, heuristic and privileged reference policies.
"""

from importlib.metadata import PackageNotFoundError, version

from popgen_gym._native import ACTIVITIES, IPD_ACTIONS, NativeEnv
from popgen_gym.env import PopgenEnv, make_env
from popgen_gym.tasks import DIFFICULTY, ENV_IDS, TASKS, env_id, register_envs, task_kwargs

try:
    __version__ = version("popgen-gym")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

register_envs()

__all__ = [
    "ACTIVITIES",
    "DIFFICULTY",
    "ENV_IDS",
    "IPD_ACTIONS",
    "NativeEnv",
    "PopgenEnv",
    "TASKS",
    "env_id",
    "make_env",
    "register_envs",
    "task_kwargs",
]
