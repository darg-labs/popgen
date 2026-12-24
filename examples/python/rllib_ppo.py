"""Register PopGen environments with RLlib and train PPO, single- or multi-agent.

RLlib (Ray) finds environments by name through ``ray.tune.register_env``. This
script registers two names and trains RLlib's PPO on the new API stack, on CPU,
with no remote workers (``num_env_runners=0``):

- ``popgen``: any single-agent ``Popgen/*-v0`` ID, chosen through
  ``env_config`` (default ``Popgen/Commute-v0``);
- ``popgen_spatial_parallel``: the PettingZoo ``spatial_reciprocity_parallel_v0``
  wrapped in RLlib's ``ParallelPettingZooEnv``, with one PPO policy shared by
  all learners (parameter sharing, like ``train_spatial_ippo.py``).

Observations are flat ``Box`` vectors and every action is valid, so RLlib's
default PPO module is used as is. The environment's own reward is used, with
no shaping. Every episode resets to a development seed
(``popgen_gym.seeds.dev_seeds``, 0-999), never a sealed one.

This is plumbing: a short run checks that the environments train end to end
under RLlib. It is not a tuned or measured baseline; the measured learned
baselines (Stable-Baselines3 PPO) are in ``docs/baselines.md``.

    pip install -r examples/python/requirements-rl.txt
    pip install ./crates/popgen-gym
    python examples/python/rllib_ppo.py --iterations 20
    python examples/python/rllib_ppo.py --multiagent --iterations 20

``--smoke`` runs two small iterations and exits non-zero unless the losses and
episode returns are finite (CI runs it, single- and multi-agent).
"""

from __future__ import annotations

import argparse
import json
import math

import gymnasium as gym
import numpy as np

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.seeds import DEV, check_not_sealed, dev_seeds

SINGLE = "popgen"
PARALLEL = "popgen_spatial_parallel"
DEFAULT_ENV_ID = "Popgen/Commute-v0"
SHARED_POLICY = "shared"


def _dev_seed_pool() -> list[int]:
    return check_not_sealed(dev_seeds(len(DEV)), "training")


class DevSeeds(gym.Wrapper):
    """Reset every episode to a development seed drawn from ``rng`` (never a sealed one)."""

    def __init__(self, env: gym.Env, rng_seed):
        super().__init__(env)
        self.pool = _dev_seed_pool()
        self.rng = np.random.default_rng(rng_seed)

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=int(self.rng.choice(self.pool)), options=options)


def _rng_seed(env_config) -> list[int]:
    return [int(env_config.get("seed", 0)), int(getattr(env_config, "worker_index", 0))]


def single_env_creator(env_config: dict) -> gym.Env:
    """``register_env`` creator for ``popgen``. ``env_config``: ``env_id``, ``seed``."""
    return DevSeeds(gym.make(env_config.get("env_id", DEFAULT_ENV_ID)), _rng_seed(env_config))


def parallel_env_creator(env_config: dict):
    """``register_env`` creator for ``popgen_spatial_parallel``.
    ``env_config``: ``n_learners`` (default 4), ``horizon`` (default 300), ``seed``."""
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

    from popgen_gym.parallel import spatial_reciprocity_parallel_v0

    par = spatial_reciprocity_parallel_v0(
        n_learners=int(env_config.get("n_learners", 4)), horizon=int(env_config.get("horizon", 300))
    )
    pool, rng = _dev_seed_pool(), np.random.default_rng(_rng_seed(env_config))
    inner_reset = par.reset

    def reset(seed=None, options=None):  # every game on a development seed
        return inner_reset(seed=int(rng.choice(pool)), options=options)

    par.reset = reset
    return ParallelPettingZooEnv(par)


def build_config(multiagent: bool, env_id: str, seed: int, batch: int, horizon: int):
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
    from ray.tune.registry import register_env

    register_env(SINGLE, single_env_creator)
    register_env(PARALLEL, parallel_env_creator)
    config = PPOConfig()
    if multiagent:
        config = config.environment(PARALLEL, env_config={"seed": seed, "horizon": horizon}).multi_agent(
            policies={SHARED_POLICY},
            policy_mapping_fn=lambda agent_id, episode, **kw: SHARED_POLICY,
        )
    else:
        config = config.environment(SINGLE, env_config={"env_id": env_id, "seed": seed})
    return (
        config.env_runners(num_env_runners=0, num_envs_per_env_runner=1)
        .learners(num_learners=0)
        .training(
            train_batch_size_per_learner=batch,
            minibatch_size=max(32, batch // 4),
            num_epochs=4,
            lr=3e-4,
            gamma=0.99,
        )
        .rl_module(model_config=DefaultModelConfig(fcnet_hiddens=[64, 64], fcnet_activation="tanh"))
        .debugging(seed=seed)
    )


def summarise(result: dict, module_id: str) -> dict:
    from ray.rllib.utils.metrics import (
        ENV_RUNNER_RESULTS,
        EPISODE_RETURN_MEAN,
        LEARNER_RESULTS,
        NUM_ENV_STEPS_SAMPLED_LIFETIME,
        NUM_EPISODES_LIFETIME,
    )

    env = result.get(ENV_RUNNER_RESULTS, {})
    learner = result.get(LEARNER_RESULTS, {}).get(module_id, {})
    return {
        "iteration": result.get("training_iteration"),
        "env_steps": env.get(NUM_ENV_STEPS_SAMPLED_LIFETIME),
        "episodes": env.get(NUM_EPISODES_LIFETIME),
        "episode_return_mean": env.get(EPISODE_RETURN_MEAN),
        "total_loss": learner.get("total_loss"),
        "policy_loss": learner.get("policy_loss"),
        "vf_loss": learner.get("vf_loss"),
        "entropy": learner.get("entropy"),
    }


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default=DEFAULT_ENV_ID, help="single-agent ID (ignored with --multiagent)")
    p.add_argument("--multiagent", action="store_true",
                   help="train the PettingZoo spatial_reciprocity_parallel_v0 with a shared policy")
    p.add_argument("--horizon", type=int, default=300, help="ticks per multi-agent game")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--batch", type=int, default=2000, help="env steps per training iteration")
    p.add_argument("--smoke", action="store_true",
                   help="2 iterations of 256 steps (multi-agent: 60-tick games); fail unless metrics are finite")
    args = p.parse_args(argv)
    if args.smoke:
        args.iterations, args.batch = 2, 256
        if args.multiagent:
            args.horizon = 60

    from ray.rllib.core import DEFAULT_MODULE_ID

    import ray

    module_id = SHARED_POLICY if args.multiagent else DEFAULT_MODULE_ID
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    algo = build_config(args.multiagent, args.env_id, args.seed, args.batch, args.horizon).build_algo()
    rows = []
    try:
        for _ in range(args.iterations):
            row = summarise(algo.train(), module_id)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        algo.stop()
        ray.shutdown()

    if args.smoke:
        last = rows[-1]
        for key in ("total_loss", "policy_loss", "vf_loss", "entropy", "episode_return_mean"):
            assert last[key] is not None and math.isfinite(float(last[key])), f"{key} not finite: {last}"
        assert last["episodes"] and last["episodes"] > 0, f"no episode finished: {last}"
    return rows


if __name__ == "__main__":
    main()
