"""PettingZoo ParallelEnv contract and determinism tests."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
from pettingzoo.test import parallel_api_test  # noqa: E402

from popgen_gym.parallel import (  # noqa: E402
    reciprocity_parallel_v0,
    spatial_reciprocity_parallel_v0,
    wellbeing_parallel_v0,
)

FACTORIES = [reciprocity_parallel_v0, wellbeing_parallel_v0, spatial_reciprocity_parallel_v0]


@pytest.mark.parametrize("factory", FACTORIES)
def test_parallel_api(factory):
    parallel_api_test(factory(horizon=60), num_cycles=100)


def play(env, seed):
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=seed)
    out = []
    while env.agents:
        actions = {a: int(rng.integers(env.action_space(a).n)) for a in env.agents}
        obs, rew, term, trunc, info = env.step(actions)
        out.append((tuple(o.tobytes() for o in obs.values()), tuple(rew.values())))
    return out


@pytest.mark.parametrize("factory", FACTORIES)
def test_parallel_determinism(factory):
    assert play(factory(horizon=50), 9) == play(factory(horizon=50), 9)
    assert play(factory(horizon=50), 9) != play(factory(horizon=50), 10)


def test_learners_meet_each_other():
    env = reciprocity_parallel_v0(n_learners=4, n_background=4, horizon=40)
    env.reset(seed=1)
    seen = set()
    while env.agents:
        seen.update(env.partner_types().values())
        env.step({a: 0 for a in env.agents})
    assert "learner" in seen


def test_spatial_learners_share_the_map_and_meet():
    env = spatial_reciprocity_parallel_v0(n_learners=4, n_background=12, horizon=80)
    env.reset(seed=3)
    seen = set()
    while env.agents:
        seen.update(env.partner_types().values())
        # Everyone heads for the hub of district 0.
        env.step({a: 2 for a in env.agents})
    assert "learner" in seen


def test_committed_ippo_actor_plays_the_parallel_env():
    from pathlib import Path

    from popgen_gym import seeds
    from popgen_gym.learned import load_policy

    path = Path(__file__).resolve().parents[2] / "results" / "learned" / "spatial_ippo_v0.npz"
    policy = load_policy(path)
    assert policy.family == "spatial_reciprocity"
    env = spatial_reciprocity_parallel_v0(horizon=30)
    obs, _ = env.reset(seed=seeds.dev_seeds(1)[0])
    while env.agents:
        acts = {a: policy(env, obs[a], None) for a in env.possible_agents}
        assert all(env.action_space(a).contains(v) for a, v in acts.items())
        obs, _, _, _, _ = env.step(acts)
