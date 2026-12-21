"""Gymnasium contract, reward and determinism tests for the Popgen/* IDs."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import popgen_gym
from popgen_gym import ENV_IDS, TASKS, make_env
from popgen_gym.policies import policies_for, run_episode

PAYOFF = {(True, True): 3.0, (True, False): 0.0, (False, True): 5.0, (False, False): 1.0}


def rollout(env, seed, action_seed=0):
    rng = np.random.default_rng(action_seed)
    obs, info = env.reset(seed=seed)
    traj = [obs.tobytes()]
    rewards, done = [], False
    while not done:
        obs, r, term, trunc, info = env.step(int(rng.integers(env.action_space.n)))
        traj.append(obs.tobytes())
        rewards.append(r)
        done = term or trunc
    return traj, rewards, info


def test_ids_are_registered():
    assert set(ENV_IDS) == {f"Popgen/{name}-v0" for name in TASKS}
    for eid in ENV_IDS:
        assert eid in gym.registry


@pytest.mark.parametrize("eid", ENV_IDS)
def test_check_env(eid):
    env = gym.make(eid)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("eid", ENV_IDS)
def test_same_seed_and_actions_reproduce_exactly(eid):
    a = rollout(gym.make(eid), 11)
    b = rollout(gym.make(eid), 11)  # a separate instance: no shared state
    assert a[0] == b[0] and a[1] == b[1]
    c = rollout(gym.make(eid), 12)
    assert a[0] != c[0]


@pytest.mark.parametrize("eid", ENV_IDS)
def test_episode_length_is_the_horizon(eid):
    env = gym.make(eid)
    traj, rewards, info = rollout(env, 3)
    if env.unwrapped.task == "commute":
        # One step is one decision and lasts as long as the move; the episode
        # ends on arrival or once the tick limit has passed.
        assert info["arrived"] or info["tick"] >= env.unwrapped.horizon
        assert info["tick"] < env.unwrapped.horizon + 8 * 4 + 1
    else:
        assert len(rewards) == env.unwrapped.horizon == info["tick"]


def test_unseeded_resets_follow_the_last_explicit_seed():
    env = make_env("Reciprocity")
    env.reset(seed=5)
    first = [env.reset()[1]["episode_seed"] for _ in range(3)]
    env.reset(seed=5)
    second = [env.reset()[1]["episode_seed"] for _ in range(3)]
    assert first == second


@pytest.mark.parametrize("name", ["Reciprocity", "ReciprocityCrowd"])
def test_reciprocity_reward_is_the_payoff_of_the_recorded_interaction(name):
    env = make_env(name)
    obs, info = env.reset(seed=4)
    rng = np.random.default_rng(1)
    for _ in range(80):
        expected_partner = info["next_partner_slot"]
        a = int(rng.integers(2))
        obs, r, term, trunc, info = env.step(a)
        assert info["partner_slot"] == expected_partner
        assert info["applied_action"] == ("cooperate", "defect")[a]
        theirs = info["partner_action"] == "cooperate"
        assert r == PAYOFF[(a == 0, theirs)]


def test_wellbeing_reward_is_the_mean_need_in_the_observation():
    env = make_env("Wellbeing")
    obs, _ = env.reset(seed=2)
    for a in [0, 1, 2, 3, 4] * 4:
        obs, r, *_ , info = env.step(a)
        assert r == pytest.approx(float(obs[:5].mean()), abs=1e-6)
        assert r == pytest.approx(info["focal_mean_need"], abs=1e-6)
        assert info["applied_action"] == popgen_gym.ACTIVITIES[a]


def test_background_mix_is_fixed_for_reciprocity_and_seeded_for_crowd():
    env = make_env("Reciprocity")
    env.reset(seed=1)
    assert sorted(env.background_types()) == sorted(TASKS["Reciprocity"]["background"])
    crowd = make_env("ReciprocityCrowd")
    crowd.reset(seed=1)
    m1 = crowd.background_types()
    crowd.reset(seed=1)
    assert crowd.background_types() == m1
    crowd.reset(seed=2)
    assert crowd.background_types() != m1


def test_invalid_action_raises():
    env = make_env("Reciprocity")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(2)


@pytest.mark.parametrize("name", list(TASKS))
def test_every_reference_policy_runs(name):
    env = make_env(name, horizon=20)
    for pname, policy in policies_for(TASKS[name]["task"]).items():
        out = run_episode(env, policy, seed=7)
        if TASKS[name]["task"] == "commute":
            assert out["info"]["arrived"] or out["info"]["tick"] >= 20, pname
        else:
            assert out["steps"] == 20, pname
