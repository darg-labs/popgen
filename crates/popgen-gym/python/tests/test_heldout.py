"""Held-out generator settings: registered, different, and sealed-seed only.

This file and test_sealed_seeds.py are the only tests allowed to name the
held-out settings. Here they run on dev seeds through ``allow_unsealed=True``,
which nothing else may pass, so the Gymnasium checker and the determinism
check cover them without touching a sealed seed.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from popgen_gym import ENV_IDS, TASKS, seeds
from popgen_gym.heldout import HELDOUT_IDS, HELDOUT_OF, HELDOUT_TASKS, make_heldout


def test_heldout_ids_are_registered_and_separate():
    assert set(HELDOUT_IDS).isdisjoint(ENV_IDS)
    for eid in HELDOUT_IDS:
        assert eid in gym.registry
    assert set(HELDOUT_OF) == set(HELDOUT_TASKS)


@pytest.mark.parametrize("name", list(HELDOUT_TASKS))
def test_heldout_settings_differ_from_the_standard_task(name):
    held, std = HELDOUT_TASKS[name], TASKS[HELDOUT_OF[name]]
    assert held["task"] == std["task"]
    assert held["n_background"] != std["n_background"]
    if "city" in held:
        assert (held["city"]["cols"], held["city"]["rows"]) != (std["city"]["cols"], std["city"]["rows"])
        assert held["city"]["drop_streets"] > 0 == std["city"]["drop_streets"]
    if "profiles" in held:
        assert not any(p in std["profiles"] for p in held["profiles"])
    if "background" in held:
        assert sorted(held["background"]) != sorted(std["background"])


@pytest.mark.parametrize("eid", HELDOUT_IDS)
def test_heldout_resets_only_on_sealed_seeds(eid):
    env = gym.make(eid)
    for seed in (seeds.dev_seeds(1)[0], seeds.selection_seeds(1)[0], None):
        with pytest.raises(seeds.SealedSeedOnly):
            env.reset(seed=seed)


@pytest.mark.parametrize("eid", HELDOUT_IDS)
def test_check_env_on_heldout(eid):
    env = gym.make(eid, allow_unsealed=True)
    check_env(env.unwrapped, skip_render_check=True)


def _rollout(env, seed):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out, done = [obs.tobytes()], False
    while not done:
        obs, r, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        out.append(obs.tobytes() + np.float32(r).tobytes())
        done = term or trunc
    return out


@pytest.mark.parametrize("name", list(HELDOUT_TASKS))
def test_heldout_replays_exactly(name):
    a = _rollout(make_heldout(name, allow_unsealed=True), 5)
    assert a == _rollout(make_heldout(name, allow_unsealed=True), 5)
    assert a != _rollout(make_heldout(name, allow_unsealed=True), 6)


def test_parallel_heldout_resets_only_on_sealed_seeds():
    pytest.importorskip("pettingzoo")
    from popgen_gym.heldout import spatial_reciprocity_heldout_parallel_v0

    env = spatial_reciprocity_heldout_parallel_v0()
    for seed in (seeds.dev_seeds(1)[0], seeds.selection_seeds(1)[0], None):
        with pytest.raises(seeds.SealedSeedOnly):
            env.reset(seed=seed)


def test_parallel_heldout_api_and_replay():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    from popgen_gym.heldout import HELDOUT_PARALLEL_OF, spatial_reciprocity_heldout_parallel_v0
    from popgen_gym.parallel import spatial_reciprocity_parallel_v0

    assert set(HELDOUT_PARALLEL_OF.values()) == {"spatial_reciprocity_parallel_v0"}
    parallel_api_test(spatial_reciprocity_heldout_parallel_v0(horizon=60, allow_unsealed=True), num_cycles=100)

    def rollout(env, seed):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        out = [b"".join(o.tobytes() for o in obs.values())]
        while env.agents:
            obs, rew, _, _, _ = env.step({a: int(rng.integers(10)) for a in env.possible_agents})
            out.append(b"".join(o.tobytes() for o in obs.values()) + np.float32(sum(rew.values())).tobytes())
        return out

    def make():
        return spatial_reciprocity_heldout_parallel_v0(horizon=80, allow_unsealed=True)

    a = rollout(make(), 5)
    assert a == rollout(make(), 5)
    assert a != rollout(make(), 6)
    std = spatial_reciprocity_parallel_v0(horizon=80)
    assert make().native.obs_dim == std.native.obs_dim
    assert len(make().district_types()) == len(std.district_types()) == 4
