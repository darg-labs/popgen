"""Spatial tasks: reward provenance, the commute oracle, and byte-for-byte replay."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from popgen_gym import make_env
from popgen_gym.policies import COMMUTE_POLICIES, SPATIAL_POLICIES, run_episode
from popgen_gym.seeds import dev_seeds
from popgen_gym.tasks import SPATIAL_PROFILES

PAYOFF = {(True, True): 3.0, (True, False): 0.0, (False, True): 5.0, (False, False): 1.0}


def test_spatial_reward_is_the_payoff_recorded_with_the_predicted_partner():
    env = make_env("SpatialReciprocity")
    obs, info = env.reset(seed=4)
    rng = np.random.default_rng(0)
    paired = 0
    for _ in range(150):
        predicted = info["next_partner_slot"]
        a = int(rng.integers(env.action_space.n))
        assert (obs[16] > 0.5) == (predicted is not None)
        obs, r, *_, info = env.step(a)
        assert info["partner_slot"] == predicted
        if predicted is None:
            assert r == 0.0
        else:
            paired += 1
            theirs = info["partner_action"] == "cooperate"
            assert r == PAYOFF[(a % 2 == 0, theirs)]
    assert paired > 100


def test_spatial_districts_follow_their_profiles():
    env = make_env("SpatialReciprocity")
    env.reset(seed=2)
    profiles = env.district_profiles()
    assert sorted(profiles) == [0, 1, 2, 3]
    for d, types in enumerate(env.district_types()):
        allowed = {t for t, _ in SPATIAL_PROFILES[profiles[d]]}
        assert types and set(types) <= allowed


def test_heading_for_a_hub_changes_district():
    env = make_env("SpatialReciprocity")
    obs, info = env.reset(seed=6)
    target = (info["district"] + 3) % 4
    for _ in range(12):
        obs, *_, info = env.step(2 * (1 + target))
    assert info["district"] == target
    assert obs[19 + target] == 1.0


@pytest.mark.parametrize("seed", dev_seeds(4))
def test_commute_oracle_is_optimal_and_attains_its_value(seed):
    env = make_env("Commute")
    env.reset(seed=seed)
    value = env.oracle_value()
    rets = {name: run_episode(make_env("Commute"), pol, seed)["return"] for name, pol in COMMUTE_POLICIES.items()}
    assert rets["oracle"] == pytest.approx(value, abs=1e-3)
    assert all(rets["oracle"] >= r - 1e-3 for r in rets.values())


def test_commute_reward_decomposes_into_time_crowding_and_arrival():
    env = make_env("Commute")
    obs, info = env.reset(seed=8)
    p = env.params
    total, crowd, done = 0.0, 0.0, False
    while not done:
        obs, r, done, _, info = env.step(env.oracle_action())
        total += r
        crowd += info["crowding"]
    late = max(0, info["tick"] - info["deadline"])
    bonus = max(0.0, p["arrival_bonus"] - p["late_cost"] * late) if info["arrived"] else 0.0
    expected = -p["time_cost"] * info["tick"] - p["crowd_cost"] * crowd + bonus
    assert total == pytest.approx(expected, abs=1e-3)


def test_commute_mask_marks_roads_and_invalid_moves_wait():
    env = make_env("Commute")
    obs, info = env.reset(seed=1)
    for d in range(4):
        assert info["action_mask"][d + 1] == (obs[7 * d] > 0.5)
    bad = [a for a in range(1, 5) if info["action_mask"][a] == 0]
    if bad:
        _, _, _, _, info2 = env.step(bad[0])
        assert info2["applied_action"] == "wait" and info2["step_ticks"] == 1


_REPLAY = """
import hashlib, numpy as np
from popgen_gym import make_env
from popgen_gym.policies import {policies}
h = hashlib.sha256()
for seed in (3, 5):
    env = make_env({name!r})
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    done = False
    h.update(obs.tobytes())
    while not done:
        a = list({policies}.values())[{index}](env, obs, rng)
        obs, r, done, _, info = env.step(a)
        h.update(obs.tobytes()); h.update(np.float32(r).tobytes()); h.update(repr(sorted(
            (k, v) for k, v in info.items() if k != "action_mask")).encode())
print(h.hexdigest())
"""


@pytest.mark.parametrize("name,policies,index", [
    ("SpatialReciprocity", "SPATIAL_POLICIES", 0),
    ("SpatialReciprocity", "SPATIAL_POLICIES", 2),
    ("Commute", "COMMUTE_POLICIES", 0),
    ("Commute", "COMMUTE_POLICIES", 2),
])
def test_replay_is_byte_identical_across_processes(name, policies, index):
    code = _REPLAY.format(name=name, policies=policies, index=index)
    digests = {subprocess.check_output([sys.executable, "-c", code], text=True).strip() for _ in range(2)}
    assert len(digests) == 1


def test_spatial_policies_cover_the_documented_set():
    assert set(SPATIAL_POLICIES) == {"random", "stay_tft", "district_aware", "oracle"}
    assert set(COMMUTE_POLICIES) == {"random", "shortest_path", "congestion_aware", "oracle"}
