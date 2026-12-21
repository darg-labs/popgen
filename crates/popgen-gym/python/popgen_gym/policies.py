"""Reference policies for the benchmark: random, non-learned heuristics and one
privileged reference.

Every policy is a callable ``policy(env, obs, rng) -> action``. Except where
marked *privileged*, a policy uses only the observation (and, for
``sim_heuristic``, the simulator's own decision rule applied to the focal
agent's state, which is also in the observation). Policies are stateless: all
the history they use is in the observation.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Policy = Callable[[object, np.ndarray, np.random.Generator], int]

# -- Wellbeing -----------------------------------------------------------------

EAT, SLEEP, TALK, WORK, WALK = range(5)

#: Per-tick need decay (popgen_core::cognitive::NeedDecayFactors::default):
#: physiological, safety, social, esteem, financial.
NEED_DECAY = np.array([0.01, 0.005, 0.008, 0.003, 0.002], dtype=np.float32)

#: Need increments of each activity (AgentActor::execute_activity), by action index.
ACTIVITY_EFFECT = np.array(
    [
        [0.10, 0.00, 0.00, 0.00, 0.00],  # eat
        [0.05, 0.02, 0.00, 0.00, 0.00],  # sleep
        [0.00, 0.00, 0.05, 0.00, 0.00],  # talk
        [0.00, 0.00, 0.00, 0.01, 0.02],  # work
        [0.00, 0.00, 0.00, 0.00, 0.00],  # walk
    ],
    dtype=np.float32,
)

#: Activity that restores each need (as in NeedState::heuristic_action).
_RESTORES = [EAT, SLEEP, TALK, WORK, WORK]


def wb_random(env, obs, rng) -> int:
    return int(rng.integers(5))


def wb_sim_heuristic(env, obs, rng) -> int:
    """The simulator's own rule: restore the most urgent need, or walk if all > 0.7."""
    return env.unwrapped.sim_heuristic_action()


def wb_most_urgent(env, obs, rng) -> int:
    """Always restore the lowest need (the simulator's rule without the 0.7 'walk' threshold)."""
    return _RESTORES[int(np.argmin(obs[:5]))]


def wb_greedy(env, obs, rng) -> int:
    """One-step lookahead on the simulator's need dynamics: maximise next tick's mean need."""
    after_decay = np.maximum(obs[:5] - NEED_DECAY, 0.0)
    nxt = np.minimum(after_decay[None, :] + ACTIVITY_EFFECT, 1.0)
    return int(np.argmax(nxt.sum(axis=1)))


# -- Reciprocity -----------------------------------------------------------------

C, D = 0, 1


def _history(obs: np.ndarray, k: int = 4) -> list[tuple[bool, bool]]:
    """Past (I cooperated, partner cooperated) with the current partner, newest first."""
    out = []
    for j in range(k):
        present, me, them = obs[3 * j : 3 * j + 3]
        if present < 0.5:
            break
        out.append((me > 0.5, them > 0.5))
    return out


def _rates(obs: np.ndarray, k: int = 4):
    base = 3 * k
    first = obs[base] > 0.5
    partner_coop = float(obs[base + 2])
    my_coop = float(obs[base + 3])
    meetings = int(round(float(obs[base + 1]) * 10))  # capped at 10
    return first, meetings, partner_coop, my_coop


def ipd_random(env, obs, rng) -> int:
    return int(rng.integers(2))


def ipd_always_cooperate(env, obs, rng) -> int:
    return C


def ipd_always_defect(env, obs, rng) -> int:
    return D


def ipd_tit_for_tat(env, obs, rng) -> int:
    """Cooperate on first meeting, then copy the partner's last action toward me."""
    h = _history(obs)
    if not h:
        return C
    return C if h[0][1] else D


def ipd_wsls(env, obs, rng) -> int:
    """Win-stay, lose-shift (Pavlov): repeat my last action if the partner cooperated."""
    h = _history(obs)
    if not h:
        return C
    me, them = h[0]
    me_next = me if them else not me
    return C if me_next else D


def ipd_prober(env, obs, rng) -> int:
    """Tit-for-tat that probes once to find and exploit unconditional cooperators.

    - First two meetings: cooperate.
    - Partner has never defected and I have never defected: defect once (probe).
    - Partner has never defected but I have: it did not retaliate, so it is an
      unconditional cooperator (or this is the meeting right after the probe,
      where defecting is the better reply either way): defect.
    - Partner always defected: defect.
    - Otherwise reconcile: after mutual defection cooperate, after being
      suckered defect, else cooperate.
    """
    h = _history(obs)
    first, meetings, partner_coop, my_coop = _rates(obs)
    if first:
        return C
    partner_never_defected = partner_coop >= 1.0 - 1e-6
    i_never_defected = my_coop >= 1.0 - 1e-6
    if partner_never_defected:
        if i_never_defected:
            return D if meetings >= 2 else C
        return D
    if partner_coop <= 1e-6:
        return D
    me, them = h[0]
    if not me and not them:
        return C
    if me and not them:
        return D
    return C


_ORACLE = {
    "grim_trigger": C,
    "wsls": D,
    "always_defect": D,
    "always_cooperate": D,
}


def ipd_oracle(env, obs, rng) -> int:
    """*Privileged* reference: knows the partner's scripted type.

    Cooperates with grim-trigger and defects against every other type. Against
    WSLS, always-defect earns a T, P, T, P... cycle (3 per meeting on average,
    like mutual cooperation) plus a T whenever WSLS's 64-entry history window
    has dropped its last meeting with the focal agent, so defecting is at least
    as good as cooperating. This is the best fixed reply per type among the
    policies measured in docs/baselines.md, not a proven optimum.
    """
    ptype = env.unwrapped.privileged_partner_type()
    if ptype in _ORACLE:
        return _ORACLE[ptype]
    return ipd_tit_for_tat(env, obs, rng)


# -- SpatialReciprocity -----------------------------------------------------------
#
# Observation layout (docs/environment.md): 0-15 the upcoming partner block, as
# in Reciprocity; 16 paired; 17-18 position; 19-22 current district one-hot;
# 23-30 per district (mean payoff / T, meetings / 20); 31 local density;
# 32 elapsed fraction. action = 2 * move + ipd; move 0 stay, 1 + d to hub d.

N_DISTRICTS = 4
_DISTRICT_CENTRE = np.array([(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)])
#: Meetings per district before the district-aware heuristic commits.
EXPLORE_MEETINGS = 6


def _district(obs: np.ndarray) -> int:
    return int(np.argmax(obs[19:23]))


def _district_stats(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    block = obs[23:31].reshape(N_DISTRICTS, 2)
    return block[:, 0], np.rint(block[:, 1] * 20).astype(int)


def _paired_reply(reply, env, obs, rng) -> int:
    """An IPD reply to the upcoming partner; cooperate (no effect) if nobody is in reach."""
    return reply(env, obs, rng) if obs[16] > 0.5 else C


def sp_random(env, obs, rng) -> int:
    return int(rng.integers(2 * (1 + N_DISTRICTS)))


def sp_stay_tft(env, obs, rng) -> int:
    """Nearest heuristic: stay in the district you start in, play tit-for-tat."""
    return 2 * (1 + _district(obs)) + _paired_reply(ipd_tit_for_tat, env, obs, rng)


def sp_district_aware(env, obs, rng) -> int:
    """Explore, then commit: meet ``EXPLORE_MEETINGS`` partners in every
    district (nearest unexplored first), then go to the district with the best
    mean payoff so far. Plays the prober (tit-for-tat that exploits
    unconditional cooperators) throughout."""
    ipd = _paired_reply(ipd_prober, env, obs, rng)
    here = _district(obs)
    mean, meetings = _district_stats(obs)
    todo = [d for d in range(N_DISTRICTS) if meetings[d] < EXPLORE_MEETINGS]
    if todo:
        if here in todo:
            target = here
        else:
            pos = obs[17:19]
            target = min(todo, key=lambda d: (float(np.abs(_DISTRICT_CENTRE[d] - pos).sum()), d))
    else:
        target = int(np.argmax(mean))
    return 2 * (1 + target) + ipd


#: Expected payoff per meeting of the oracle's reply to each type.
_TYPE_VALUE = {"always_cooperate": 5.0, "grim_trigger": 3.0, "wsls": 3.0, "always_defect": 1.0}


def sp_oracle(env, obs, rng) -> int:
    """*Privileged* reference: knows every agent's type. Heads for the district
    whose residents are worth most to the per-type best reply, and plays that
    reply (cooperate with grim-trigger, defect against the rest)."""
    u = env.unwrapped
    types = u.district_types()
    value = [np.mean([_TYPE_VALUE[t] for t in ts]) if ts else 0.0 for ts in types]
    target = int(np.argmax(value))
    ptype = u.privileged_partner_type()
    ipd = _ORACLE.get(ptype, _paired_reply(ipd_tit_for_tat, env, obs, rng)) if ptype else C
    return 2 * (1 + target) + ipd


# -- Commute ------------------------------------------------------------------------
#
# Observation (docs/environment.md): for each direction d (north, east, south,
# west) 7 values at 7*d: exists, arterial, free-flow ticks / 16, load / cap / 4,
# congested ticks / 32, free-flow ticks-to-go from the neighbour / 128, live
# ticks-to-go from the neighbour / 128. Then 28-35: destination offset (2),
# elapsed, time to deadline, late flag, free-flow and live ticks-to-go from
# here, network load.

WAIT = 0


def _dirs(obs: np.ndarray) -> list[int]:
    return [d for d in range(4) if obs[7 * d] > 0.5]


def cm_random(env, obs, rng) -> int:
    """Uniform over wait and the roads that exist."""
    return int(rng.choice([WAIT] + [d + 1 for d in _dirs(obs)]))


def cm_shortest_path(env, obs, rng) -> int:
    """Follow the free-flow fastest route (static navigation)."""
    cost = {d: round(obs[7 * d + 2] * 16) + round(obs[7 * d + 5] * 128) for d in _dirs(obs)}
    return 1 + min(cost, key=lambda d: (cost[d], d))


def cm_congestion_aware(env, obs, rng) -> int:
    """Re-plan at every intersection on the *current* congestion (live
    navigation): minimise congested time of the next road plus the live
    ticks-to-go from its end."""
    cost = {d: round(obs[7 * d + 4] * 32) + round(obs[7 * d + 6] * 128) for d in _dirs(obs)}
    return 1 + min(cost, key=lambda d: (cost[d], d))


def cm_oracle(env, obs, rng) -> int:
    """*Privileged*: the exactly optimal policy (dynamic programme over
    intersection and tick on the background's loads)."""
    return env.unwrapped.oracle_action()


WELLBEING_POLICIES: dict[str, Policy] = {
    "random": wb_random,
    "sim_heuristic": wb_sim_heuristic,
    "most_urgent": wb_most_urgent,
    "greedy": wb_greedy,
}

RECIPROCITY_POLICIES: dict[str, Policy] = {
    "random": ipd_random,
    "always_cooperate": ipd_always_cooperate,
    "always_defect": ipd_always_defect,
    "tit_for_tat": ipd_tit_for_tat,
    "wsls": ipd_wsls,
    "prober": ipd_prober,
    "oracle": ipd_oracle,
}

SPATIAL_POLICIES: dict[str, Policy] = {
    "random": sp_random,
    "stay_tft": sp_stay_tft,
    "district_aware": sp_district_aware,
    "oracle": sp_oracle,
}

COMMUTE_POLICIES: dict[str, Policy] = {
    "random": cm_random,
    "shortest_path": cm_shortest_path,
    "congestion_aware": cm_congestion_aware,
    "oracle": cm_oracle,
}

#: Policies that read privileged state; reported as references, not baselines.
PRIVILEGED = {"oracle"}

_BY_FAMILY = {
    "wellbeing": WELLBEING_POLICIES,
    "reciprocity": RECIPROCITY_POLICIES,
    "spatial_reciprocity": SPATIAL_POLICIES,
    "commute": COMMUTE_POLICIES,
}


def policies_for(task: str) -> dict[str, Policy]:
    """Policies applicable to a task family (``"wellbeing"``, ``"reciprocity"``,
    ``"spatial_reciprocity"`` or ``"commute"``)."""
    return _BY_FAMILY[task]


def run_episode(env, policy: Policy, seed: int) -> dict:
    """Run one episode; return its return, length and final info."""
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    coop = 0
    while not done:
        a = policy(env, obs, rng)
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        coop += int(a == C)
        done = term or trunc
    return {"return": total, "steps": steps, "coop_rate": coop / steps, "info": info}
