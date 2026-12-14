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

#: Policies that read privileged state; reported as references, not baselines.
PRIVILEGED = {"oracle"}


def policies_for(task: str) -> dict[str, Policy]:
    """Policies applicable to a task family (``"wellbeing"`` or ``"reciprocity"``)."""
    return WELLBEING_POLICIES if task == "wellbeing" else RECIPROCITY_POLICIES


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
