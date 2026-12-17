# Baselines

Reference results for the `Popgen/*-v0` environments: a random policy,
non-learned heuristics and, for the reciprocity tasks, a privileged reference
that knows each partner's type. Every number on this page comes from
[`crates/popgen-gym/results/`](../crates/popgen-gym/results).
That directory holds the raw per-episode CSV (`baselines_v0.csv`) and the
generated summary (`baselines_v0.md`), with paired tests for every policy.
The task definitions are in [`environment.md`](environment.md).

## Summary

Episode return, mean ± 95% CI over 30 seeds (1000–1029):

| ID | tier | random | sim's own heuristic | best non-privileged heuristic | privileged oracle | ceiling |
|---|---|---|---|---|---|---|
| `Popgen/Wellbeing-v0` | easy | 186.2 ± 7.0 | 225.6 ± 4.0 | 243.1 ± 7.5 (`most_urgent`) | — | 300 |
| `Popgen/Reciprocity-v0` | medium | 319.9 ± 7.7 | — | 484.5 ± 4.4 (`tit_for_tat`) | 546.4 ± 5.4 | — |
| `Popgen/ReciprocityCrowd-v0` | hard | 679.7 ± 25.1 | — | 826.5 ± 30.5 (`always_defect`) | 906.8 ± 26.2 | — |

- **Every task separates random from the best heuristic**, on 30 of 30 seeds
  in each case. The paired differences are +56.9 ± 4.4, +164.7 ± 8.0 and
  +146.8 ± 13.9.
- **Wellbeing: the simulator's own decision rule is beaten by a simpler one.**
  `sim_heuristic` restores the most urgent need but walks once every need is
  above 0.7. `most_urgent` drops that threshold and gains +17.5 ± 4.0. A
  one-step-lookahead `greedy` scores −9.6 ± 3.5 below `most_urgent`: it chases
  the large immediate gains (eating, talking) and lets slow needs decay. No
  upper bound was computed. The return ceiling is 300 (mean need ≤ 1), and
  holding every need at 1.0 is sustainable in steady state: by the decay and
  effect constants it takes 25% `sleep`, 16% `talk` and 30% `work`. Headroom
  over `most_urgent` is therefore at most 56.9, and its true size is unknown.
- **Reciprocity: tit-for-tat is the best heuristic, and the privileged oracle
  leads it by +61.9 ± 3.3 (30/30 seeds).** Almost all of that gap is
  exploiting the always-cooperate partner (145.0 vs 87.0). Probing to find that
  partner (`prober`) does worse than not probing (−69.6 ± 7.4 vs tit-for-tat).
  A probe triggers grim-trigger, which then defects for its 64-interaction
  memory window: `prober` earns 48.0 from grim partners, where tit-for-tat
  earns 171.6.
- **ReciprocityCrowd: always-defect is the best non-privileged heuristic, so
  compare learners against it, not against random.** With a uniform random mix
  of the four types and only about 10 meetings per partner, unconditional
  defection beats every reciprocating heuristic:
  - It exploits always-cooperate (354.3 vs 212.6).
  - It matches or beats cooperation against WSLS, whose 64-entry history
    window often forgets the last meeting (270.2 vs 253.5).
  - It loses only against grim-trigger (126.1 vs 206.4).

  The oracle's +80.3 ± 12.7 over always-defect comes from cooperating with
  grim-trigger partners. A learner that only reaches always-defect has learned
  nothing partner-specific. `always_cooperate` is statistically
  indistinguishable from random here (−7.2 ± 18.6, p = 0.44).
- **The oracle is a reference, not an upper bound.** It plays a fixed reply to
  each type: cooperate with grim-trigger, defect against the rest. Sequence-
  dependent play could exceed it, for example re-exploiting a grim-trigger
  partner once it has forgotten.

## Method

- **Environments.** The registered IDs with their registered parameters
  ([`tasks.py`](../crates/popgen-gym/python/popgen_gym/tasks.py)).
- **Policies** ([`policies.py`](../crates/popgen-gym/python/popgen_gym/policies.py)).
  Every policy is a function of the observation only, except `oracle`
  (privileged partner type) and `sim_heuristic`. `sim_heuristic` calls the
  simulator's own `NeedState::heuristic_action` on the focal agent's needs,
  which are also in the observation.
  - Wellbeing:
    - `random`: uniform over the 5 actions.
    - `sim_heuristic`: the simulator's rule.
    - `most_urgent`: restore the lowest need.
    - `greedy`: maximise next tick's mean need under the documented decay and
      effect constants.
  - Reciprocity:
    - `random`: uniform.
    - `always_cooperate` and `always_defect`.
    - `tit_for_tat`: cooperate on first meeting, then copy the partner's last
      action toward me.
    - `wsls`: Pavlov.
    - `prober`: tit-for-tat that defects once at the third meeting with a
      partner who has always cooperated, then exploits it if it does not
      retaliate.
    - `oracle` (privileged): see above.
- **Seeds.** 1000–1029, the sealed benchmark split ([seed splits](environment.md#seed-splits)), so n = 30 episodes per cell. Every policy sees the same
  worlds. `random` draws actions from `numpy.random.default_rng(seed)`.
- **Statistics.** Mean ± 95% confidence interval, Student t with n − 1 degrees
  of freedom. Comparisons are paired t-tests on per-seed returns, using
  [`stats.py`](../crates/popgen-gym/python/popgen_gym/stats.py), which needs
  no SciPy.
- **Per-type returns.** The return a policy collected from each partner type
  (privileged analysis columns in the CSV). In `ReciprocityCrowd` the number
  of partners of each type differs by seed, and the counts are in the CSV.
- **Code version.** Generated from commit `e56bb19`, the environment and
  policies as committed, built with `pip install ./crates/popgen-gym` in a
  fresh venv (Python 3.12, Linux x86-64). A second build of the same code
  (`maturin develop`) gave a byte-identical CSV. The script and results
  were later moved from `crates/popgen-gym/python/` to `crates/popgen-gym/`
  without changes to the code. On 2026-12-17 the run was repeated at
  `f23f2aa` (Rust 1.100, Python 3.12) on a 12th Gen Intel Core i9-12950HX:
  the CSV was byte-identical, and only the header of `baselines_v0.md`
  changed, now recording the commit, OS, CPU and worker count.
- **Reproduce.** The run is deterministic. It took 1.7 s wall-clock on 4
  processes on that machine (an earlier note said about 20 s; timings depend
  on the machine and its load).

```bash
pip install ./crates/popgen-gym
python crates/popgen-gym/benchmark.py --seeds 30 --jobs 4
```

## What is not here

- **No learned policies.** No PPO or other RL results exist yet for these
  tasks.
- **No baselines for the PettingZoo factories**
  (`reciprocity_parallel_v0`, `wellbeing_parallel_v0`). They are covered by
  the API and determinism tests only.
- **No LLM-agent results.** PopGen's LLM tiers are not part of these
  environments.
