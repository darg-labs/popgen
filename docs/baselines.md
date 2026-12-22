# Baselines

Reference results for the `Popgen/*-v0` environments: a random policy,
non-learned heuristics, a privileged oracle and, for Commute and
SpatialReciprocity, one learned (PPO) agent each. Every number on this page comes from
[`crates/popgen-gym/results/`](../crates/popgen-gym/results). Each suite
there has a raw per-episode CSV and a generated summary with paired tests for
every policy: `baselines_v0` (the original three tasks), `baselines_spatial_v0`,
`baselines_heldout_v0` and `baselines_parallel_v0`. The learned agents'
weights and training records are in `results/learned/`. The task definitions
are in [`environment.md`](environment.md).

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

## Spatial tasks

From [`baselines_spatial_v0.md`](../crates/popgen-gym/results/baselines_spatial_v0.md),
30 sealed seeds (1000–1029):

| ID | random | nearest / shortest-path | district- / congestion-aware | oracle | learned (PPO) |
|---|---|---|---|---|---|
| `Popgen/SpatialReciprocity-v0` | 604.1 ± 23.7 | 736.6 ± 66.0 | 903.0 ± 65.6 | 1215.4 ± 41.9 | 877.7 ± 78.5 |
| `Popgen/Commute-v0` | -143.6 ± 18.6 | -4.0 ± 34.5 | 62.1 ± 5.9 | 74.5 ± 2.2 | 66.0 ± 5.1 |

- **SpatialReciprocity: knowing where to go pays.** `district_aware` beats
  random by +298.9 ± 61.3 (29/30 seeds) and staying put with tit-for-tat by
  +166.4 ± 101.5 (19/30; the wide interval is because some seeds start
  `stay_tft` in a good district). It spends 206.1 ± 25.7 of 300 ticks in the
  best district. The oracle is +312.4 ± 26.5 ahead (30/30): exploration
  costs about a third of the episode, and `prober` is not the best reply to
  every resident.
- **Commute: congestion matters, and the oracle is exact.** Live
  congestion-aware routing beats free-flow shortest-path routing by
  +66.1 ± 34.1 (21/30); shortest-path takes the jammed arterials and is on
  time in 0.37 ± 0.18 of episodes against 0.50 ± 0.19. The oracle is the
  true optimum for the episode's loads, so its +12.4 ± 4.8 (27/30) over
  congestion-aware routing is the whole headroom.

## Held-out variants

From [`baselines_heldout_v0.md`](../crates/popgen-gym/results/baselines_heldout_v0.md);
the variants change the map, population and timing (listed in that file and
in [`environment.md`](environment.md#held-out-variants)) and run on sealed
seeds only.

| ID | random | nearest / shortest-path / always-defect | district- / congestion-aware | oracle | learned (PPO) |
|---|---|---|---|---|---|
| `Popgen/SpatialReciprocityHeldout-v0` | 582.1 ± 34.8 | 705.4 ± 48.8 | 978.2 ± 30.4 | 1072.6 ± 30.0 | 955.8 ± 61.6 |
| `Popgen/CommuteHeldout-v0` | -217.4 ± 26.4 | -49.0 ± 49.4 | 35.6 ± 17.9 | 64.9 ± 7.2 | 10.0 ± 31.1 |
| `Popgen/ReciprocityCrowdHeldout-v0` | 871.0 ± 28.0 | 994.1 ± 31.4 | — | 1120.9 ± 31.7 | — |

- The heuristics transfer: `district_aware` leads `stay_tft` by
  +272.8 ± 56.9 (30/30) on the larger held-out map, and congestion-aware
  routing leads shortest-path by +84.6 ± 42.8. Oracle headroom is
  +94.4 ± 19.7, +29.3 ± 14.2 and +126.8 ± 12.7.
- On `ReciprocityCrowdHeldout-v0` always-defect is still the strongest simple
  policy.

## Learned agent (SpatialReciprocity)

PPO from Stable-Baselines3 2.9.2 with a 64 × 64 tanh MLP on the
33-dimensional observation (which carries the per-district payoff means and
meeting counts that `district_aware` reads), all 10 actions, no mask and no
reward shaping (VecNormalize scales the reward during training only). Two
runs of 1M environment steps (8 environments, γ = 0.99, n_steps 512,
batch 512, 10 epochs, learning rate 3e-4), with entropy coefficient 0.01 and
0.05; training episodes use development seeds (0–999). Every 50k steps the
greedy policy is exported and scored on selection seeds 2000–2099; the best
checkpoint over both runs is kept (entropy 0.01 at 700k steps, selection
mean return 923.4, against 958.7 for `district_aware` and 1241.4 for the
oracle on the same seeds). 803 s wall-clock with 4 torch threads on a
shared i9-12950HX. The record (hyperparameters, both selection curves, the
heuristics' selection scores, library versions, script hash) is in
[`results/learned/spatial_ppo_v0.json`](../crates/popgen-gym/results/learned/spatial_ppo_v0.json);
retrain with
[`train_spatial_ppo.py`](../examples/python/train_spatial_ppo.py) and
evaluate with `benchmark.py --learned` (both files, as below).

- **Not distinguishable from `district_aware`.** 877.7 ± 78.5 against
  903.0 ± 65.6: −25.3 ± 63.4, p = 0.42, ahead on 19/30 seeds. It beats
  random by +273.6 ± 80.4. It does not enter the gap to the oracle
  (1215.4 ± 41.9).
- **Held out, the same picture.** 955.8 ± 61.6 on
  `SpatialReciprocityHeldout-v0` against 978.2 ± 30.4 for `district_aware`:
  −22.4 ± 63.8, p = 0.48.
- **It always defects.** Its cooperation rate is 0.000 on both maps, so it
  earns the defector's payoff from cooperators and nothing partner-specific;
  it spends 146.6 ± 47.3 of 300 ticks in the best district, against
  206.1 ± 25.7 for `district_aware`. The issue's hypothesis (PPO matches
  `district_aware` but not the oracle within 1M steps) holds only in the
  weak sense that the difference is not significant.

## Learned agent (Commute)

PPO from Stable-Baselines3 with a 64 × 64 tanh MLP, 600k environment steps
(8 environments), about 12.5 minutes on CPU. It trains on development seeds
(0–999) with potential-based shaping (potential = −free-flow ticks-to-go;
training only), and the checkpoint is chosen by mean return on selection
seeds 2000–2099. The exported weights are evaluated greedily with the
action mask, on the environment reward, by `benchmark.py --learned`. The
full record (hyperparameters, selection curve, the heuristics' selection
scores) is in
[`results/learned/commute_ppo_v0.json`](../crates/popgen-gym/results/learned/commute_ppo_v0.json);
retrain with
[`train_commute_ppo.py`](../examples/python/train_commute_ppo.py).

- **In distribution, a tie.** 66.0 ± 5.1 against 62.1 ± 5.9 for
  congestion-aware routing: +3.9 ± 6.1, p = 0.21, ahead on 16/30 seeds. It
  is on time in 0.53 ± 0.19 of episodes, and the oracle's 74.5 ± 2.2 is
  still above it.
- **Held out, worse than the heuristic.** 10.0 ± 31.1 on
  `CommuteHeldout-v0`, −25.6 ± 32.6 against congestion-aware routing
  (p = 0.12, ahead on 9/30). A negative result: one training run, one seed,
  and the policy did not generalise to a larger city as well as a two-line
  heuristic did.

## PettingZoo factories

From [`baselines_parallel_v0.md`](../crates/popgen-gym/results/baselines_parallel_v0.md),
default arguments, mean return over the learners:

| factory | random | best heuristic | oracle |
|---|---|---|---|
| `reciprocity_parallel_v0()` | 418.5 ± 4.3 | 516.9 ± 2.6 (`tit_for_tat`) | 604.8 ± 3.2 |
| `wellbeing_parallel_v0()` | 190.1 ± 3.4 | 246.4 ± 3.3 (`most_urgent`) | — |
| `spatial_reciprocity_parallel_v0()` | 649.1 ± 17.8 | 872.8 ± 26.3 (`district_aware`) | 1004.7 ± 15.9 |

With four learners heading for the same good district, `district_aware`'s
lead over `stay_tft` shrinks to +90.1 ± 37.4, and the oracle's headroom over
it is +131.9 ± 14.5.

### Independent PPO on `spatial_reciprocity_parallel_v0` (issue #24): it loses

`spatial_ippo_v0` is one PPO actor-critic shared by the four learners
(parameter-sharing independent PPO; each learner acts and is critiqued on its
own observation and reward; no centralised critic, so not MAPPO). It was
trained by
[`train_spatial_ippo.py`](../examples/python/train_spatial_ippo.py) on DEV
seeds, for 2M learner-steps (500k joint steps) for each of two entropy
coefficients, 684 s on CPU with 4 torch threads. The run and checkpoint were
chosen on selection seeds 2000–2099, with every learner running the
checkpoint. The kept checkpoint (entropy 0.01) is the last one, so the
selection curve was still rising when the budget ran out. It was evaluated
once on the sealed seeds, every learner running it:

| policy | return | vs `district_aware` (paired) | cooperation rate | ticks in best district |
|---|---|---|---|---|
| `district_aware` | 872.8 ± 26.3 | — | 0.728 ± 0.016 | 196.9 ± 28.6 |
| `spatial_ippo_v0` (multi-agent training) | 705.7 ± 33.9 | -167.0 ± 21.1 (p=4.3e-16, 0/30 seeds) | 0.005 ± 0.002 | 136.0 ± 20.3 |
| `spatial_ppo_v0` (single-agent PPO, four copies) | 682.3 ± 41.8 | -190.4 ± 31.8 (p=5.4e-13, 1/30) | 0.000 ± 0.000 | 129.5 ± 33.5 |
| random | 649.1 ± 17.8 | -223.7 ± 18.4 | 0.498 ± 0.005 | 76.1 ± 11.3 |

- **It loses to `district_aware` on every sealed seed**, and to `stay_tft`.
  It beats random by +56.6 ± 22.7.
- **Training against other learners did not teach cooperation.** IPPO
  cooperates in 0.5% of learner-ticks. On the selection seeds its cooperation
  rate with other learners was 0.0 at 15 of the 16 checkpoints of the two
  runs and 0.0004 at the other, although a learner meets another learner on
  77–105 of its 300 ticks (training record
  [`spatial_ippo_v0.json`](../crates/popgen-gym/results/learned/spatial_ippo_v0.json)).
  The learners settle into mutual defection. The heuristics cooperate with
  each other: with every learner running `district_aware`, learner-learner
  meetings are 98% cooperative on the selection seeds.
- **Multi-agent training is not distinguishable from the single-agent
  policy here.** IPPO over four copies of the single-agent PPO is +23.4 ± 25.2
  (p=0.068, ahead on 18/30 seeds).
- **Held out** (`spatial_reciprocity_heldout_parallel_v0`: the
  SpatialReciprocityHeldout map, profiles and walk, 4 learners and 44
  background agents, sealed seeds only): IPPO 688.8 ± 33.1, -209.8 ± 30.3
  against `district_aware` (898.6 ± 9.4). Random scores 613.0 ± 19.0 and the
  oracle 951.0 ± 10.4. IPPO over the single-agent PPO is +3.8 ± 33.0
  (p=0.82).

One training run and one training seed; the budget is small, and the curve
had not flattened. A MAPPO baseline with a centralised critic has not been
run.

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
  - SpatialReciprocity:
    - `random`: uniform over the 10 actions.
    - `stay_tft` (nearest): stay in the starting district (head for its hub)
      and play tit-for-tat.
    - `district_aware`: explore then commit. Meet 6 partners in every
      district, nearest unexplored district first, then go to the district
      with the best mean payoff so far (from the observation). Plays `prober`
      throughout.
    - `oracle` (privileged): knows every resident's type; goes to the
      district whose residents are worth most to the per-type best reply
      (5 always-cooperate, 3 grim-trigger, 3 WSLS, 1 always-defect) and plays
      that reply. A reference, not a bound.
  - Commute:
    - `random`: uniform over `wait` and the roads that exist.
    - `shortest_path`: follow the free-flow fastest route (static
      navigation), from the observation's free-flow ticks-to-go.
    - `congestion_aware`: at every intersection, minimise the ticks the next
      road takes *now* plus the ticks-to-go at *current* loads (live
      navigation). It cannot see future loads.
    - `oracle` (privileged): the exact optimum, by dynamic programming over
      (intersection, tick) on the background's loads (see
      [environment.md](environment.md#commute)). An upper bound.
  - PettingZoo factories: every learner runs the same single-agent policy;
    the reported return is the mean over learners. The oracle reads each
    learner's own next-partner type. A learned policy passed with
    `--learned` runs in every learner, as a row named after its file. The
    spatial tables' cooperation rate, paired fraction and ticks in the best
    district are per learner, averaged over the learners.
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
  changed, now recording the commit, OS, CPU and worker count. The spatial
  and held-out suites were generated at `7a8e4cf` and the parallel suite at
  `40c4e31` (2026-12-21, same machine, 6 processes); re-running the original
  suite on that code gave a byte-identical `baselines_v0.csv`. The parallel
  suite was regenerated at `5e3017b` (2026-12-22, 4 processes) to add the
  held-out factory, the learned rows and the spatial columns. Its 390
  earlier rows are byte-identical in every field they had.
- **Reproduce.** The run is deterministic. It took 1.7 s wall-clock on 4
  processes on that machine (an earlier note said about 20 s; timings depend
  on the machine and its load).

```bash
pip install ./crates/popgen-gym
python crates/popgen-gym/benchmark.py --seeds 30 --jobs 4
python crates/popgen-gym/benchmark.py --suite spatial --seeds 30 --jobs 4 \
    --learned crates/popgen-gym/results/learned/commute_ppo_v0.npz \
    --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz
python crates/popgen-gym/benchmark.py --suite heldout --seeds 30 --jobs 4 \
    --learned crates/popgen-gym/results/learned/commute_ppo_v0.npz \
    --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz
python crates/popgen-gym/benchmark.py --suite parallel --seeds 30 --jobs 4 \
    --learned crates/popgen-gym/results/learned/spatial_ippo_v0.npz \
    --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz
```

## What is not here

- **Two learned agents, one training run each.** PPO on `Popgen/Commute-v0`
  and on `Popgen/SpatialReciprocity-v0`; neither beats the best heuristic.
  An independent-PPO agent on `spatial_reciprocity_parallel_v0` loses to
  `district_aware` (above). No learned policies for the other tasks or the
  other PettingZoo factories, and no MAPPO.
- **No upper bound except on Commute.** The SpatialReciprocity and
  reciprocity oracles are references; Wellbeing has none.
- **No LLM-agent results.** PopGen's LLM tiers are not part of these
  environments.
