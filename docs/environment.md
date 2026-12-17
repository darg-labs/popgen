# Environment contract

This page specifies the PopGen reinforcement-learning environments as
implemented in [`crates/popgen-env`](../crates/popgen-env) (the Rust
reset/step core), [`crates/popgen-gym`](../crates/popgen-gym) (PyO3 bindings
and the `popgen_gym` Python package) and the two runtime hooks they use in
[`crates/popgen-runtime/src/lib.rs`](../crates/popgen-runtime/src/lib.rs). It
is written from that code. Measured baselines are in
[`baselines.md`](baselines.md).

- [Design: focal versus background](#design-focal-versus-background)
- [Environment IDs](#environment-ids)
- [Tick semantics](#tick-semantics)
- [Wellbeing](#wellbeing)
- [Reciprocity and ReciprocityCrowd](#reciprocity-and-reciprocitycrowd)
- [Episode end](#episode-end)
- [`info` keys](#info-keys)
- [PettingZoo ParallelEnv](#pettingzoo-parallelenv)
- [Seed splits](#seed-splits)
- [Seeds and determinism](#seeds-and-determinism)
- [Isolation and safety](#isolation-and-safety)
- [Scope and known limitations](#scope-and-known-limitations)

## Design: focal versus background

PopGen's runtime normally *calls* its decision-makers: every tick, each agent's
next activity comes from the need-driven heuristic tier, an LLM tier, or a
scripted override. The environment inverts this for a few **focal** agents and
leaves everyone else to the simulator, in the style of Melting Pot's
focal-versus-background evaluation:

1. Before each tick, the environment writes each focal agent's chosen action
   into that actor's `scripted_action` slot. This is the runtime's existing
   override mechanism, which the adversarial-partner experiments also use.
2. It advances the world by exactly one tick with `Runtime::step_tick`, which
   runs the same per-tick pipeline as `run_steplocked`: perception and need
   decay, decision, activity effects, dyadic logging.
3. It reads rewards and observations back from simulator state: need levels
   from the actor, and interaction outcomes from the actor's dyadic history.

Every **background** agent is run by the simulator itself: the heuristic tier
(`NeedState::heuristic_action`) or one of the runtime's scripted social
policies (`grim_trigger`, `wsls`, fixed `defect`, fixed `cooperate`;
`resolve_scripted_policy` in `popgen-runtime`). Rewards are computed by
program from simulator state. **No component is judged by a model.** No LLM tier
is used.

## Environment IDs

`import popgen_gym` registers one Gymnasium ID per task
([`tasks.py`](../crates/popgen-gym/python/popgen_gym/tasks.py)):

| ID | Tier | Population | Horizon | Actions | Reward | What it tests |
|---|---|---|---|---|---|---|
| `Popgen/Wellbeing-v0` | easy | 1 focal + 63 heuristic background | 300 ticks | `eat`, `sleep`, `talk`, `work`, `walk` | mean of the focal agent's 5 needs after the tick | Single-agent resource allocation under known, deterministic need dynamics. The simulator's own heuristic only satisfices (it walks once every need is above 0.7), so there is room above it. |
| `Popgen/Reciprocity-v0` | medium | 1 focal + 7 scripted: 2 grim-trigger, 2 WSLS, 2 always-defect, 1 always-cooperate (seed-shuffled) | 200 ticks (about 28 meetings per partner) | `cooperate`, `defect` | prisoner's-dilemma payoff T=5, R=3, P=1, S=0 | Inferring a partner's type from repeated interaction, then cooperating with reciprocators and defecting against unconditional players, without triggering retaliation. |
| `Popgen/ReciprocityCrowd-v0` | hard | 1 focal + 31 scripted, types drawn i.i.d. uniformly per episode | 300 ticks (about 10 meetings per partner) | `cooperate`, `defect` | as above | The same inference with an unknown mix and sparse repeat encounters, so a policy has few meetings to identify and then exploit or reward each partner. |

The tiers describe the design. The measured gaps are in
[`baselines.md`](baselines.md).

Every constructor argument of `PopgenEnv` can be overridden through `gym.make`,
for example `gym.make("Popgen/Reciprocity-v0", horizon=50)`. A run with overrides
is no longer the registered task and should be reported as such.

**Versioning.** The `-v0` suffix is bumped whenever a change would alter
trajectories for a fixed seed and action sequence. That covers task
parameters, observation or reward definitions, and simulator dynamics,
including changes to need-decay rates, activity effects or scripted policies
in `popgen-core` and `popgen-runtime`.

## Tick semantics

One `step` is one simulator tick, and every focal agent acts on every tick.
Within a tick the runtime applies, per agent, in this order
(`process_tick_inner`):

1. Need decay (`NeedDecayFactors::default()`: physiological 0.010,
   safety 0.005, social 0.008, esteem 0.003, financial 0.002 per tick, floored
   at 0), emotion decay, and need-to-emotion coupling (`apply_need_pressure`).
2. Scripted policies resolve against this tick's pairing (Reciprocity).
3. Each agent's activity is set: the focal agent's chosen action, a background
   agent's scripted action, or the heuristic. Then `execute_activity` applies
   its effect.
4. Paired agents' actions are written to both agents' dyadic histories.

Simulation time is a fixed epoch (2026-01-01T00:00:00Z) plus one second per
tick. No condition systems (demographics, economy, mental health and so on)
are registered, so agents neither die nor are born during an episode.

## Wellbeing

**Action space.** `Discrete(5)`: 0 `eat`, 1 `sleep`, 2 `talk`, 3 `work`,
4 `walk`. The activity effects (`AgentActor::execute_activity`), applied after
decay and capped at 1.0, are:

| action | effect |
|---|---|
| `eat` | physiological +0.10 |
| `sleep` | physiological +0.05, safety +0.02 |
| `talk` | social +0.05 |
| `work` | financial +0.02, esteem +0.01 |
| `walk` | none (random movement) |

**Observation.** `Box(0, 1, (13,), float32)`:

| index | content |
|---|---|
| 0–4 | physiological, safety, social, esteem, financial need levels |
| 5–6 | PAD pleasure and arousal, mapped from [-1, 1] to [0, 1] |
| 7–11 | one-hot of the previous action (all zero at reset) |
| 12 | elapsed fraction `tick / horizon` |

**Reward.** `r_t = (physiological + safety + social + esteem + financial) / 5`
of the focal agent after tick `t`, in [0, 1]. The return is at most the horizon
(300).

**Initial state.** Each need is drawn uniformly from [0.2, 0.8] per agent from
the seed. Emotions start neutral.

**The background does not affect the focal agent here.** In the heuristic tier,
`talk` raises the speaker's social need without involving another agent, and
nothing else couples agents. The background population's mean need is
reported in `info` as a population reference.

## Reciprocity and ReciprocityCrowd

**Pairing.** With `dyadic_pairing` enabled, the runtime pairs all agents each
tick by a deterministic shuffle seeded from `(seed, tick)` over the sorted
agent ids (`dyadic_pairing_for_tick`). Populations are even, so everyone is
paired. The environment calls the same function to tell the focal agent its
partner *before* the tick, and a test checks this against the partner that
the runtime records.

**Background types** (runtime `resolve_scripted_policy`; all per partner):

| type | behaviour |
|---|---|
| `grim_trigger` | Cooperate until this partner's defection appears in its dyadic history, then defect. The history is a 64-entry ring buffer across all partners (`DyadicHistory::default`), so a defection is forgotten after about 64 ticks. |
| `wsls` | Win-stay, lose-shift: repeat its last action toward this partner if the partner cooperated then, otherwise switch. Cooperates on first contact. |
| `always_defect` | Fixed scripted action `defect`. |
| `always_cooperate` | Fixed scripted action `cooperate`. |

Background agents also play each other, as the simulator dictates.

**Action space.** `Discrete(2)`: 0 `cooperate`, 1 `defect`.

**Observation.** `Box(0, 1, (17,), float32)`, about the partner of the
*upcoming* tick, from the focal agent's full interaction history with that
partner in this episode (recorded from the runtime's dyadic log):

| index | content |
|---|---|
| 0–11 | last 4 interactions with this partner, newest first, 3 values each: `[present, I cooperated, partner cooperated]` (zeros if fewer) |
| 12 | 1 if this is the first meeting |
| 13 | `min(meetings, 10) / 10` |
| 14 | partner's cooperation rate toward me (0.5 if no meetings) |
| 15 | my cooperation rate toward this partner (0.5 if no meetings) |
| 16 | elapsed fraction `tick / horizon` |

The partner's identity and type are **not** in the observation. Partners are
anonymous apart from the history.

**Reward.** The payoff of the focal agent's interaction on this tick, read from
the dyadic entry the runtime wrote: `R = 3` both cooperate, `T = 5` I defect and
the partner cooperates, `P = 1` both defect, `S = 0` I cooperate and the partner
defects (`Payoff::default`). The per-tick reward is in {0, 1, 3, 5}.

**Composition.** `Reciprocity-v0` always has the same 7 types, shuffled over
the agents by seed. `ReciprocityCrowd-v0` draws each of its 31 types uniformly
from the four, per episode, so the mix differs by seed.

## Episode end

An episode ends after `horizon` ticks. The horizon is part of the task, and
the elapsed fraction is in the observation, so the end is reported as
`terminated=True`, `truncated=False`. There is no other termination.

## `info` keys

Returned by `reset` and `step` (per agent in the ParallelEnv):

| key | meaning |
|---|---|
| `tick` | ticks completed |
| `episode_seed` | the seed the world was built from |
| `action_mask` | `int8` vector of ones (every action is always valid) |
| `applied_action` | the activity the focal agent ended the tick with |
| `partner_slot`, `partner_action` | the partner and its action on the last tick (Reciprocity) |
| `next_partner_slot` | the partner on the next tick: an anonymous slot index, not a type |
| `focal_mean_need` | mean of the focal agent's needs |
| `background_mean_need` | mean need over the background population |
| `population_coop_rate` | fraction of all agents that played `cooperate` on the last tick (Reciprocity) |

**Privileged accessors** are for reference policies and analysis only, not
for policies being evaluated: `env.unwrapped.privileged_partner_type()`,
`env.unwrapped.background_types()`, and `env.unwrapped.sim_heuristic_action()`.
The last one is the simulator's own rule applied to the focal agent's state,
which is also in the observation.

## PettingZoo ParallelEnv

`popgen_gym.parallel` provides `PopgenParallelEnv` and two factories
(versioned by name, PettingZoo style):

- `reciprocity_parallel_v0(n_learners=4, n_background=12, horizon=200)`. The
  default background is 3 of each scripted type. Learners are paired with each
  other as well as with the background, so learner-versus-learner play is part
  of the game. `partner_types()` reports `"learner"` for those pairings.
- `wellbeing_parallel_v0(n_learners=4, n_background=60, horizon=300)`. The
  learners do not interact, so this is independent problems on a shared clock.

Agents are named `learner_0 … learner_{n-1}`, all act every tick, and spaces
and rewards are as in the single-agent tasks. After the last tick, every agent
gets `terminations=True` and `env.agents` is empty. These factories are for
small multi-agent runs and are not registered Gymnasium IDs.

## Seed splits

The seeds are split by use, and the splits are disjoint
([`crates/popgen-gym/python/popgen_gym/seeds.py`](../crates/popgen-gym/python/popgen_gym/seeds.py)):

| split | seeds | use |
|---|---|---|
| `DEV` | 0–999 | development: tests, examples, heuristic design, debugging, training |
| `BENCHMARK` | 1000–1029 | **sealed**: only `benchmark.py` runs these, to produce the committed results |
| `RESERVED` | 1030–1999 | **sealed** and never run: held back for a future benchmark version |
| `SELECTION` | 2000–2999 | validation for learners: checkpoint, hyper-parameter and prompt selection |

- **The guard.** [`test_sealed_seeds.py`](../crates/popgen-gym/python/tests/test_sealed_seeds.py) parses every module of
  the package, every test and every example, and fails if any of them other
  than `benchmark.py` contains an integer literal in 1000–1999 or names the
  sealed splits. It also checks that `benchmark.py`'s default seeds are exactly
  `BENCHMARK`.
- **For training and selection code.** Draw seeds with `seeds.dev_seeds(n)` and
  `seeds.selection_seeds(n)`, or pass them through `seeds.check_not_sealed()`;
  all three raise `SealedSeedError` on a sealed seed.
- **Unseeded resets** draw the episode seed uniformly from [0, 2^63 − 1), so
  the chance that one lands in the sealed range is about 1e-16 per episode.
  Pass explicit `DEV` seeds to rule it out.
- **Not yet held out:** the sealed seeds come from the same task generators
  as the development seeds. No generator setting (population size, partner mix or horizon) has been reserved for evaluation only.

## Seeds and determinism

- `reset(seed=s)` builds a new world from `s`: agent ids, traits, initial
  needs, background types and positions come from a `StdRng` seeded with
  `s ^ salt`. The runtime's master seed is `s`. It drives the per-tick pairing
  and per-agent per-tick RNGs, which are keyed by agent id.
- `reset()` without a seed draws the episode seed from the environment's
  `np_random`. A sequence of unseeded resets is therefore reproducible after a
  seeded one.
- **What replays exactly.** For a fixed package version, the same seed and
  action sequence give byte-identical observations, rewards and info,
  including across separate environment instances and processes. Tests check
  this in Rust (`popgen-env`) and Python (`test_env.py`, `test_parallel.py`).
  Agent processing order does not matter: the runtime keeps agents in a hash
  map, but each agent's update reads only its own state and its own id-keyed
  RNG, and pairings are computed from sorted ids. No wall clock, threads,
  network or GPU are involved.
- **Across versions and platforms.** Dynamics use `f32` arithmetic without
  fused or parallel reductions, and `rand` 0.8's `StdRng` (ChaCha12). Results
  should match across x86-64 and aarch64 Linux and macOS, but only Linux
  x86-64 is tested in CI. A `rand` major upgrade or a change to the simulator
  dynamics changes trajectories, and that requires a version bump.

## Isolation and safety

The environment runs in-process. It executes no external code, makes no
network or LLM calls and reads no files. The extension is built with an
unwinding panic profile (`[profile.pyext]`), so a Rust panic becomes a Python
exception and does not abort the trainer. The agents are abstract need and
payoff models. Their behaviour is not a validated model of human behaviour,
and results on these tasks must not be presented as findings about real
people or populations.

## Scope and known limitations

- **Heuristic and scripted backgrounds only.** PopGen's LLM tiers are not used.
  Backgrounds driven by them would be nondeterministic and need network access.
  A "simulated users" task, where a focal agent must reach a goal state with
  persona-consistent agents, is **not** provided. In the heuristic tier,
  personality traits do not influence behaviour, so there is no persona to be
  consistent with.
- **Wellbeing is weakly social.** See above. It is a calibration task for the
  simulator's need dynamics.
- **Grim-trigger forgets.** The runtime's 64-entry dyadic window means
  `grim_trigger` is "grim within about 64 ticks". This is simulator behaviour,
  documented rather than changed.
- **No condition systems.** Births, deaths, employment and mental-health
  systems are off, to keep episodes short and the population fixed.
- **Small populations.** The single-agent IDs use 8–64 agents, and each step
  is a full tick of every agent. Throughput at much larger scale would call for
  a batched API, which is not provided.
