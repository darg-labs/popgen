<p align="center"><img src="docs/assets/banner.svg" alt="popgen: a seeded population simulator with spatial reinforcement-learning tasks. A city grid with four tinted districts; a background population heads for the centre, arterial roads jam, and one commuter takes the side streets." width="100%"></p>

**PopGen is a seeded population in a spatial world, for training agents that act among others in shared space. The reward is computed by the simulator, never judged by a model.**

[![CI](https://github.com/darg-labs/popgen/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/darg-labs/popgen/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/darg-labs/popgen?style=flat-square)](https://github.com/darg-labs/popgen/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg?style=flat-square)](#license)
[![Rust 1.90+](https://img.shields.io/badge/rust-1.90%2B-orange.svg?style=flat-square)](Cargo.toml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab.svg?style=flat-square)](.github/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/darg-labs/popgen?include_prereleases&sort=semver&style=flat-square)](https://github.com/darg-labs/popgen/releases)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/darg-labs/popgen/badge)](https://scorecard.dev/viewer/?uri=github.com/darg-labs/popgen)
[![docs](https://github.com/darg-labs/popgen/actions/workflows/docs.yml/badge.svg)](https://darg-labs.github.io/popgen/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/popgen/blob/main/examples/notebooks/quickstart.ipynb)

[Docs](https://darg-labs.github.io/popgen/) ·
[Quickstart](#quickstart) ·
[Environments](#environments) ·
[Results](#results) ·
[What doesn't work yet](#what-doesnt-work-yet) ·
[Roadmap](ROADMAP.md) ·
[Contributing](#contributing) ·
[Discussions](https://github.com/orgs/darg-labs/discussions)

**Integrations:** Gymnasium · PettingZoo `ParallelEnv` · Stable-Baselines3 (the PPO baseline) · [RLlib (single- and multi-agent) and CleanRL-style PPO examples](docs/rl-libraries.md). **Contribute:** [spatial and multi-agent simulation track](https://github.com/orgs/darg-labs/discussions/13) · [good first issues](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [all tracks](https://github.com/orgs/darg-labs/discussions/9)

**At a glance**

- **What it is:** Gymnasium and PettingZoo environments on a Rust simulator of
  a seeded background population. Two spatial tasks
  (`Popgen/SpatialReciprocity-v0`, `Popgen/Commute-v0`), three original ones,
  and held-out variants for evaluation only. A seed plus an action sequence
  replays byte-for-byte.
- **Who it is for:** RL and multi-agent researchers who need agents to act
  among others in shared space, with a reward they can trust and a run they
  can replay.
- **What is measured:** episode return for random, heuristic, privileged-oracle
  and learned (PPO) policies on 30 sealed benchmark seeds (1000–1029), mean
  ± 95% CI. Every number has a row in [`CLAIMS.md`](CLAIMS.md).
- **Honest limits:** learned (PPO) agents on two tasks; neither beats the
  best heuristic, and the Commute agent does worse held out. The agents are abstract
  models, not people. See [What doesn't work yet](#what-doesnt-work-yet).
- **Where it sits:** a [Darg Labs](https://github.com/darg-labs) project
  (Scotland, UK), part of its work on agents in shared space. A sibling public
  project, [`darg-labs/waremax`](https://github.com/darg-labs/waremax), does
  the same for warehouse fleets.

> **Headline result.** On `Popgen/SpatialReciprocity-v0`, where partners are
> met by proximity and their types cluster by district, an explore-then-commit
> policy that learns *where* the good partners are earns 903.0 ± 65.6, against
> 736.6 ± 66.0 for staying put with tit-for-tat (paired +166.4 ± 101.5) and
> 604.1 ± 23.7 for random. A privileged oracle that knows every partner's
> type leads it by a further +312.4 ± 26.5 (ahead on 30/30 seeds), so there is
> measured room for a learner. On `Popgen/Commute-v0`, live congestion-aware
> routing beats free-flow routing by +66.1 ± 34.1, and the exact optimum is
> +12.4 ± 4.8 above it. 30 sealed benchmark seeds (1000–1029), mean ± 95% CI.
> Receipt: [`baselines_spatial_v0.md`](crates/popgen-gym/results/baselines_spatial_v0.md).
> Every number in this README has a row in [`CLAIMS.md`](CLAIMS.md).

<p align="center">
  <img src="docs/assets/commute.svg" width="620"
       alt="Animated map of Popgen/Commute-v0 on dev seed 4: 250 background commuters move toward the city centre while roads shade with load; the free-flow shortest-path agent gets stuck on a jammed arterial and arrives at tick 47, the optimal agent takes a side street and arrives at tick 18.">
</p>
<p align="center"><sub>A real recorded episode of <code>Popgen/Commute-v0</code> (dev seed 4), rendered by
<a href="examples/python/render_commute_svg.py"><code>render_commute_svg.py</code></a>: the same rush hour,
crossed by the free-flow shortest-path heuristic (red) and the exact optimum (blue).</sub></p>

## Quickstart

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/popgen/blob/main/examples/notebooks/quickstart.ipynb)
or run [`examples/notebooks/quickstart.ipynb`](examples/notebooks/quickstart.ipynb): it installs
the package from GitHub (with a minimal Rust toolchain, so the first build takes a few minutes),
runs seeded episodes with the shipped baselines and prints their returns.

Building the package compiles the Rust extension, so you need a
[Rust toolchain](https://rustup.rs) (1.90 or newer) and Python 3.10–3.13.

```bash
git clone https://github.com/darg-labs/popgen.git && cd popgen
pip install ./crates/popgen-gym          # in a fresh venv; builds the extension with maturin
python examples/python/quickstart.py     # the script below
```

```python
import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import cm_congestion_aware

env = gym.make("Popgen/Commute-v0")
obs, info = env.reset(seed=7)
total, done = 0.0, False
while not done:
    action = cm_congestion_aware(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
status = f"arrived at tick {info['tick']}" if info["arrived"] else "did not arrive"
print(f"congestion-aware routing: {status} (deadline {info['deadline']}), return {total:.1f}")
```

For PettingZoo and the tests, install `"./crates/popgen-gym[test]"` and run
`python -m pytest -q crates/popgen-gym/python/tests`.

## The problem

Agents that act among other agents (negotiating, cooperating, competing for
road space) need training and evaluation worlds with a population in them,
and the population needs to be *somewhere*: who you meet and what it costs to
get there depend on where you are. Most open options are a two-player matrix
game with nothing around it, a gridworld with no population, or a social
scenario scored by another language model. None gives a learner a reward it
can trust and a run it can replay.

PopGen puts one or a few **focal** agents inside a seeded **background**
population on a road graph that the simulator runs itself. The reward is a
number the simulator computes from its own state (recorded prisoner's-dilemma
payoffs, ticks spent on congested roads, need levels); nothing is
model-judged, and a seed plus an action sequence replays byte-for-byte.

## Environments

`import popgen_gym` registers the IDs. The full contract (spaces, reward
formulas, episode end, `info` keys, seeding and determinism, held-out rules,
limitations) is in [`docs/environment.md`](docs/environment.md), written from
the code.

| ID | Space | Population | Actions | Reward (computed by the simulator) |
|---|---|---|---|---|
| `Popgen/SpatialReciprocity-v0` | 6 × 6 road grid, 4 districts | 1 focal + 31 scripted partners whose types follow their district's profile; profiles shuffled per episode | where to go (stay, or toward a district hub) × `cooperate` / `defect` | prisoner's-dilemma payoff with whoever is within one block (T=5, R=3, P=1, S=0); 300 ticks |
| `Popgen/Commute-v0` | 7 × 7 road grid, arterials and side streets | 1 focal + 250 background commuters heading for the centre in a rush hour | `wait`, `north`, `east`, `south`, `west` | −1 per tick, −load/capacity per tick on a road, +100 on arrival by the deadline (−2 per tick late) |
| `Popgen/Wellbeing-v0` | none | 1 focal + 63 heuristic agents | `eat` / `sleep` / `talk` / `work` / `walk` | mean of the focal agent's five needs, per tick; 300 ticks |
| `Popgen/Reciprocity-v0` | none (random pairing) | 1 focal + 7 scripted partners | `cooperate` / `defect` | prisoner's-dilemma payoff; 200 ticks |
| `Popgen/ReciprocityCrowd-v0` | none (random pairing) | 1 focal + 31 partners, types drawn per episode | as above | as above; 300 ticks |

**Held-out variants**, for evaluation only, on sealed seeds only:
`Popgen/SpatialReciprocityHeldout-v0` (8 × 8 irregular grid, 47 agents,
unseen district mixes), `Popgen/CommuteHeldout-v0` (9 × 9 irregular grid with
other arterials, 375 commuters, a later and wider peak) and
`Popgen/ReciprocityCrowdHeldout-v0` (47 partners, skewed mix, 400 ticks).
Resetting them with a development or selection seed raises an error, and a
test fails if any development, training or selection code names them
([details](docs/environment.md#held-out-variants)).

- **Multi-agent.** PettingZoo `ParallelEnv` factories
  `spatial_reciprocity_parallel_v0()`, `reciprocity_parallel_v0()` and
  `wellbeing_parallel_v0()` in `popgen_gym.parallel`.
- **Determinism.** Same seed and actions, byte-identical observations,
  rewards and `info`, across instances and processes; tests check this.
- **Checks in CI.** `check_env` on every ID, `parallel_api_test`, determinism
  and replay tests, the seed and held-out guards, this quickstart, and
  benchmark smoke runs.
- **Versioning.** A `-vN` ID's trajectories never change; a behaviour change
  bumps the version. The three original IDs are unchanged by the spatial
  work: their baseline CSV regenerates byte-identically.

The agents are abstract need, payoff and movement models, not validated
models of human behaviour. Results on these tasks must not be presented as
findings about real people or populations.

## Results

Episode return, mean ± 95% CI over the 30 sealed benchmark seeds (1000–1029),
from committed runs of [`benchmark.py`](crates/popgen-gym/benchmark.py); method
and every policy in [`docs/baselines.md`](docs/baselines.md).

**Spatial tasks** ([`baselines_spatial_v0.md`](crates/popgen-gym/results/baselines_spatial_v0.md)):

| ID | random | nearest / shortest-path | district- / congestion-aware | privileged oracle | PPO (learned) |
|---|---|---|---|---|---|
| `Popgen/SpatialReciprocity-v0` | 604.1 ± 23.7 | 736.6 ± 66.0 (`stay_tft`) | 903.0 ± 65.6 (`district_aware`) | 1215.4 ± 41.9 (reference) | 877.7 ± 78.5 |
| `Popgen/Commute-v0` | -143.6 ± 18.6 | -4.0 ± 34.5 (`shortest_path`) | 62.1 ± 5.9 (`congestion_aware`) | 74.5 ± 2.2 (exact optimum) | 66.0 ± 5.1 |

**Held out** ([`baselines_heldout_v0.md`](crates/popgen-gym/results/baselines_heldout_v0.md)):

| ID | random | nearest / shortest-path | district- / congestion-aware | privileged oracle | PPO (learned) |
|---|---|---|---|---|---|
| `Popgen/SpatialReciprocityHeldout-v0` | 582.1 ± 34.8 | 705.4 ± 48.8 | 978.2 ± 30.4 | 1072.6 ± 30.0 | 955.8 ± 61.6 |
| `Popgen/CommuteHeldout-v0` | -217.4 ± 26.4 | -49.0 ± 49.4 | 35.6 ± 17.9 | 64.9 ± 7.2 | 10.0 ± 31.1 |

**Original tasks** ([`baselines_v0.md`](crates/popgen-gym/results/baselines_v0.md)):

| ID | random | best heuristic | privileged oracle |
|---|---|---|---|
| `Popgen/Wellbeing-v0` | 186.2 ± 7.0 | 243.1 ± 7.5 (most-urgent need) | — (ceiling 300) |
| `Popgen/Reciprocity-v0` | 319.9 ± 7.7 | 484.5 ± 4.4 (tit-for-tat) | 546.4 ± 5.4 |
| `Popgen/ReciprocityCrowd-v0` | 679.7 ± 25.1 | 826.5 ± 30.5 (always-defect) | 906.8 ± 26.2 |
| `Popgen/ReciprocityCrowdHeldout-v0` | 871.0 ± 28.0 | 994.1 ± 31.4 (always-defect) | 1120.9 ± 31.7 |

- **Where matters.** In SpatialReciprocity the district-aware heuristic beats
  staying put by +166.4 ± 101.5 (ahead on 19/30 seeds); on the held-out map
  the gap widens to +272.8 ± 56.9 (30/30). The oracle's headroom over it is
  +312.4 ± 26.5 on the standard task and +94.4 ± 19.7 held out. The oracle
  is a reference, not a bound.
- **Congestion matters, and the Commute oracle is a true upper bound.** Live
  congestion-aware routing beats free-flow routing by +66.1 ± 34.1 (21/30)
  and +84.6 ± 42.8 held out. The oracle solves each episode exactly by
  dynamic programming on the background's loads, so its +12.4 ± 4.8 (27/30)
  and, held out, +29.3 ± 14.2 are the full headroom.
- **A learned agent: tied in-distribution, worse held out.** PPO
  (Stable-Baselines3, 600k steps, 12.5 minutes on CPU; trained on dev seeds,
  checkpoint chosen on selection seeds) scores 66.0 ± 5.1 on Commute-v0,
  +3.9 ± 6.1 over congestion-aware routing (p = 0.21: not a significant
  difference). On the held-out city it drops to 10.0 ± 31.1, −25.6 ± 32.6
  against congestion-aware routing, which generalises better. Training
  record: [`commute_ppo_v0.json`](crates/popgen-gym/results/learned/commute_ppo_v0.json).
- **A learned agent on SpatialReciprocity: not distinguishable from
  `district_aware`, far below the oracle.** PPO (1M steps for each of two
  entropy settings, 13.4 minutes on CPU; dev seeds for training, run and
  checkpoint chosen on selection seeds) scores 877.7 ± 78.5, −25.3 ± 63.4
  against `district_aware` (p = 0.42), and 955.8 ± 61.6 on the held-out map
  (−22.4 ± 63.8, p = 0.48). It does not enter the gap to the oracle. It
  defects in every step (cooperation rate 0.000), so it learned where to go
  but no partner-specific play. Training record:
  [`spatial_ppo_v0.json`](crates/popgen-gym/results/learned/spatial_ppo_v0.json).
- **PettingZoo baselines** now exist for all three factories
  ([`baselines_parallel_v0.md`](crates/popgen-gym/results/baselines_parallel_v0.md));
  in `spatial_reciprocity_parallel_v0`, with four learners competing for the
  same districts, the oracle leads `district_aware` by +131.9 ± 14.5.
- **Independent PPO on `spatial_reciprocity_parallel_v0` loses.** Four
  learners sharing one PPO actor (2 × 2M learner-steps, 11.4 minutes on
  CPU) score 705.7 ± 33.9, -167.0 ± 21.1 against `district_aware` (behind on
  30/30 sealed seeds), and -209.8 ± 30.3 on the held-out map. Training
  against each other did not make them cooperate: cooperation rate
  0.005 ± 0.002, and essentially none with each other on the selection seeds
  ([details](docs/baselines.md#independent-ppo-on-spatial_reciprocity_parallel_v0-issue-24-it-loses)).
- **On ReciprocityCrowd (and its held-out variant) always-defect is the
  strongest simple policy**; compare learners against it, not random.
- **Seed splits.** Seeds 1000–1029 are the sealed benchmark and 1030–1999 a
  sealed reserve: only `benchmark.py` runs them. Develop and train on 0–999
  and select on 2000–2999 (`popgen_gym.seeds`);
  [`test_sealed_seeds.py`](crates/popgen-gym/python/tests/test_sealed_seeds.py)
  enforces it ([details](docs/environment.md#seed-splits)).

## What doesn't work yet

- **Two learned agents, one training seed each, and neither beats the best
  heuristic.** PPO on Commute-v0 ties congestion-aware routing in
  distribution and generalises worse; PPO on SpatialReciprocity-v0 is not
  distinguishable from `district_aware` (in distribution or held out),
  always defects, and stays far below the oracle. Independent PPO on
  `spatial_reciprocity_parallel_v0` loses to `district_aware` and also always
  defects, including against other learners. No MAPPO and no LLM-agent
  results.
- **Spatial worlds are lattices.** Cities are generated grids with four
  quadrant districts; no buildings, one-way streets, transit or real-map
  imports. Background walkers and commuters do not react to the focal agent,
  and commuters do not re-route around congestion.
- **The SpatialReciprocity and Reciprocity oracles are references, not upper
  bounds.** Only the Commute oracle is exact. No bound exists for Wellbeing
  (its ceiling is 300; the headroom over `most_urgent`, at most 56.9, is
  unknown).
- **On ReciprocityCrowd the strongest simple policy is always-defect.** A
  learner that matches it has learned nothing partner-specific.
- **Held-out generators exist only for three tasks.** Wellbeing and
  Reciprocity have none, and the standard IDs' sealed seeds still come from
  the same generators as their development seeds.
- **The agents are abstract need, payoff and movement models**, not
  validated models of human behaviour. Results must not be presented as
  findings about people.
- **Simulator features not yet implemented:** the rule DSL (`popgen-dsl` is a
  placeholder), distributed `worker` / `coordinator` modes, and validated
  large-scale (100K-agent) runs. Parts of [`docs/`](docs) describe this
  planned design ([Status](#status)).
- **LLM-tier example scenarios use hosted Ollama Cloud tags**
  (`gpt-oss:20b`, `deepseek-v3.1:671b`), which cannot be pinned; their
  registry digests on 2026-12-17 are recorded in
  [`receipts/models/`](receipts/models). No reported result depends on them.
- **Only Linux x86-64 is tested** (CI and the local logs).

## Repo map

<details>
<summary>Every top-level path and what it is</summary>

| Path | What it is |
|---|---|
| [`crates/`](crates) | The Cargo workspace: the simulator crates and the RL environments (`popgen-env`, `popgen-gym`); see [Crates](#crates) |
| [`crates/popgen-env/src/`](crates/popgen-env/src) | Reset/step cores: `lib.rs` (Wellbeing, Reciprocity), `city.rs` (seeded road grid on `popgen-world`), `spatial.rs` (SpatialReciprocity), `commute.rs` (Commute) |
| [`crates/popgen-gym/`](crates/popgen-gym) | Python package `popgen_gym` (Gymnasium IDs, PettingZoo factories, policies, seeds, held-out settings), `benchmark.py`, and `results/` (the receipts) |
| [`docs/`](docs) | [`environment.md`](docs/environment.md) (RL contract, written from the code), [`baselines.md`](docs/baselines.md), [`assets/`](docs/assets) (the animation), and simulator docs (architecture, life systems, plugin guide, DSL reference, deployment; the last two partly planned design) |
| [`examples/`](examples) | `python/quickstart.py` (run in CI), `python/render_commute_svg.py`, `python/train_commute_ppo.py`, `python/train_spatial_ppo.py`, `python/rllib_ppo.py` and `python/cleanrl_ppo.py` (RL-library examples), and scenario TOML files for `popgen run` |
| [`frontend/`](frontend) | The live simulation viewer (Vite + TypeScript), embedded into `popgen-api` from `frontend/dist` and served by `popgen serve` |
| [`web/`](web) | The project website (Astro), with its own `Dockerfile` and `nginx.conf`; not part of the simulator |
| [`receipts/`](receipts) | Evidence: `ci/` local CI logs from before hosted CI, `models/` Ollama registry digests |
| [`tools/`](tools) | `pin_ollama_models.py`: records the registry digests of Ollama tags |
| [`Dockerfile.api`](Dockerfile.api) | Container image for the API server (`popgen serve`) |
| [`CLAIMS.md`](CLAIMS.md) | Every number in the README and docs, with its evidence |
| [`CHANGELOG.md`](CHANGELOG.md) | Release notes, in Keep a Changelog format |
| [`ROADMAP.md`](ROADMAP.md) | Now / Next / Later, one issue per line |
| [`deny.toml`](deny.toml), [`rust-toolchain.toml`](rust-toolchain.toml), [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | Licence policy (checked in CI), pinned toolchain (1.100), workspace manifest and lock |
| [`CITATION.cff`](CITATION.cff), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), [`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE) | Citation, community files and the dual licence |
| [`.github/`](.github) | Workflows (`ci.yml`; `codeql.yml` and `scorecard.yml` for code scanning and the OpenSSF Scorecard), Dependabot configuration and the social preview card |

</details>

## Baselines

Random, the simulator's own heuristic, non-learned heuristics (most-urgent
need, greedy lookahead, tit-for-tat, WSLS, a prober, always-cooperate,
always-defect, stay-and-reciprocate, district-aware explore-then-commit,
free-flow shortest path, live congestion-aware routing) and a privileged
oracle, with paired comparisons. To reproduce the tables:

```bash
pip install "./crates/popgen-gym[test]"
python crates/popgen-gym/benchmark.py --seeds 30                    # original tasks
python crates/popgen-gym/benchmark.py --suite spatial --seeds 30 \
    --learned crates/popgen-gym/results/learned/commute_ppo_v0.npz \
    --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz  # also heldout, parallel
```

Each run writes `crates/popgen-gym/results/baselines_<suite>_v0.{md,csv}`. The
learned agents are retrained with
[`examples/python/train_commute_ppo.py`](examples/python/train_commute_ppo.py)
and [`examples/python/train_spatial_ppo.py`](examples/python/train_spatial_ppo.py)
(need `stable-baselines3` and `torch`). See [`docs/baselines.md`](docs/baselines.md) for
the policies and per-partner breakdowns.

The same environments train under RLlib (`ray.tune.register_env`, single-agent
IDs and the PettingZoo `ParallelEnv` with a shared policy) and under a
single-file CleanRL-style PPO; see [`docs/rl-libraries.md`](docs/rl-libraries.md)
(plumbing only, smoke-tested in CI).

## The simulator

PopGen's core is a Rust simulation of human-like agents: needs, emotions,
personality and per-partner interaction memory, advanced tick by tick by a
scheduler inspired by Erlang's actor model. Each agent's next activity comes
from a need-driven heuristic, a scripted strategy, or an LLM decision tier
(Ollama, or a deterministic `mock` provider), with routing between tiers and
archetype batching for LLM calls.

### Status

| | |
|---|---|
| **Works today** | Scenario TOML files; headless runs with live population stats and resumable snapshots; seeded, step-locked runs; life systems (demographics, economy, mental health, crime, transport); LLM decision tier and `experiment` sweeps over policies × seeds; REST/WebSocket API server with an embedded viewer (`popgen serve`); the RL environments above. |
| **Not yet implemented** | The rule DSL (`popgen-dsl` is a placeholder); distributed `worker` / `coordinator` modes; validated large-scale (100K-agent) runs. Parts of [`docs/`](docs) describe this planned design and say so. |

### Running a simulation

```bash
# Run the bundled village scenario headlessly (prints live population stats)
cargo run --release -- run examples/village/scenario.toml

# Run for a fixed number of ticks, then save a resumable snapshot
cargo run --release -- run examples/village/scenario.toml --ticks 1000 --snapshot data/snapshot.json

# Check a scenario file parses and references valid templates
cargo run --release -- validate examples/village/scenario.toml

# Generate a world graph
cargo run --release -- generate --output world.json --homes 100 --layout districts

# Serve the API and web UI on 127.0.0.1:8080 (resumes data/snapshot.json if present)
cargo run --release -- serve --open
```

The simulation runs until it reaches the scenario's `ticks` count (or
`--ticks`), or until you press `Ctrl-C`. The `examples/society*` scenarios use
the LLM tier through Ollama: set `OLLAMA_API_KEY` for Ollama Cloud, or point
the scenario at a local Ollama daemon. Headless `run` uses the need-driven
heuristic.

A scenario is a TOML file describing the population and timing. See
[`examples/village/scenario.toml`](examples/village/scenario.toml):

```toml
name = "Village"

[simulation]
agents = 100            # default count, used when no [[population]] groups are given
ticks_per_second = 20
ticks = 600             # stop after N ticks (omit to run until Ctrl-C)
seed = 42               # optional, for reproducible runs

[world]
width = 1000.0
height = 1000.0

# Agent templates. Unspecified traits are randomized; unspecified needs use defaults.
[templates.villager]
traits = { openness = 0.6, conscientiousness = 0.7, extraversion = 0.5 }
needs  = { social = 0.8, financial = 0.5 }

# Population composition (overrides simulation.agents).
[[population]]
template = "villager"
count = 100
```

### Architecture

<details>
<summary>Target design: regions, agents and the LLM layer</summary>

```
┌─────────────────────────────────────────────────────────────────┐
│                         Cluster                                  │
├─────────────────────────────────────────────────────────────────┤
│  ┌────────────┐     ┌────────────┐     ┌────────────┐          │
│  │  Region A  │◄───►│  Region B  │◄───►│  Region C  │          │
│  │  (Worker)  │     │  (Worker)  │     │  (Worker)  │          │
│  └─────┬──────┘     └─────┬──────┘     └─────┬──────┘          │
│        │                  │                  │                  │
│  ┌─────▼──────┐     ┌─────▼──────┐     ┌─────▼──────┐          │
│  │  Agents    │     │  Agents    │     │  Agents    │          │
│  │  ┌──────┐  │     │  ┌──────┐  │     │  ┌──────┐  │          │
│  │  │Memory│  │     │  │Memory│  │     │  │Memory│  │          │
│  │  │Emotion│ │     │  │Emotion│ │     │  │Emotion│ │          │
│  │  │Needs │  │     │  │Needs │  │     │  │Needs │  │          │
│  │  └──────┘  │     │  └──────┘  │     │  └──────┘  │          │
│  └────────────┘     └────────────┘     └────────────┘          │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    LLM Layer                              │   │
│  │  Archetypes → Batching → Rate Limiting → Cache → API     │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

</details>

The cluster layer in this diagram is the target design; today a simulation
runs on a single node.

### Cognitive model

Each agent has a rich cognitive model based on psychological research:

#### Memory system (Stanford Generative Agents)

- **Memory Stream**: Complete record of experiences in natural language
- **Retrieval Scoring**: `score = recency + importance + relevance`
- **Reflection**: Periodic synthesis of memories into higher-level insights
- **Tiered Storage** (planned): Working memory → Compressed context → Archival (embedded database)

#### Emotional model (PAD)

- **Pleasure**: Negative to positive valence
- **Arousal**: Calm to excited
- **Dominance**: Submissive to dominant

#### Needs (Maslow-inspired)

- Physiological, Safety, Social, Esteem, Financial

#### Personality (Big Five)

- Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism

### Life systems

| System | Description |
|--------|-------------|
| **Demographics** | Birth, aging, death, family relationships |
| **Economy** | Work, income, employment, organizations |
| **Mental Health** | Depression, anxiety, PTSD, coping mechanisms |
| **Crime** | Theft, assault, legal consequences, incarceration |
| **Transportation** | Movement, commuting, pathfinding |
| **Relationships** | Trust, closeness, sentiment, relationship types |

### Extensibility

Create custom condition systems to model any aspect of human life.

<details>
<summary>Example: a custom condition system in Rust</summary>

```rust
struct ReligionSystem;

impl ConditionSystem for ReligionSystem {
    type State = ReligionState;
    type Event = ReligionEvent;

    fn id(&self) -> ConditionId { "religion".into() }
    fn name(&self) -> &str { "Religion & Spirituality" }

    fn tick(&self, agent: &CoreState, state: &mut Self::State, ctx: &TickContext) -> Vec<Self::Event> {
        // Religious practices, faith effects on coping, etc.
    }

    fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String> {
        state.faith.map(|f| format!("{} practices {} with piety {:.1}",
            agent.name, f.name, state.piety))
    }
}
```

</details>

### Research foundations

PopGen draws on:

- [Stanford Generative Agents](https://arxiv.org/abs/2304.03442) - Memory, retrieval, reflection
- [Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109) - Validation methodology
- [AgentSociety](https://arxiv.org/abs/2502.08691) - Large-scale async architecture
- [AgentTorch (MIT AAMAS 2025)](https://www.media.mit.edu/posts/new-paper-on-limits-of-agency-at-aamas-2025/) - LLM archetypes
- [MemGPT](https://memgpt.ai) - Tiered memory architecture

### Crates

<details>
<summary>The twelve workspace crates</summary>

```
crates/
├── popgen-core      # Agent types, cognitive model, plugin traits
├── popgen-runtime   # Tick scheduler, actors, event bus, decision tiers
├── popgen-llm       # LLM providers (Ollama, mock), batching, cache
├── popgen-dsl       # Rule DSL (placeholder, not yet implemented)
├── popgen-world     # Graph-based world, layouts, pathfinding
├── popgen-systems   # Life systems
├── popgen-persist   # Embedded database (redb), WAL, snapshots
├── popgen-cluster   # Cluster protocol and regions (single-node today)
├── popgen-api       # REST/WebSocket API server
├── popgen-cli       # `popgen` command-line interface
├── popgen-env       # Reset/step core for the RL environments
└── popgen-gym       # Python package: Gymnasium and PettingZoo environments
```

</details>

### Documentation

The documentation site, [darg-labs.github.io/popgen](https://darg-labs.github.io/popgen/), renders
these pages with the Python API reference.

- [Environment contract](docs/environment.md) and [baselines](docs/baselines.md)
- [Architecture](docs/architecture.md): system design
- [Life systems](docs/life-systems.md): built-in simulation systems
- [Plugin guide](docs/plugin-guide.md): custom condition systems
- [DSL reference](docs/dsl-reference.md) and [deployment](docs/deployment.md): planned design, partly not yet implemented

## Reproducibility

- **Rust:** [`rust-toolchain.toml`](rust-toolchain.toml) pins 1.100, the
  toolchain of the committed CI log; `Cargo.lock` pins every crate. The
  stated minimum, Rust 1.90, is not built in CI.
- **Python:** [`crates/popgen-gym/uv.lock`](crates/popgen-gym/uv.lock) pins the
  environment's dependencies (`uv sync --locked --extra test --project
  crates/popgen-gym`); CI checks it is current. The front ends pin theirs in
  `package-lock.json`.
- **Seeds:** listed in [`docs/environment.md`](docs/environment.md#seed-splits).
- **Models:** no reported result uses an LLM. The example LLM scenarios name
  hosted Ollama Cloud tags; their registry digests are in
  [`receipts/models/ollama-2026-12-17.json`](receipts/models/ollama-2026-12-17.json)
  (regenerate with `python3 tools/pin_ollama_models.py <tag>...`).
- **CI:** GitHub Actions runs every job in
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on each push.
  [`receipts/ci/`](receipts/ci) keeps the local logs from before hosted CI
  was available.

## Citation

If you use PopGen in your research, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{popgen2026,
  title  = {PopGen: a seeded population simulator with reinforcement-learning environments},
  author = {{Darg Labs}},
  url    = {https://github.com/darg-labs/popgen},
  year   = {2026}
}
```

## Contributing

Work is planned in the open: [`ROADMAP.md`](ROADMAP.md) lists what is being
done now, next and later, one issue per line, and every issue states its
evidence bar.

- **Start here:** the
  [`good first issue`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  tickets, then [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup and the
  quality bar.
- **Pick a track:** the contributor
  [track threads](https://github.com/orgs/darg-labs/discussions/9) and the
  lab-wide board, [Darg Labs Project #1](https://github.com/orgs/darg-labs/projects/1).
- **Ask:** [Darg Labs Discussions](https://github.com/orgs/darg-labs/discussions).

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md). Report security
issues privately, as described in [`SECURITY.md`](SECURITY.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option. Copyright (c) 2026 the Darg Labs contributors.

The receipts under [`receipts/`](receipts), the benchmark results under
[`crates/popgen-gym/results/`](crates/popgen-gym/results) and the trained policy
weights there (`results/learned/*.npz`, with their JSON manifests) are released under
the same terms as the code. Models that PopGen only calls, such as the LLMs pinned in
`receipts/models/`, keep their own licences and are not redistributed here.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

## More from Darg Labs

- [waremax](https://github.com/darg-labs/waremax) ([docs](https://darg-labs.github.io/waremax/)): a deterministic warehouse robot simulator and RL benchmark with Gymnasium environments.
- [rus](https://github.com/darg-labs/rus) ([docs](https://darg-labs.github.io/rus/)): a Rust robotics runtime where an LLM plans, RL policies act and an answer-set shield checks every step.
- [haud](https://github.com/darg-labs/haud) ([docs](https://darg-labs.github.io/haud/)): a safety shield for robot policies: answer-set rules checked before every action.
- [opsgym](https://github.com/skelf-labs/opsgym) ([docs](https://skelf-labs.github.io/opsgym/)) (from our sister lab Skelf Labs): procedural operations-research tasks with exact, solver-checked verifiers for RL and evaluation.
- Questions, ideas and show-and-tell: [Darg Labs discussions](https://github.com/orgs/darg-labs/discussions)

---

<sub>A Darg Labs project · Scotland, UK · <a href="https://github.com/darg-labs">github.com/darg-labs</a></sub>
