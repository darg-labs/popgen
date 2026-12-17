<div align="center">

# PopGen

**A seeded population simulator in Rust, with reinforcement-learning environments in which an agent acts among a simulated population and the simulator computes its reward.**

[![CI](https://github.com/skelf-labs/popgen/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/skelf-labs/popgen/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg?style=flat-square)](#license)
[![Rust 1.90+](https://img.shields.io/badge/rust-1.90%2B-orange.svg?style=flat-square)](Cargo.toml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab.svg?style=flat-square)](.github/workflows/ci.yml)
[![Gymnasium](https://img.shields.io/badge/gymnasium-Popgen%2F*--v0-9cf.svg?style=flat-square)](docs/environment.md)
[![Status](https://img.shields.io/badge/status-research-yellow.svg?style=flat-square)](#status)

[Quickstart](#quickstart) ·
[What doesn't work yet](#what-doesnt-work-yet) ·
[Environments](#environments) ·
[Contract](docs/environment.md) ·
[Baselines](docs/baselines.md) ·
[Simulator](#the-simulator) ·
[Cite](#citation)

</div>

> **Headline result.** On `Popgen/Reciprocity-v0`, tit-for-tat earns
> 484.5 ± 4.4 against 319.9 ± 7.7 for random (paired +164.7 ± 8.0, ahead on
> 30/30 seeds), and a privileged oracle that knows each partner's type earns a
> further +61.9 ± 3.3, so there is measured room for a learner (30 sealed
> benchmark seeds, 1000–1029, mean ± 95% CI). Receipt:
> [`baselines_v0.md`](crates/popgen-gym/results/baselines_v0.md), raw rows in
> [`baselines_v0.csv`](crates/popgen-gym/results/baselines_v0.csv). Every
> number in this README has a row in [`CLAIMS.md`](CLAIMS.md); local CI logs
> are in [`receipts/ci/`](receipts/ci).

---

## The problem

Agents that act among other agents (negotiating, cooperating, competing) need
training and evaluation worlds with a population in them. Most open options
are either a two-player matrix game with nothing around it, or a social
scenario scored by another language model. Neither gives a learner a reward it
can trust or a run it can replay.

PopGen puts one or a few **focal** agents inside a seeded **background**
population that the simulator runs itself. The reward is a number the
simulator computes from its own state (need levels, recorded
prisoner's-dilemma payoffs), nothing is model-judged, and a seed plus an
action sequence replays byte-for-byte.

## Results

Episode return, mean ± 95% CI over the 30 sealed benchmark seeds (1000–1029).
Every number comes from a committed run: [`benchmark.py`](crates/popgen-gym/benchmark.py),
tables in [`baselines_v0.md`](crates/popgen-gym/results/baselines_v0.md), raw
rows in [`baselines_v0.csv`](crates/popgen-gym/results/baselines_v0.csv),
method and all policies in [`docs/baselines.md`](docs/baselines.md).

| ID | tier | random | best heuristic | privileged oracle |
|---|---|---|---|---|
| `Popgen/Wellbeing-v0` | easy | 186.2 ± 7.0 | 243.1 ± 7.5 (most-urgent need) | — (ceiling 300) |
| `Popgen/Reciprocity-v0` | medium | 319.9 ± 7.7 | 484.5 ± 4.4 (tit-for-tat) | 546.4 ± 5.4 |
| `Popgen/ReciprocityCrowd-v0` | hard | 679.7 ± 25.1 | 826.5 ± 30.5 (always-defect) | 906.8 ± 26.2 |

- **Every task separates random from the best heuristic, on 30 of 30 seeds.**
  The paired differences are +56.9 ± 4.4, +164.7 ± 8.0 and +146.8 ± 13.9.
- **On ReciprocityCrowd, unconditional defection is the strongest simple
  policy.** Compare learners against it, not against random. The oracle's
  +80.3 ± 12.7 over always-defect comes from cooperating with grim-trigger
  partners, so a learner that only reaches always-defect has learned nothing
  partner-specific.
- **The oracle knows each partner's type**: it is a reference, not an upper
  bound. No upper bound is computed for Wellbeing; its return ceiling is 300.
- No learned (RL or LLM) agent results are reported yet.
- **Seed splits.** Seeds 1000–1029 are the sealed benchmark and 1030–1999 a
  sealed reserve: only `benchmark.py` runs them. Develop and train on 0–999
  and select on 2000–2999 (`popgen_gym.seeds`);
  [`test_sealed_seeds.py`](crates/popgen-gym/python/tests/test_sealed_seeds.py)
  fails if any other module, test or example names a sealed seed
  ([details](docs/environment.md#seed-splits)).

## What doesn't work yet

- **No learned agent results.** No RL or LLM agent has been evaluated on the
  `Popgen/*-v0` tasks; only random, heuristic and oracle baselines exist.
- **No upper bound for Wellbeing.** Its return ceiling is 300, but no oracle
  or search bound was computed, so the true headroom over `most_urgent`
  (at most 56.9) is unknown. The Reciprocity oracle is a reference, not an
  upper bound: sequence-dependent play could beat it.
- **On ReciprocityCrowd the strongest simple policy is always-defect.** A
  learner that matches it has learned nothing partner-specific; compare
  against it, not against random.
- **The sealed seeds come from the same generators as the development
  seeds.** No population size, partner mix or horizon has been held out for
  evaluation only.
- **No baselines for the PettingZoo factories**; they are covered by the API
  and determinism tests only.
- **The agents are abstract need and payoff models**, not validated models of
  human behaviour. Results must not be presented as findings about people.
- **Simulator features not yet implemented:** the rule DSL (`popgen-dsl` is a
  placeholder), distributed `worker` / `coordinator` modes, and validated
  large-scale (100K-agent) runs. Parts of [`docs/`](docs) describe this
  planned design ([Status](#status)).
- **LLM-tier example scenarios use hosted Ollama Cloud tags**
  (`gpt-oss:20b`, `deepseek-v3.1:671b`), which cannot be pinned; their
  registry digests on 2026-12-17 are recorded in
  [`receipts/models/`](receipts/models). No reported result depends on them.
- **Only Linux x86-64 is tested** (CI and the local logs).

## Quickstart

Building the Python package compiles the Rust extension, so you need a
[Rust toolchain](https://rustup.rs) (1.90 or newer) and Python 3.10–3.13.

```bash
git clone https://github.com/skelf-labs/popgen.git
cd popgen
python -m venv .venv && . .venv/bin/activate
pip install ./crates/popgen-gym          # builds the extension with maturin; installs gymnasium and numpy
python examples/python/quickstart.py     # the script below
```

```python
import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import ipd_tit_for_tat

env = gym.make("Popgen/Reciprocity-v0")
obs, info = env.reset(seed=7)
total, done = 0.0, False
while not done:
    action = ipd_tit_for_tat(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
print(f"tit-for-tat: return {total:.0f} over {info['tick']} ticks")
```

For the PettingZoo environments and the tests, install
`"./crates/popgen-gym[test]"` and run `python -m pytest -q crates/popgen-gym/python/tests`.

## Environments

`import popgen_gym` registers the IDs. The full contract (spaces, reward
formulas, episode end, `info` keys, seeding and determinism scope, isolation,
limitations) is in [`docs/environment.md`](docs/environment.md), written from
the code.

| ID | Population | Horizon | Actions | Reward (computed by the simulator) |
|---|---|---|---|---|
| `Popgen/Wellbeing-v0` | 1 focal + 63 heuristic agents | 300 ticks | `eat` / `sleep` / `talk` / `work` / `walk` | mean of the focal agent's five need levels, in [0, 1] per tick |
| `Popgen/Reciprocity-v0` | 1 focal + 7 scripted partners (grim-trigger, WSLS, always-defect, always-cooperate) | 200 ticks | `cooperate` / `defect` with the partner the runtime pairs it with | prisoner's-dilemma payoff of the recorded interaction (T=5, R=3, P=1, S=0) |
| `Popgen/ReciprocityCrowd-v0` | 1 focal + 31 partners whose types are drawn per episode | 300 ticks | as above | as above |

- **Spaces.** `Discrete` actions; `Box(0, 1)` observations: needs, emotion and
  previous action for Wellbeing; the last four interactions and cooperation
  rates with the upcoming, anonymous partner for the reciprocity tasks.
- **Episode end.** After `horizon` ticks, reported as `terminated=True`. The
  elapsed fraction is in the observation.
- **Determinism.** The same seed and action sequence give byte-identical
  observations, rewards and `info` for a fixed package version, across
  instances and processes; tests check this. Only Linux x86-64 is tested in CI.
- **Multi-agent.** PettingZoo `ParallelEnv` factories
  `popgen_gym.parallel.reciprocity_parallel_v0()` and `wellbeing_parallel_v0()`.
- **Checks in CI.** `gymnasium.utils.env_checker.check_env` on every ID,
  `pettingzoo.test.parallel_api_test`, determinism tests, this quickstart, and
  a benchmark smoke run.
- **Versioning.** A `-vN` ID's trajectories never change; a behaviour change
  bumps the version.

The agents are abstract need and payoff models, not validated models of human
behaviour. Results on these tasks must not be presented as findings about real
people or populations.

## Baselines

Random, the simulator's own heuristic, several non-learned heuristics
(most-urgent need, greedy lookahead, tit-for-tat, WSLS, a prober,
always-cooperate, always-defect) and a privileged oracle, with paired
comparisons. To reproduce the tables:

```bash
pip install "./crates/popgen-gym[test]"
python crates/popgen-gym/benchmark.py --seeds 30     # writes crates/popgen-gym/results/
```

See [`docs/baselines.md`](docs/baselines.md) for the full tables and per-partner
breakdowns.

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

The cluster layer shown above is the target design; today a simulation runs
on a single node.

### Cognitive model

Each agent has a rich cognitive model based on psychological research:

#### Memory system (Stanford Generative Agents)

- **Memory Stream**: Complete record of experiences in natural language
- **Retrieval Scoring**: `score = recency + importance + relevance`
- **Reflection**: Periodic synthesis of memories into higher-level insights
- **Tiered Storage** (planned): Working memory → Compressed context → Archival (sled)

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

Create custom condition systems to model any aspect of human life:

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

### Research foundations

PopGen draws on:

- [Stanford Generative Agents](https://arxiv.org/abs/2304.03442) - Memory, retrieval, reflection
- [Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109) - Validation methodology
- [AgentSociety](https://arxiv.org/abs/2502.08691) - Large-scale async architecture
- [AgentTorch (MIT AAMAS 2025)](https://www.media.mit.edu/posts/new-paper-on-limits-of-agency-at-aamas-2025/) - LLM archetypes
- [MemGPT](https://memgpt.ai) - Tiered memory architecture

### Crates

```
crates/
├── popgen-core      # Agent types, cognitive model, plugin traits
├── popgen-runtime   # Tick scheduler, actors, event bus, decision tiers
├── popgen-llm       # LLM providers (Ollama, mock), batching, cache
├── popgen-dsl       # Rule DSL (placeholder, not yet implemented)
├── popgen-world     # Graph-based world, layouts, pathfinding
├── popgen-systems   # Life systems
├── popgen-persist   # Sled, WAL, snapshots
├── popgen-cluster   # Cluster protocol and regions (single-node today)
├── popgen-api       # REST/WebSocket API server
├── popgen-cli       # `popgen` command-line interface
├── popgen-env       # Reset/step core for the RL environments
└── popgen-gym       # Python package: Gymnasium and PettingZoo environments
```

### Documentation

- [Environment contract](docs/environment.md) and [baselines](docs/baselines.md)
- [Architecture](docs/architecture.md): system design
- [Life systems](docs/life-systems.md): built-in simulation systems
- [Plugin guide](docs/plugin-guide.md): custom condition systems
- [DSL reference](docs/dsl-reference.md) and [deployment](docs/deployment.md): planned design, partly not yet implemented

## Repo map

| Path | What it is |
|---|---|
| [`crates/`](crates) | The Cargo workspace: the simulator crates and the RL environments (`popgen-env`, `popgen-gym`); see [Crates](#crates) |
| [`docs/`](docs) | [`environment.md`](docs/environment.md) (RL contract, written from the code), [`baselines.md`](docs/baselines.md), and simulator docs (architecture, life systems, plugin guide, DSL reference, deployment; the last two partly planned design) |
| [`examples/`](examples) | `python/quickstart.py` (the README quickstart CI runs), scenario TOML files for `popgen run` (`village`, `town`, `society*` LLM-tier scenarios, `calibration`, `experiment`) |
| [`frontend/`](frontend) | The **current** live viewer (Vite + TypeScript). Built to `frontend/dist`, which `popgen-api` embeds into the binary and `popgen serve` serves |
| [`web/`](web) | The project website (Astro): landing page and articles, with its own `Dockerfile` and `nginx.conf`. Not part of the simulator |
| [`receipts/`](receipts) | Evidence: `ci/` local CI logs, `models/` Ollama registry digests |
| [`tools/`](tools) | `pin_ollama_models.py`: records the registry digests of Ollama tags |
| [`Dockerfile.api`](Dockerfile.api) | Container image for the API server (`popgen serve`), embedding the built `frontend/` |
| [`deny.toml`](deny.toml) | `cargo-deny` licence policy, checked in CI |
| [`rust-toolchain.toml`](rust-toolchain.toml) | Pins the tested Rust toolchain (1.100) |
| [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | Workspace manifest and locked dependency versions |
| [`CLAIMS.md`](CLAIMS.md) | Every number in the README and docs, with its evidence |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md) | Community files |
| [`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE) | The dual licence |
| [`.github/`](.github) | CI workflow (`ci.yml`) and Dependabot configuration |
| `.gitignore` | Git configuration |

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
- **CI:** hosted Actions are blocked for this private repository, so local runs
  of every CI job are saved in [`receipts/ci/`](receipts/ci).

## Citation

If you use PopGen in your research, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{popgen2026,
  title  = {PopGen: a seeded population simulator with reinforcement-learning environments},
  author = {{Skelf Labs}},
  url    = {https://github.com/skelf-labs/popgen},
  year   = {2026}
}
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and our
[Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately, as
described in [`SECURITY.md`](SECURITY.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution
intentionally submitted for inclusion in the work by you, as defined in the
Apache-2.0 license, shall be dual-licensed as above, without any additional
terms or conditions.
