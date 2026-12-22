# Contributing to PopGen

Thank you for your interest in contributing to PopGen! This document provides guidelines and information for contributors.

PopGen is a [Darg Labs](https://github.com/darg-labs) project. Work is
planned in [`ROADMAP.md`](ROADMAP.md) and on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1); every
item there has an issue you can pick up.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Start here: tests in three commands

You need a [Rust toolchain](https://rustup.rs) and Python 3.10–3.13.

```bash
python -m venv .venv && . .venv/bin/activate
pip install "./crates/popgen-gym[test]"              # builds the Rust extension
cargo test --workspace && python -m pytest -q crates/popgen-gym/python/tests
```

## Where to start

- **First contribution:** the [`good first issue`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  list. Each one names the files, functions and tests involved and is sized
  to finish in under two hours to about a day.
- **Something bigger:** [`help wanted`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22), and the
  [`ROADMAP.md`](ROADMAP.md) lines marked Now.
- **By track** (every issue has exactly one `track:` label):
  [`track: spatial-sim`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22track%3A+spatial-sim%22) (environments, the
  city and population, the API and viewers),
  [`track: benchmarks-and-data`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22track%3A+benchmarks-and-data%22)
  (baselines, statistics, sealed evaluation),
  [`track: robot-learning`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22track%3A+robot-learning%22) (learners and
  training studies) and
  [`track: robotics-integration`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22track%3A+robotics-integration%22)
  (ROS 2, MCAP and robotics tooling).
- The same issues are on the lab-wide
  [Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1),
  filterable by area, size and priority.

## Picking up an issue

- Size labels: `size: S` is under two hours, `size: M` about a day,
  `size: L` several days or open-ended.
- **Claim it by commenting on the issue** ("I'd like to take this"), so two
  people do not do the same work.
- For anything larger than the issue describes, say what you plan in the
  issue before writing much code.

## The quality bar

PopGen's results are meant to be checked, not trusted. A PR that adds or
changes a number must keep these properties:

- **Receipts.** Every reported number comes from a committed script and a
  committed output under `crates/popgen-gym/results/` (or `receipts/`), with
  the commit, date and hardware in its header.
- **Sealed seeds stay sealed.** Seeds 1000–1999 and the `*Heldout-v0`
  environments are run only by `crates/popgen-gym/benchmark.py`. Develop and
  train on DEV seeds (0–999) and select checkpoints, hyper-parameters or
  prompts on SELECTION seeds (2000–2999), through `popgen_gym.seeds`.
  `test_sealed_seeds.py` enforces this; do not weaken it.
- **A CLAIMS row for every number.** A number in the README or `docs/` needs
  a row in [`CLAIMS.md`](CLAIMS.md) naming its evidence, command, commit and
  hardware; `test_claims.py` checks that every "mean ± CI" is in a results
  file.
- **"What doesn't work yet" stays honest.** If your change fixes a listed
  limitation, update the README section; if it introduces one, add it.
- **Rewards are computed by the simulator**, never by a model; a `-vN` ID's
  trajectories never change (bump the version instead).

## Pull requests

- Keep PRs small and focused: one issue, one PR where possible.
- CI must be green: `cargo fmt`, `cargo clippy -D warnings`, the workspace
  tests, the Python tests on 3.10 and 3.13, and the web and frontend builds.
- Link the issue (`Fixes #N`) and say how you tested the change.
- No contributor licence agreement and no DCO sign-off: by opening a PR you
  agree that your contribution is licensed under the repository licence
  (MIT OR Apache-2.0, see [License](#license)).

## How to Contribute

### Reporting Bugs

Before creating a bug report, please check existing issues to avoid duplicates. When filing a bug report, include:

- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Your environment (OS, Rust version, Python version, PopGen commit)
- Relevant scenario files (with API keys and other sensitive data removed)
- Any error messages or logs

Security issues go through [private vulnerability reporting](SECURITY.md), not public issues.

### Suggesting Features

Feature requests are welcome. Please provide:

- A clear description of the feature
- The problem it solves or use case it enables
- Any implementation ideas you have

### Pull Requests

1. **Fork the repository** and create your branch from `main`
2. **Follow the code style** (see below)
3. **Add tests** for new functionality
4. **Update documentation** as needed
5. **Ensure all tests pass** before submitting
6. **Write a clear PR description** explaining your changes

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/popgen.git
cd popgen

# Build the workspace
cargo build --workspace

# Run tests
cargo test --workspace

# Lint (CI uses -D warnings)
cargo clippy --workspace --all-targets -- -D warnings

# Format code
cargo fmt

# Check that the example scenarios parse
cargo run -p popgen-cli -- validate examples/*/scenario.toml
```

### Python / RL environment

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin "./crates/popgen-gym[test]"
maturin develop -m crates/popgen-gym/Cargo.toml --profile pyext   # rebuild after Rust changes
python -m pytest -q crates/popgen-gym/python/tests                 # check_env, parallel_api_test, determinism, README
python examples/python/quickstart.py                               # must match the README quickstart
python crates/popgen-gym/benchmark.py --seeds 2 --horizon 30 --out-dir /tmp/bench   # smoke run
python crates/popgen-gym/benchmark.py --suite spatial --seeds 2 --out-dir /tmp/bench # spatial smoke run
```

Changes that alter trajectories for a fixed seed and action sequence (task
parameters, observation or reward definitions, simulator dynamics on the code
path the environments use) must bump the Gymnasium env version (`ENV_VERSION`
in `crates/popgen-gym/python/popgen_gym/tasks.py`), update
`docs/environment.md` and regenerate `docs/baselines.md` with
`crates/popgen-gym/benchmark.py`.

Good first contributions: a new baseline policy evaluated with `benchmark.py`,
an additional determinism or replay test, or a new task with measured
baselines. See the [`good first issue`](https://github.com/darg-labs/popgen/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
list for scoped ones.

### Web frontends

```bash
cd web && npm ci && npm run build        # Astro site
cd frontend && npm ci && npm run build   # simulation viewer embedded by `popgen serve`
```

## Code Style

### Rust Guidelines

- Follow standard Rust naming conventions
- Use `cargo fmt` before committing
- Address all `cargo clippy` warnings
- Write documentation comments for public APIs
- Keep functions focused and reasonably sized

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in present tense (e.g., "Add", "Fix", "Update")
- Reference issue numbers when applicable

Example:
```
Add a wellbeing task with a shared-resource constraint

Registers Popgen/WellbeingScarcity-v0 and adds its baselines to
docs/baselines.md.

Fixes #123
```

### Testing

- Write unit tests for new functionality
- Include integration tests for complex features
- Use descriptive test names that explain what is being tested
- Tests must not need network access, GPUs, API keys or a running LLM; use
  the `mock` LLM provider

## Project Structure

```
popgen/
├── crates/
│   ├── popgen-core      # Agent types, cognitive model, plugin traits
│   ├── popgen-runtime   # Tick scheduler, actors, event bus, decision tiers
│   ├── popgen-llm       # LLM providers (Ollama, mock), batching, cache
│   ├── popgen-dsl       # DSL crate (placeholder; not yet implemented)
│   ├── popgen-world     # Graph-based world, layouts, pathfinding
│   ├── popgen-systems   # Life systems (demographics, economy, health, crime, ...)
│   ├── popgen-persist   # Embedded database (redb), WAL, snapshots
│   ├── popgen-cluster   # Cluster protocol and regions (worker/coordinator not yet implemented)
│   ├── popgen-api       # REST/WebSocket API server
│   ├── popgen-cli       # `popgen` command-line interface
│   ├── popgen-env       # Reset/step core for the RL environments (incl. spatial tasks)
│   └── popgen-gym       # Python package: Gymnasium and PettingZoo environments
├── docs/                # Architecture, environment contract, baselines
├── examples/            # Scenario files, the Python quickstart, render and training scripts
├── frontend/            # Simulation viewer (Vite + PixiJS)
└── web/                 # Project website (Astro)
```

## Review Process

1. All PRs require at least one maintainer review
2. CI checks must pass (build, clippy, tests, Python env checks, licences, web and frontend builds)
3. Changes may require documentation updates
4. Large changes should be discussed in an issue first

## Getting Help

- Open an issue for bugs or feature discussions
- Check existing documentation and issues first
- Be patient and respectful in all interactions

## License

PopGen is dual-licensed under the MIT License and the Apache License 2.0, at
your option. Unless you explicitly state otherwise, any contribution you
intentionally submit for inclusion in PopGen, as defined in the Apache-2.0
license, shall be dual-licensed as above, without any additional terms or
conditions.
