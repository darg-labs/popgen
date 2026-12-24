# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Every number below has a row in [`CLAIMS.md`](CLAIMS.md).

## [Unreleased]

## [0.2.0] - 2026-12-24

### Added

- Documentation site at https://darg-labs.github.io/popgen/ (MkDocs Material, built with `--strict` and deployed to GitHub Pages by `docs.yml`): the README, `docs/`, `CLAIMS.md`, `CHANGELOG.md`, `ROADMAP.md` and `CONTRIBUTING.md` as pages, a Python API reference from the `popgen_gym` docstrings, and a Rust crates page; README docs badge and link.
- README and docs home: a "More from Darg Labs" section linking the sibling projects, their docs and the org discussions; the README links the integrations and the contributor track near the top.
- Colab quickstart notebook `examples/notebooks/quickstart.ipynb` (installs `popgen-gym` from GitHub with a minimal Rust toolchain, runs seeded Commute and SpatialReciprocity episodes with the shipped baselines and one PettingZoo episode), executed by the new `notebook.yml` workflow on changes, weekly and on demand; Colab badge in the README and on the docs quickstart.
- RLlib and CleanRL-style PPO examples (`examples/python/rllib_ppo.py`, `examples/python/cleanrl_ppo.py`, `docs/rl-libraries.md`): `ray.tune.register_env` for the single-agent IDs and for the PettingZoo `spatial_reciprocity_parallel_v0` through RLlib's `ParallelPettingZooEnv` with a shared policy, and a single-file PPO, all on development seeds only; pinned CPU lock `examples/python/requirements-rl.txt`; a CI job runs each for a few updates (plumbing only, no measured result).

### Changed

- `CITATION.cff` carries the release `version` and `date-released`, and `url` now points at the documentation site.

## [0.1.1] - 2026-12-24

A packaging and licensing release. The simulator, environments and results
are unchanged.

### Fixed

- Every crate and the `popgen-gym` sdist and wheel now carry both licence
  texts (`LICENSE-MIT`, `LICENSE-APACHE`); they carried neither.

### Changed

- README: the standard dual-licence wording; receipts, results and the trained
  policy weights follow the code licence.
- Dependencies: `tower-http` 0.7.1 for the API server
  ([#63](https://github.com/darg-labs/popgen/pull/63)); `smallvec`, `tracing` and
  `tracing-subscriber` patch updates (#61); `pixi.js`, `typescript`, `vite`,
  `astro` and `vue` updates in the frontends (#67). CI uses newer
  `actions/checkout`, `actions/setup-node` and `actions/setup-python`
  (#64, #65, #66).

## [0.1.0] - 2026-12-22

The initial public release. PopGen was developed in a private repository whose
history was squashed into this repository's first public commit, so this entry
summarises what the release can do rather than listing earlier commits.

### Added

- **Spatial RL environments** on a seeded road grid that the simulator runs
  itself, registered by `import popgen_gym`:
  - `Popgen/SpatialReciprocity-v0`: one focal agent among 31 scripted partners
    whose types cluster by district; it chooses where to go and whether to
    cooperate, and earns prisoner's-dilemma payoffs with whoever is within one
    block.
  - `Popgen/Commute-v0`: one commuter crossing a 7 × 7 grid in a rush hour of
    250 background commuters, rewarded for arriving by the deadline and
    penalised for congested roads. Its privileged oracle is the exact optimum,
    found by dynamic programming over the background loads.
- **Three original tasks**: `Popgen/Wellbeing-v0` (a focal agent's five needs
  among 63 heuristic agents), `Popgen/Reciprocity-v0` and
  `Popgen/ReciprocityCrowd-v0` (repeated prisoner's dilemma with scripted
  partners).
- **Held-out variants** for evaluation only (`SpatialReciprocityHeldout-v0`,
  `CommuteHeldout-v0`, `ReciprocityCrowdHeldout-v0`): larger irregular maps and
  unseen population mixes that refuse development and selection seeds; a test
  fails if training or selection code names them.
- **PettingZoo** `ParallelEnv` factories: `spatial_reciprocity_parallel_v0()`,
  `reciprocity_parallel_v0()` and `wellbeing_parallel_v0()`.
- **Seed splits** (develop on 0–999, select on 2000–2999, sealed benchmark
  1000–1029, sealed reserve 1030–1999), enforced by `test_sealed_seeds.py`.
- **Determinism**: a seed plus an action sequence replays byte-for-byte across
  instances and processes; tests check it.
- **Baselines** on the 30 sealed benchmark seeds, mean ± 95% CI, with paired
  tests (`benchmark.py --suite {core,spatial,heldout,parallel}`): random,
  non-learned heuristics and a privileged oracle on every task. Receipts in
  [`crates/popgen-gym/results/`](crates/popgen-gym/results). Headline: on
  SpatialReciprocity-v0, district-aware explore-then-commit scores
  903.0 ± 65.6 against 736.6 ± 66.0 for staying put with tit-for-tat, and the
  oracle leads it by +312.4 ± 26.5.
- **Learned agents** (PPO, Stable-Baselines3, CPU), with weights and training
  records in
  [`crates/popgen-gym/results/learned/`](crates/popgen-gym/results/learned):
  Commute-v0 (66.0 ± 5.1, tied with congestion-aware routing; 10.0 ± 31.1 held
  out) and SpatialReciprocity-v0
  ([#25](https://github.com/darg-labs/popgen/issues/25): 877.7 ± 78.5, not
  distinguishable from `district_aware`; 955.8 ± 61.6 held out). Training
  scripts `examples/python/train_commute_ppo.py` and
  `examples/python/train_spatial_ppo.py`; `benchmark.py --learned` evaluates
  any saved agent.
- An independent-PPO (parameter-sharing) baseline for
  `spatial_reciprocity_parallel_v0`
  ([#24](https://github.com/darg-labs/popgen/issues/24)): training script
  `examples/python/train_spatial_ippo.py`, actor and training record
  `results/learned/spatial_ippo_v0.{npz,json}`. On the sealed seeds, with
  every learner running it, it scores 705.7 ± 33.9: −167.0 ± 21.1 against
  `district_aware` (ahead on 0/30 seeds), with a cooperation rate of
  0.005 ± 0.002. Held out it scores 688.8 ± 33.1, −209.8 ± 30.3 against
  `district_aware`.
- A sealed-seed held-out PettingZoo factory on the SpatialReciprocityHeldout
  settings, run by `benchmark.py --suite parallel`.
- `benchmark.py --suite parallel --learned`: learned rows named after their
  file, and cooperation rate, paired fraction and ticks in the best district
  in the spatial tables.
- **The simulator**: a Rust workspace of agents with needs, emotions
  (PAD), Big Five personality and per-partner interaction memory, advanced by
  an actor-style scheduler; life systems (demographics, economy, mental
  health, crime, transport); an LLM decision tier (Ollama, or a deterministic
  `mock` provider) with tier routing and archetype batching.
- **The `popgen` CLI**: `run` (headless, live stats, resumable snapshots),
  `validate`, `generate` (world graphs) and `serve` (REST/WebSocket API with
  an embedded live viewer from `frontend/`), plus `experiment` sweeps over
  policies × seeds; a container image for the API server (`Dockerfile.api`).
- **Evidence and documentation**: [`CLAIMS.md`](CLAIMS.md), a ledger of every
  number with its file, command, commit and hardware, checked by
  `test_claims.py`; the environment contract
  ([`docs/environment.md`](docs/environment.md)), baselines
  ([`docs/baselines.md`](docs/baselines.md)) and simulator docs; local CI logs
  from before hosted CI and Ollama registry digests in
  [`receipts/`](receipts); a pinned Python environment
  (`crates/popgen-gym/uv.lock`, checked in CI).
- **Project files**: README with an animated Commute episode, a roadmap with
  one issue per line, `CITATION.cff`, contributing guide, code of conduct and
  a security policy; dual MIT / Apache-2.0 licence.

### Changed

- Time handling moved from `chrono` to `jiff` and storage from `sled` to
  `redb` ([#37](https://github.com/darg-labs/popgen/issues/37)). Timestamp
  text forms, the WAL and snapshot file formats and every baseline CSV are
  unchanged (all four suites re-run byte-identical).
- **Breaking: databases written by sled can no longer be read.** The
  `popgen-persist` database is now one redb file, `<path>/db/popgen.redb`.
  A directory written by the earlier sled-based store is not readable by the
  new backend; `Database::open` refuses it with an explicit error rather than
  starting empty. Move the old directory away before upgrading; WAL and
  snapshot files are unaffected.
  `PersistError::Sled(sled::Error)` is now
  `PersistError::Database(redb::Error)`; `SledDatabase` remains as a
  deprecated alias of `popgen_persist::Database`.

### Security

- `cargo deny check advisories` runs in CI alongside the licence check, and
  passes after the dependency swap above, which removed three unmaintained
  crates (`chrono`, RUSTSEC-2026-0543; `fxhash`, RUSTSEC-2025-0057; `instant`,
  RUSTSEC-2024-0384) ([#37](https://github.com/darg-labs/popgen/issues/37)).
- OpenSSF Scorecard workflow (`.github/workflows/scorecard.yml`), publishing
  results to scorecard.dev and code scanning.
- CodeQL analysis of the Rust, Python, TypeScript and workflow code
  (`.github/workflows/codeql.yml`).
- Every GitHub Action is pinned to a full commit SHA; workflows default to
  read-only tokens; Dependabot also watches the Python lockfile.
- Vulnerabilities are reported privately through GitHub private vulnerability
  reporting ([`SECURITY.md`](SECURITY.md)).

[Unreleased]: https://github.com/darg-labs/popgen/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/darg-labs/popgen/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/darg-labs/popgen/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/darg-labs/popgen/releases/tag/v0.1.0
