# Claim ledger

Every number in [`README.md`](README.md) and [`docs/`](docs), with the file
that proves it, the command that regenerates it, the commit it came from and
the hardware it ran on. A number that is not here should not be in the docs.

> **About the commit hashes below.** PopGen was developed in a private
> repository whose history was squashed into this repository's first public
> commit. Hashes cited here (and in `receipts/` and result-file headers) name
> commits in that development history; they are kept as recorded, not
> rewritten. Every result can be regenerated from the public code with the
> command in its row, and the byte checks in CI confirm the committed baseline
> files still reproduce.

- **Baseline results.** The committed run is
  [`crates/popgen-gym/results/baselines_v0.md`](crates/popgen-gym/results/baselines_v0.md)
  (tables, paired tests) and
  [`baselines_v0.csv`](crates/popgen-gym/results/baselines_v0.csv) (one row
  per task × policy × seed). Its header records the commit, date, Python
  version and CPU. Regenerate with:

  ```bash
  pip install ./crates/popgen-gym
  python crates/popgen-gym/benchmark.py --seeds 30 --jobs 4
  ```

  The tables were first generated at `e56bb19` (2026-12-14). On 2026-12-17
  the run was repeated at `f23f2aa` on the hardware below: the CSV was
  byte-identical and only the header changed.
  [`test_claims.py`](crates/popgen-gym/python/tests/test_claims.py) fails if
  any "mean ± CI" in the README, `docs/baselines.md` or `docs/environment.md`
  is missing from `baselines_v0.md`.
- **Spatial, held-out and parallel results.** Committed runs
  [`baselines_spatial_v0.md`](crates/popgen-gym/results/baselines_spatial_v0.md),
  [`baselines_heldout_v0.md`](crates/popgen-gym/results/baselines_heldout_v0.md)
  (both at `7a8e4cf`, 2026-12-21; regenerated at `25c35ef` on 2026-12-22 to
  add the SpatialReciprocity learned rows, every earlier row byte-identical)
  and
  [`baselines_parallel_v0.md`](crates/popgen-gym/results/baselines_parallel_v0.md)
  (at `40c4e31`; regenerated at `5e3017b` on 2026-12-22 to add the held-out
  factory, the learned rows and the spatial columns, every earlier field
  byte-identical), each with a per-seed CSV of the same name. Regenerate with
  `benchmark.py --suite {spatial,heldout,parallel} --seeds 30` (add
  `--learned crates/popgen-gym/results/learned/commute_ppo_v0.npz --learned
  crates/popgen-gym/results/learned/spatial_ppo_v0.npz` for the learned rows). `test_claims.py` checks every "mean ± CI" in the README and
  docs against the union of all `baselines_*v0.md` files and checks that
  this ledger cites each of them.
- **Learned agent.** Weights
  [`commute_ppo_v0.npz`](crates/popgen-gym/results/learned/commute_ppo_v0.npz)
  and training record
  [`commute_ppo_v0.json`](crates/popgen-gym/results/learned/commute_ppo_v0.json)
  (hyperparameters, 600k steps, selection curve on seeds 2000–2099),
  produced by `python examples/python/train_commute_ppo.py` at `8418d1a`
  (script as committed at `7a8e4cf`), 747.4 s wall-clock on the hardware
  below, CPU only. Its sealed-seed scores are the `learned` rows of the
  spatial and held-out results.
- **Baseline hardware.** 12th Gen Intel Core i9-12950HX (24 logical CPUs),
  Linux x86-64, Python 3.12.14, 4 worker processes, as recorded in the
  results header. The values do not depend on the hardware; the timing does.
- **CI.** GitHub Actions runs [`ci.yml`](.github/workflows/ci.yml) on every
  push to `main`. Before hosted CI was available, local runs of every job
  were saved in [`receipts/ci/`](receipts/ci).

## README

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| SpatialReciprocity: `district_aware` 903.0 ± 65.6 vs `stay_tft` 736.6 ± 66.0 (paired +166.4 ± 101.5, 19/30) vs random 604.1 ± 23.7; oracle 1215.4 ± 41.9, +312.4 ± 26.5 (30/30) (headline) | `baselines_spatial_v0.md`, SpatialReciprocity table, "Heuristic gap" and "Headroom" lines | `benchmark.py --suite spatial` | `7a8e4cf` | i9-12950HX, Linux x86-64 |
| Commute: random -143.6 ± 18.6, shortest-path -4.0 ± 34.5, congestion-aware 62.1 ± 5.9, oracle 74.5 ± 2.2; +66.1 ± 34.1 (21/30); headroom +12.4 ± 4.8 (27/30) (headline) | `baselines_spatial_v0.md`, Commute table and its lines | `benchmark.py --suite spatial` | `7a8e4cf` | i9-12950HX, Linux x86-64 |
| Commute oracle is the exact optimum (an upper bound) | dynamic programming over (intersection, tick) on the precomputed exogenous background loads, `crates/popgen-env/src/commute.rs`; tests `oracle_value_is_the_return_it_achieves_and_beats_free_flow_routing` and `test_commute_oracle_is_optimal_and_attains_its_value` | `cargo test -p popgen-env`; `pytest crates/popgen-gym/python/tests/test_spatial.py` | `59599a3` | any |
| Held-out rows: SpatialReciprocityHeldout, CommuteHeldout, ReciprocityCrowdHeldout (every cell); +272.8 ± 56.9 (30/30), +84.6 ± 42.8, +94.4 ± 19.7, +29.3 ± 14.2, +126.8 ± 12.7 | `baselines_heldout_v0.md` | `benchmark.py --suite heldout` | `7a8e4cf` | i9-12950HX, Linux x86-64 |
| PPO: 66.0 ± 5.1 on Commute-v0, +3.9 ± 6.1 vs congestion-aware (p = 0.21); 10.0 ± 31.1 held out, −25.6 ± 32.6 (p = 0.12) | `learned` rows of `baselines_spatial_v0.md` and `baselines_heldout_v0.md` | `benchmark.py --suite spatial/heldout --learned ...npz` | `7a8e4cf` | i9-12950HX, Linux x86-64 |
| SpatialReciprocity PPO: 877.7 ± 78.5, −25.3 ± 63.4 vs `district_aware` (p = 0.42, 19/30); held out 955.8 ± 61.6, −22.4 ± 63.8 (p = 0.48); cooperation rate 0.000; 146.6 ± 47.3 ticks in the best district | `learned` rows of the SpatialReciprocity tables in `baselines_spatial_v0.md` and `baselines_heldout_v0.md` | `benchmark.py --suite spatial --seeds 30 --jobs 4 --learned crates/popgen-gym/results/learned/commute_ppo_v0.npz --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz` (and `--suite heldout`, same flags) | `25c35ef` | i9-12950HX, Linux x86-64, Python 3.12.14, numpy 2.5.5, gymnasium 1.4.0 |
| SpatialReciprocity PPO trained for 2 × 1M steps in 803 s on CPU (4 torch threads), dev seeds for training, selection seeds 2000–2099 for run and checkpoint (entropy 0.01, 700k steps, selection mean 923.4) | [`results/learned/spatial_ppo_v0.json`](crates/popgen-gym/results/learned/spatial_ppo_v0.json) (curves, versions: torch 2.16.0+cpu, stable-baselines3 2.9.2, gymnasium 1.4.0, numpy 2.5.5; `script_sha256` of the training script) and [`spatial_ppo_v0.npz`](crates/popgen-gym/results/learned/spatial_ppo_v0.npz) | `python examples/python/train_spatial_ppo.py --steps 1000000` | trained from `ea7cb35`, a local commit of the script later rebased unchanged (same `script_sha256`) as `25c35ef` | i9-12950HX (24 logical CPUs), Linux x86-64, shared |
| PPO trained for 600k steps in 12.5 minutes on CPU, dev seeds for training, selection seeds 2000–2099 for the checkpoint | `results/learned/commute_ppo_v0.json`; 747.4 s wall-clock measured by the training script | `python examples/python/train_commute_ppo.py` | `8418d1a` | i9-12950HX, Linux x86-64 |
| PettingZoo: spatial_reciprocity_parallel_v0 oracle +131.9 ± 14.5 over `district_aware` | `baselines_parallel_v0.md` | `benchmark.py --suite parallel` | `40c4e31`; rows re-generated byte-identical (every earlier field) at `5e3017b` on 2026-12-22 | i9-12950HX, Linux x86-64 |
| Independent PPO on spatial_reciprocity_parallel_v0 (#24), sealed seeds, every learner running it: 705.7 ± 33.9; −167.0 ± 21.1 vs `district_aware` (p = 4.3e-16, ahead on 0/30); +56.6 ± 22.7 vs random; cooperation rate 0.005 ± 0.002; 136.0 ± 20.3 ticks in the best district (`district_aware` 196.9 ± 28.6). Four copies of the single-agent PPO (#25): 682.3 ± 41.8, cooperation 0.000 ± 0.000; IPPO − single-agent PPO +23.4 ± 25.2 (p = 0.068, 18/30) | `spatial_ippo_v0` and `spatial_ppo_v0` rows and the "Learned" lines of the `spatial_reciprocity_parallel_v0()` table in [`baselines_parallel_v0.md`](crates/popgen-gym/results/baselines_parallel_v0.md) / `.csv` | `python crates/popgen-gym/benchmark.py --suite parallel --seeds 30 --jobs 4 --learned crates/popgen-gym/results/learned/spatial_ippo_v0.npz --learned crates/popgen-gym/results/learned/spatial_ppo_v0.npz`; evaluated once on the sealed seeds (a second, formatting-only run gave a byte-identical CSV) | evaluated at `5e3017b` | i9-12950HX (24 logical CPUs), Linux x86-64, Python 3.12.14, numpy 2.5.5, gymnasium 1.4.0, pettingzoo 1.28.0, 4 worker processes |
| Held-out parallel factory (SpatialReciprocityHeldout settings, 4 learners + 44 background): random 613.0 ± 19.0, `stay_tft` 754.1 ± 19.4, `district_aware` 898.6 ± 9.4, oracle 951.0 ± 10.4 (+52.4 ± 6.6); IPPO 688.8 ± 33.1, −209.8 ± 30.3 vs `district_aware` (0/30); single-agent PPO 685.0 ± 37.8; IPPO − PPO +3.8 ± 33.0 (p = 0.82) | `spatial_reciprocity_heldout_parallel_v0()` table in `baselines_parallel_v0.md`; factory in `popgen_gym/heldout.py`, sealed-only and API checks in `test_heldout.py` | same command | `5e3017b` | same |
| IPPO trained for 2 × 2M learner-steps (2 × 500k joint steps; entropy 0.01 and 0.05) in 684.2 s on CPU (4 torch threads), DEV seeds for training, selection seeds 2000–2099 for run and checkpoint with every learner running it (entropy 0.01, 2M learner-steps, the last checkpoint; selection mean 715.2 vs `district_aware` 890.7); selection-seed cooperation with other learners 0.0 at 15 of 16 checkpoints (0.0004 at the other) | [`results/learned/spatial_ippo_v0.json`](crates/popgen-gym/results/learned/spatial_ippo_v0.json) (curves, hyperparameters, versions, `script_sha256`) and [`spatial_ippo_v0.npz`](crates/popgen-gym/results/learned/spatial_ippo_v0.npz) | `python examples/python/train_spatial_ippo.py --out crates/popgen-gym/results/learned/spatial_ippo_v0` | `4ae3807` | i9-12950HX (24 logical CPUs), Linux x86-64, shared; Python 3.12.14, torch 2.16.0+cpu, stable-baselines3 2.9.2, gymnasium 1.4.0, pettingzoo 1.28.0, numpy 2.5.5 |
| Environment table, spatial rows: 6 × 6 grid, 4 districts, 31 partners, radius one block, 300 ticks; 7 × 7 grid, 250 commuters, rewards −1/tick, −load/capacity, +100, −2 per tick late; held-out changes (8 × 8, 47; 9 × 9, 375; 47 partners, 400 ticks) | `popgen_gym/tasks.py`, `popgen_gym/heldout.py`, [`environment.md`](docs/environment.md#spatialreciprocity); `check_env` on every ID | `pytest crates/popgen-gym/python/tests` | `1109722` | any |
| Animation: dev seed 4, shortest-path arrives at tick 47, oracle at tick 18 | a recorded episode rendered by `examples/python/render_commute_svg.py` into `docs/assets/commute.svg` | `python examples/python/render_commute_svg.py` | `8418d1a` | any |
| Quickstart output: arrived at tick 23 (deadline 24), return 75.2 | `examples/python/quickstart.py` on dev seed 7; CI runs it, `test_readme.py` checks the README copy | `python examples/python/quickstart.py` | this commit | any |
| Original IDs unchanged by the spatial work | re-running `benchmark.py` (core suite) at `7a8e4cf` gave a byte-identical `baselines_v0.csv` | benchmark | `7a8e4cf` | i9-12950HX, Linux x86-64 |
| Results unchanged by the dependency swap (`chrono` → `jiff`, `sled` → `redb`, issue #37) | re-running all four suites with `--seeds 30 --jobs 4` (core; `--suite spatial` and `--suite heldout` with `--learned crates/popgen-gym/results/learned/commute_ppo_v0.npz`; `--suite parallel`) into a scratch `--out-dir` gave `baselines_v0.csv`, `baselines_spatial_v0.csv`, `baselines_heldout_v0.csv` and `baselines_parallel_v0.csv` byte-identical to the committed files (`cmp`); the `.md` files differed only in their header line; `pytest crates/popgen-gym/python/tests` (determinism tests included) passed | benchmark; `pytest crates/popgen-gym/python/tests` | `420b830` | i9-12950HX, Linux x86-64, Python 3.12.14, numpy 2.5.5, gymnasium 1.4.0, pettingzoo 1.28.0, Rust 1.97.1 |
| Reciprocity: tit-for-tat 484.5 ± 4.4 vs random 319.9 ± 7.7; paired +164.7 ± 8.0, 30/30 seeds | `baselines_v0.md`, `Popgen/Reciprocity-v0` table and its "Discrimination" line | benchmark (above) | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Reciprocity: oracle 546.4 ± 5.4, +61.9 ± 3.3 over tit-for-tat, ahead on 30/30 seeds | same table, `oracle (privileged)` row and "Headroom" line | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Every cell of the original-tasks Results table (random, best heuristic, oracle × 3 tasks) | `baselines_v0.md`; checked by `test_claims.py` | benchmark; `pytest crates/popgen-gym/python/tests/test_claims.py` | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Random vs best heuristic, paired: +56.9 ± 4.4, +164.7 ± 8.0, +146.8 ± 13.9, each on 30/30 seeds | the three "Discrimination" lines in `baselines_v0.md` | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| ReciprocityCrowd: oracle +80.3 ± 12.7 over always-defect | `baselines_v0.md`, ReciprocityCrowd "Headroom" line | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| 30 seeds, 1000–1029, mean ± 95% CI (Student t) | header of `baselines_v0.md`; `stats.py` | benchmark | `e56bb19`, re-run `f23f2aa` | — |
| Wellbeing return ceiling 300 | reward is the mean of five needs in [0, 1] per tick over a 300-tick horizon ([`environment.md`](docs/environment.md#wellbeing)) | — | — | — |
| Seed splits 0–999 / 1000–1029 / 1030–1999 / 2000–2999 | `popgen_gym/seeds.py`; enforced by `test_sealed_seeds.py` | `pytest crates/popgen-gym/python/tests/test_sealed_seeds.py` | `e56bb19`, re-run `f23f2aa` | any |
| Environment table: 1 focal + 63 / 7 / 31 agents; horizons 300 / 200 / 300; payoffs T=5, R=3, P=1, S=0 | task parameters in `crates/popgen-gym/python/popgen_gym/tasks.py` and `crates/popgen-env`; [`environment.md`](docs/environment.md#environment-ids) | read the code; `pytest crates/popgen-gym/python/tests` (`check_env` on every ID) | `e56bb19`, re-run `f23f2aa` | any |
| Rust 1.90 or newer; Python 3.10–3.13 | CI matrix (Python 3.10, 3.13) and toolchain 1.100 in the CI log; Rust 1.90 is the stated minimum and is **not built in CI** | CI | `e56bb19`, re-run `f23f2aa` | CI log host |
| Wellbeing headroom over `most_urgent` at most 56.9 | ceiling 300 minus 243.1 | — | — | — |
| "100K-agent runs" | Listed as **not yet implemented / not validated** (Status table); no result is claimed | — | — | — |

## docs/

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| Every "mean ± CI" in [`docs/baselines.md`](docs/baselines.md) (sim heuristic +17.5 ± 4.0 below `most_urgent`, greedy −9.6 ± 3.5, prober −69.6 ± 7.4, always-cooperate −7.2 ± 18.6, ...) | `baselines_v0.md`, the paired columns of each table; checked by `test_claims.py` | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Per-partner-type returns (145.0 vs 87.0; 48.0 vs 171.6; 354.3 vs 212.6; 270.2 vs 253.5; 126.1 vs 206.4) | `baselines_v0.md`, the "Return by partner type" tables | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| p = 0.44 for always-cooperate vs random on ReciprocityCrowd | `baselines_v0.md`, ReciprocityCrowd table | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Holding every need at 1.0 takes 25% `sleep`, 16% `talk`, 30% `work` | Derived by hand from the decay and effect constants in [`environment.md`](docs/environment.md#wellbeing); a calculation, not a run | — | — | — |
| About 28 meetings per partner (Reciprocity), about 10 (Crowd); 64-interaction memory window | Task parameters (200 ticks, 7 partners; 300 ticks, 31 partners) and the runtime's history window in `crates/popgen-runtime` | read the code | `e56bb19`, re-run `f23f2aa` | — |
| Reproduction time (1.7 s on 4 processes) | 1.7 s wall-clock measured at `f23f2aa` on 4 processes (the earlier "about 20 s" was on an unrecorded machine); `docs/baselines.md` now gives the measured figure | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| A second build (`maturin develop`) gave a byte-identical CSV | Statement from the original run at `e56bb19`; re-confirmed by the rerun above | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Spatial, held-out, learned and PettingZoo sections (every "mean ± CI", on-time rates 0.37 ± 0.18 / 0.50 ± 0.19 / 0.53 ± 0.19, 206.1 ± 25.7 ticks in the best district, +90.1 ± 37.4) | `baselines_spatial_v0.md`, `baselines_heldout_v0.md`, `baselines_parallel_v0.md`; checked by `test_claims.py` | `benchmark.py --suite ...` | `7a8e4cf`, `40c4e31` | i9-12950HX, Linux x86-64 |
| Planned-design numbers in [`dsl-reference.md`](docs/dsl-reference.md), [`deployment.md`](docs/deployment.md) and [`architecture.md`](docs/architecture.md) (cluster sizes, rates, example model names) | Design targets and configuration examples for features that are not yet implemented; no result is claimed | — | — | — |
