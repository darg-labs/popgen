# Claim ledger

Every number in [`README.md`](README.md) and [`docs/`](docs), with the file
that proves it, the command that regenerates it, the commit it came from and
the hardware it ran on. A number that is not here should not be in the docs.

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
- **Baseline hardware.** 12th Gen Intel Core i9-12950HX (24 logical CPUs),
  Linux x86-64, Python 3.12.14, 4 worker processes, as recorded in the
  results header. The values do not depend on the hardware; the timing does.
- **CI.** Hosted Actions are blocked for this private repository, so the
  local run of every CI job is the evidence: [`receipts/ci/`](receipts/ci).

## README

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| Reciprocity: tit-for-tat 484.5 ± 4.4 vs random 319.9 ± 7.7; paired +164.7 ± 8.0, 30/30 seeds (headline) | `baselines_v0.md`, `Popgen/Reciprocity-v0` table and its "Discrimination" line | benchmark (above) | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Reciprocity: oracle 546.4 ± 5.4, +61.9 ± 3.3 over tit-for-tat, ahead on 30/30 seeds (headline) | same table, `oracle (privileged)` row and "Headroom" line | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Every cell of the Results table (random, best heuristic, oracle × 3 tasks) | `baselines_v0.md`; checked by `test_claims.py` | benchmark; `pytest crates/popgen-gym/python/tests/test_claims.py` | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| Random vs best heuristic, paired: +56.9 ± 4.4, +164.7 ± 8.0, +146.8 ± 13.9, each on 30/30 seeds | the three "Discrimination" lines in `baselines_v0.md` | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| ReciprocityCrowd: oracle +80.3 ± 12.7 over always-defect | `baselines_v0.md`, ReciprocityCrowd "Headroom" line | benchmark | `e56bb19`, re-run `f23f2aa` | i9-12950HX, Linux x86-64 |
| 30 seeds, 1000–1029, mean ± 95% CI (Student t) | header of `baselines_v0.md`; `stats.py` | benchmark | `e56bb19`, re-run `f23f2aa` | — |
| Wellbeing return ceiling 300 | reward is the mean of five needs in [0, 1] per tick over a 300-tick horizon ([`environment.md`](docs/environment.md#wellbeing)) | — | — | — |
| Seed splits 0–999 / 1000–1029 / 1030–1999 / 2000–2999 | `popgen_gym/seeds.py`; enforced by `test_sealed_seeds.py` | `pytest crates/popgen-gym/python/tests/test_sealed_seeds.py` | `e56bb19`, re-run `f23f2aa` | any |
| Environment table: 1 focal + 63 / 7 / 31 agents; horizons 300 / 200 / 300; payoffs T=5, R=3, P=1, S=0 | task parameters in `crates/popgen-gym/python/popgen_gym/tasks.py` and `crates/popgen-env`; [`environment.md`](docs/environment.md#environment-ids) | read the code; `pytest crates/popgen-gym/python/tests` (`check_env` on every ID) | `e56bb19`, re-run `f23f2aa` | any |
| Rust 1.90 or newer; Python 3.10–3.13 | CI matrix (Python 3.10, 3.13) and toolchain 1.100 in the CI log; Rust 1.90 is the stated minimum and is **not built in CI** | CI | `e56bb19`, re-run `f23f2aa` | CI log host |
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
| Planned-design numbers in [`dsl-reference.md`](docs/dsl-reference.md), [`deployment.md`](docs/deployment.md) and [`architecture.md`](docs/architecture.md) (cluster sizes, rates, example model names) | Design targets and configuration examples for features that are not yet implemented; no result is claimed | — | — | — |
