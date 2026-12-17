"""Baseline benchmark for the registered Popgen/* tasks.

Runs every reference policy in :mod:`popgen_gym.policies` on each registered
task over a fixed set of seeds and writes:

- ``baselines_v0.csv``: one row per (task, policy, seed), the raw data;
- ``baselines_v0.md``: mean +/- 95% CI (Student t over seeds), paired
  differences against random and against the best non-privileged heuristic,
  headroom to the privileged reference where one exists, and a
  discrimination verdict per task.

Every policy sees the same seeds. The policy's own RNG (used only by
``random``) is seeded with the episode seed.

    pip install ./crates/popgen-gym
    python crates/popgen-gym/benchmark.py --seeds 30 --jobs 8
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import popgen_gym
from popgen_gym import TASKS, env_id, make_env
from popgen_gym.policies import PRIVILEGED, policies_for
from popgen_gym.stats import mean_ci, paired_test

RESULTS_DIR = Path(__file__).parent / "results"
FIELDS = [
    "task", "env_id", "policy", "seed", "steps", "return", "mean_reward",
    "coop_rate", "final_focal_mean_need", "background_mean_need",
    "ret_grim_trigger", "ret_wsls", "ret_always_defect", "ret_always_cooperate",
    "n_grim_trigger", "n_wsls", "n_always_defect", "n_always_cooperate",
]
IPD_TYPES = ["grim_trigger", "wsls", "always_defect", "always_cooperate"]


def run_one(task: str, policy_name: str, seed: int, horizon: int | None = None) -> dict:
    overrides = {} if horizon is None else {"horizon": horizon}
    env = make_env(task, **overrides)
    family = TASKS[task]["task"]
    policy = policies_for(family)[policy_name]
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total, steps, coop, done = 0.0, 0, 0, False
    by_type: Counter = Counter()
    while not done:
        ptype = env.privileged_partner_type() if family == "reciprocity" else None
        a = policy(env, obs, rng)
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        coop += int(a == 0)
        if ptype is not None:
            by_type[ptype] += r
        done = term or trunc
    row = {
        "task": task,
        "env_id": env_id(task),
        "policy": policy_name,
        "seed": seed,
        "steps": steps,
        "return": round(total, 6),
        "mean_reward": round(total / steps, 6),
        "coop_rate": round(coop / steps, 6) if family == "reciprocity" else "",
        "final_focal_mean_need": round(info["focal_mean_need"], 6),
        "background_mean_need": round(info["background_mean_need"], 6),
    }
    counts = Counter(env.background_types()) if family == "reciprocity" else Counter()
    for t in IPD_TYPES:
        row[f"ret_{t}"] = round(by_type[t], 6) if family == "reciprocity" else ""
        row[f"n_{t}"] = counts[t] if family == "reciprocity" else ""
    return row


def run_cell(task: str, policy: str, seeds: list[int], horizon: int | None) -> list[dict]:
    return [run_one(task, policy, s, horizon) for s in seeds]


def fmt(mu: float, ci: float, digits: int = 1) -> str:
    return f"{mu:.{digits}f} ± {ci:.{digits}f}"


def summarize(rows: list[dict], seeds: list[int], tasks: list[str]) -> str:
    out = [
        f"Mean ± 95% CI (Student t) of the episode return over n = {len(seeds)} seeds "
        f"({seeds[0]}–{seeds[-1]}) per cell. Paired differences use the same seeds.",
        "",
    ]
    for task in tasks:
        family = TASKS[task]["task"]
        names = list(policies_for(family))
        sel = {p: sorted((r for r in rows if r["task"] == task and r["policy"] == p),
                         key=lambda r: r["seed"]) for p in names}
        ret = {p: [float(r["return"]) for r in sel[p]] for p in names}
        heur = [p for p in names if p != "random" and p not in PRIVILEGED]
        best = max(heur, key=lambda p: statistics.fmean(ret[p]))
        horizon = sel[names[0]][0]["steps"]
        out.append(f"### {env_id(task)} ({popgen_gym.DIFFICULTY[task]}, horizon {horizon})\n")
        cols = ["policy", "return", "per tick", "vs random (paired)", f"vs {best} (paired)"]
        if family == "reciprocity":
            cols.append("cooperation rate")
        else:
            cols.append("final mean need")
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "---|" * len(cols))
        for p in names:
            mu, ci = mean_ci(ret[p])
            per = mean_ci([x / horizon for x in ret[p]])
            vr = paired_test(ret[p], ret["random"]) if p != "random" else None
            vb = paired_test(ret[p], ret[best]) if p != best else None
            extra_key = "coop_rate" if family == "reciprocity" else "final_focal_mean_need"
            ex = mean_ci([float(r[extra_key]) for r in sel[p]])
            label = f"{p} (privileged)" if p in PRIVILEGED else p
            cells = [
                label,
                fmt(mu, ci),
                fmt(*per, digits=3),
                "—" if vr is None else f"{vr['mean']:+.1f} ± {vr['ci']:.1f} (p={vr['p']:.2g})",
                "—" if vb is None else f"{vb['mean']:+.1f} ± {vb['ci']:.1f} (p={vb['p']:.2g})",
                fmt(*ex, digits=3),
            ]
            out.append("| " + " | ".join(cells) + " |")
        rb = paired_test(ret[best], ret["random"])
        verdict = (
            f"best heuristic `{best}` beats random by {rb['mean']:+.1f} ± {rb['ci']:.1f} "
            f"(paired, p={rb['p']:.2g}, {rb['wins']}/{rb['n']} seeds)"
        )
        if rb["p"] >= 0.05 or rb["mean"] <= 0:
            verdict = "**non-discriminating**: " + verdict
        out.append(f"\n- Discrimination: {verdict}.")
        if "oracle" in ret:
            ho_r = paired_test(ret["oracle"], ret["random"])
            ho_b = paired_test(ret["oracle"], ret[best])
            out.append(
                f"- Headroom to the privileged oracle: over random {ho_r['mean']:+.1f} ± "
                f"{ho_r['ci']:.1f}; over `{best}` {ho_b['mean']:+.1f} ± {ho_b['ci']:.1f} "
                f"(p={ho_b['p']:.2g}, oracle ahead on {ho_b['wins']}/{ho_b['n']} seeds)."
            )
            out.append("")
            out.append("Return by partner type (mean over seeds; the mix differs per seed in the Crowd task):\n")
            out.append("| policy | " + " | ".join(IPD_TYPES) + " |")
            out.append("|---|" + "---|" * len(IPD_TYPES))
            for p in names:
                vals = [statistics.fmean(float(r[f"ret_{t}"]) for r in sel[p]) for t in IPD_TYPES]
                out.append(f"| {p} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL,
            cwd=Path(__file__).parent,
        ).strip()
    except Exception:
        return "unknown"


def cpu_model() -> str:
    """The CPU model name, recorded in the results header (bar item Q4)."""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated task names")
    ap.add_argument("--horizon", type=int, default=None,
                    help="override every task's horizon (smoke runs only; not the registered tasks)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    tasks = [t for t in args.tasks.split(",") if t]
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    cells = [(t, p) for t in tasks for p in policies_for(TASKS[t]["task"])]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_cell, t, p, seeds, args.horizon) for t, p in cells]
        rows = [row for f in futures for row in f.result()]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "baselines_v0.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    header = (
        "# Popgen/*-v0 baselines\n\n"
        f"Generated by `benchmark.py` at commit `{git_rev()}` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')} "
        f"(Python {platform.python_version()}, popgen-gym {popgen_gym.__version__}; "
        f"{platform.system()} {platform.machine()}, {cpu_model()}, {os.cpu_count()} logical CPUs, "
        f"{args.jobs} worker processes)."
        + (f" **Horizon overridden to {args.horizon}: not the registered tasks.**" if args.horizon else "")
        + "\n\n"
    )
    md = header + summarize(rows, seeds, tasks) if len(seeds) >= 2 else header
    (args.out_dir / "baselines_v0.md").write_text(md)
    print(md)
    print(f"wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
