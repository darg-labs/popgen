"""Baseline benchmark for the registered Popgen/* tasks.

Runs every reference policy in :mod:`popgen_gym.policies` on each task over a
fixed set of seeds (the sealed benchmark split by default). Four suites:

- ``core`` (default): Wellbeing, Reciprocity, ReciprocityCrowd ->
  ``baselines_v0.{csv,md}``;
- ``spatial``: SpatialReciprocity, Commute -> ``baselines_spatial_v0.*``;
- ``heldout``: the evaluation-only held-out variants, next to their standard
  tasks -> ``baselines_heldout_v0.*``;
- ``parallel``: the PettingZoo factories, every learner running the same
  policy, and the sealed held-out SpatialReciprocity factory ->
  ``baselines_parallel_v0.*``. Each ``--learned`` file is added to the
  factories of its family as a row named after the file.

Each ``.csv`` has one row per (task, policy, seed); each ``.md`` gives mean
+/- 95% CI (Student t over seeds), paired differences against random and
against the best non-privileged heuristic, headroom to the privileged
reference where one exists, and a discrimination verdict per task.

Every policy sees the same seeds. The policy's own RNG (used only by
``random``) is seeded with the episode seed.

    pip install ./crates/popgen-gym
    python crates/popgen-gym/benchmark.py --seeds 30 --jobs 8
    python crates/popgen-gym/benchmark.py --suite spatial --seeds 30 --jobs 8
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
from popgen_gym import CORE_TASKS, SPATIAL_TASKS, TASKS, env_id, make_env
from popgen_gym.heldout import (
    HELDOUT_CHANGES,
    HELDOUT_OF,
    HELDOUT_PARALLEL_CHANGES,
    HELDOUT_PARALLEL_OF,
    HELDOUT_TASKS,
    make_heldout,
)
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


# -- spatial, held-out and parallel suites ------------------------------------

GEN_FIELDS = [
    "suite", "task", "env_id", "policy", "seed", "steps", "ticks", "return",
    "coop_rate", "paired_fraction", "ticks_in_best_district",
    "arrived", "on_time", "arrival_tick", "deadline", "free_flow_ticks", "crowding",
    "oracle_value",
]


def _family(task: str) -> str:
    return (HELDOUT_TASKS.get(task) or TASKS[task])["task"]


def _make(task: str, learned: str | None = None):
    return make_heldout(task) if task in HELDOUT_TASKS else make_env(task)


def _policies(task: str, learned: list[str] | None = None) -> dict:
    """The task family's policies, plus ``learned`` from the first learned
    file whose family (``popgen_gym.learned``) matches the task."""
    pols = dict(policies_for(_family(task)))
    for path in learned or []:
        from popgen_gym.learned import load_policy

        policy = load_policy(path)
        if policy.family == _family(task):
            pols["learned"] = policy
            break
    return pols


def run_generic(suite: str, task: str, policy_name: str, seed: int, learned: list[str] | None = None) -> dict:
    env = _make(task)
    family = _family(task)
    policy = _policies(task, learned)[policy_name]
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    row = {k: "" for k in GEN_FIELDS}
    best = None
    if family == "spatial_reciprocity":
        from popgen_gym.policies import _TYPE_VALUE

        value = [np.mean([_TYPE_VALUE[t] for t in ts]) if ts else 0.0 for ts in env.district_types()]
        best = int(np.argmax(value))
    if family == "commute":
        row["oracle_value"] = round(env.oracle_value(), 6)
    total, steps, coop, paired, in_best, crowd, done = 0.0, 0, 0, 0, 0, 0.0, False
    while not done:
        a = policy(env, obs, rng)
        if family == "spatial_reciprocity":
            paired += int(obs[16] > 0.5)
            in_best += int(info["district"] == best)
            coop += int(a % 2 == 0)
        elif family == "reciprocity":
            coop += int(a == 0)
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        crowd += info.get("crowding", 0.0)
        done = term or trunc
    row.update(suite=suite, task=task, env_id=env_id(task), policy=policy_name, seed=seed,
               steps=steps, ticks=info["tick"], **{"return": round(total, 6)})
    if family in ("spatial_reciprocity", "reciprocity"):
        row["coop_rate"] = round(coop / steps, 6)
    if family == "spatial_reciprocity":
        row["paired_fraction"] = round(paired / steps, 6)
        row["ticks_in_best_district"] = in_best
    if family == "commute":
        row.update(arrived=int(info["arrived"]), on_time=int(info["arrived"] and info["tick"] <= info["deadline"]),
                   arrival_tick=info["tick"] if info["arrived"] else "", deadline=info["deadline"],
                   free_flow_ticks=info["free_flow_ticks"], crowding=round(crowd, 6))
    return row


def run_generic_cell(suite, task, policy, seeds, learned=None) -> list[dict]:
    return [run_generic(suite, task, policy, s, learned) for s in seeds]


class _LearnerView:
    """Presents one learner of a ParallelEnv to a single-agent policy."""

    def __init__(self, env, i: int):
        self.env, self.i = env, i
        self.unwrapped = self

    def privileged_partner_type(self):
        return self.env.native.partner_types()[self.i]

    def district_types(self):
        return [list(t) for t in self.env.native.district_types()]

    def sim_heuristic_action(self):
        return int(self.env.native.sim_heuristic_actions()[self.i])


PARALLEL = {
    "reciprocity_parallel_v0": ("reciprocity", ["random", "always_defect", "tit_for_tat", "prober", "oracle"]),
    "wellbeing_parallel_v0": ("wellbeing", ["random", "sim_heuristic", "most_urgent", "greedy"]),
    "spatial_reciprocity_parallel_v0": ("spatial_reciprocity", ["random", "stay_tft", "district_aware", "oracle"]),
    "spatial_reciprocity_heldout_parallel_v0": (
        "spatial_reciprocity", ["random", "stay_tft", "district_aware", "oracle"]),
}


def _parallel_env(factory: str):
    if factory in HELDOUT_PARALLEL_OF:
        from popgen_gym import heldout

        return getattr(heldout, factory)()
    from popgen_gym import parallel

    return getattr(parallel, factory)()


def _parallel_learned(factory: str, learned: list[str] | None) -> dict[str, str]:
    """``{row name: path}`` for every learned file of the factory's family; the
    row is named after the file (``spatial_ippo_v0.npz`` -> ``spatial_ippo_v0``)."""
    from popgen_gym.learned import load_policy

    family = PARALLEL[factory][0]
    return {Path(p).stem: p for p in learned or [] if load_policy(p).family == family}


def run_parallel(factory: str, policy_name: str, seed: int, learned: list[str] | None = None) -> dict:
    env = _parallel_env(factory)
    family, _ = PARALLEL[factory]
    learned_paths = _parallel_learned(factory, learned)
    if policy_name in learned_paths:
        from popgen_gym.learned import load_policy

        policy = load_policy(learned_paths[policy_name])
    else:
        policy = policies_for(family)[policy_name]
    views = [_LearnerView(env, i) for i in range(len(env.possible_agents))]
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    spatial = family == "spatial_reciprocity"
    if spatial:
        from popgen_gym.policies import _TYPE_VALUE

        value = [np.mean([_TYPE_VALUE[t] for t in ts]) if ts else 0.0 for ts in env.district_types()]
        best = int(np.argmax(value))
    totals = {a: 0.0 for a in env.possible_agents}
    steps, coop, paired, in_best = 0, 0, 0, 0
    while env.agents:
        acts = {a: policy(views[i], obs[a], rng) for i, a in enumerate(env.possible_agents)}
        if spatial:
            for a in env.possible_agents:
                coop += int(acts[a] % 2 == 0)
                paired += int(obs[a][16] > 0.5)
                in_best += int(info[a]["district"] == best)
        obs, rew, term, trunc, info = env.step(acts)
        for a, r in rew.items():
            totals[a] += r
        steps += 1
    row = {k: "" for k in GEN_FIELDS}
    row.update(suite="parallel", task=factory, env_id=factory, policy=policy_name, seed=seed,
               steps=steps, ticks=steps, **{"return": round(statistics.fmean(totals.values()), 6)})
    if spatial:
        n = len(env.possible_agents)
        # Per learner, averaged over the learners (as the return is).
        row.update(coop_rate=round(coop / (steps * n), 6), paired_fraction=round(paired / (steps * n), 6),
                   ticks_in_best_district=round(in_best / n, 6))
    return row


def run_parallel_cell(factory, policy, seeds, learned=None) -> list[dict]:
    return [run_parallel(factory, policy, s, learned) for s in seeds]


def _table(rows: list[dict], task: str, names: list[str], title: str, extra: list[tuple[str, str, int]],
           learned: tuple[str, ...] = ("learned",)) -> list[str]:
    sel = {p: sorted((r for r in rows if r["task"] == task and r["policy"] == p), key=lambda r: r["seed"])
           for p in names}
    ret = {p: [float(r["return"]) for r in sel[p]] for p in names}
    heur = [p for p in names if p != "random" and p not in learned and p not in PRIVILEGED]
    best = max(heur, key=lambda p: statistics.fmean(ret[p]))
    out = [f"### {title}\n"]
    cols = ["policy", "return", "vs random (paired)", f"vs {best} (paired)"] + [c for c, _, _ in extra]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "---|" * len(cols))
    for p in names:
        mu, ci = mean_ci(ret[p])
        vr = paired_test(ret[p], ret["random"]) if p != "random" else None
        vb = paired_test(ret[p], ret[best]) if p != best else None
        cells = [
            f"{p} (privileged)" if p in PRIVILEGED else p,
            fmt(mu, ci),
            "—" if vr is None else f"{vr['mean']:+.1f} ± {vr['ci']:.1f} (p={vr['p']:.2g})",
            "—" if vb is None else f"{vb['mean']:+.1f} ± {vb['ci']:.1f} (p={vb['p']:.2g})",
        ]
        for _, key, digits in extra:
            vals = [float(r[key]) if r[key] != "" else float("nan") for r in sel[p]]
            vals = [v for v in vals if v == v]
            cells.append(fmt(*mean_ci(vals), digits=digits) if len(vals) >= 2 else "—")
        out.append("| " + " | ".join(cells) + " |")
    rb = paired_test(ret[best], ret["random"])
    verdict = (f"best heuristic `{best}` beats random by {rb['mean']:+.1f} ± {rb['ci']:.1f} "
               f"(paired, p={rb['p']:.2g}, {rb['wins']}/{rb['n']} seeds)")
    if rb["p"] >= 0.05 or rb["mean"] <= 0:
        verdict = "**non-discriminating**: " + verdict
    out.append(f"\n- Discrimination: {verdict}.")
    second = [p for p in heur if p != best]
    for p in second:
        g = paired_test(ret[best], ret[p])
        out.append(f"- Heuristic gap: `{best}` over `{p}` {g['mean']:+.1f} ± {g['ci']:.1f} "
                   f"(p={g['p']:.2g}, ahead on {g['wins']}/{g['n']} seeds).")
    if "oracle" in ret:
        ho = paired_test(ret["oracle"], ret[best])
        out.append(f"- Headroom to the privileged oracle over `{best}`: {ho['mean']:+.1f} ± {ho['ci']:.1f} "
                   f"(p={ho['p']:.2g}, oracle ahead on {ho['wins']}/{ho['n']} seeds).")
    for name in learned:
        if name not in ret:
            continue
        lb = paired_test(ret[name], ret[best])
        who = "Learned policy" if name == "learned" else f"Learned `{name}`"
        out.append(f"- {who} vs `{best}`: {lb['mean']:+.1f} ± {lb['ci']:.1f} "
                   f"(p={lb['p']:.2g}, ahead on {lb['wins']}/{lb['n']} seeds).")
    present = [n for n in learned if n in ret]
    for other in present[1:]:
        ll = paired_test(ret[present[0]], ret[other])
        out.append(f"- Learned `{present[0]}` vs learned `{other}`: {ll['mean']:+.1f} ± {ll['ci']:.1f} "
                   f"(p={ll['p']:.2g}, ahead on {ll['wins']}/{ll['n']} seeds).")
    out.append("")
    return out


_EXTRA = {
    "spatial_reciprocity": [("cooperation rate", "coop_rate", 3), ("paired fraction", "paired_fraction", 3),
                            ("ticks in best district", "ticks_in_best_district", 1)],
    "commute": [("on time", "on_time", 2), ("arrival tick", "arrival_tick", 1), ("crowding", "crowding", 1)],
    "reciprocity": [("cooperation rate", "coop_rate", 3)],
    "wellbeing": [],
}


def summarize_generic(suite: str, rows: list[dict], seeds: list[int], tasks: list[str], names_of,
                      learned_of=lambda t: ("learned",)) -> str:
    out = [
        f"Mean ± 95% CI (Student t) of the episode return over n = {len(seeds)} seeds "
        f"({seeds[0]}–{seeds[-1]}) per cell. Paired differences use the same seeds.",
        "",
    ]
    if suite == "parallel":
        out.append("Every learner runs the same policy; the return is the mean over learners of "
                   "each learner's episode return. In the spatial tables the cooperation rate, paired "
                   "fraction and ticks in the best district are per learner, averaged over the learners.\n")
    for task in tasks:
        names = names_of(task)
        if suite == "parallel" and task in HELDOUT_PARALLEL_OF:
            family = PARALLEL[task][0]
            title = f"`{task}()` (held out from `{HELDOUT_PARALLEL_OF[task]}()`; sealed seeds only)"
            out.append(f"Changes: {HELDOUT_PARALLEL_CHANGES[task]}.\n")
        elif suite == "parallel":
            family = PARALLEL[task][0]
            title = f"`{task}()` (default arguments, {family})"
        elif task in HELDOUT_TASKS:
            family = _family(task)
            title = f"{env_id(task)} (held out from {env_id(HELDOUT_OF[task])}; sealed seeds only)"
            out.append(f"Changes: {HELDOUT_CHANGES[task]}.\n")
        else:
            family = _family(task)
            title = f"{env_id(task)} ({popgen_gym.DIFFICULTY.get(task, '?')})"
        extra = _EXTRA[family] if suite != "parallel" or family == "spatial_reciprocity" else []
        out += _table(rows, task, names, title, extra, learned_of(task))
    if suite == "heldout":
        out.append("### Standard vs held-out (mean return; different tasks, so not paired)\n")
        out.append("| policy | " + " | ".join(f"{HELDOUT_OF[t]} → {t}" for t in tasks if t in HELDOUT_TASKS) + " |")
        out.append("|---|" + "---|" * sum(t in HELDOUT_TASKS for t in tasks))
        pols = sorted({r["policy"] for r in rows}, key=lambda p: (p in PRIVILEGED, p))
        for p in pols:
            cells = []
            for t in tasks:
                if t not in HELDOUT_TASKS:
                    continue
                a = [float(r["return"]) for r in rows if r["task"] == HELDOUT_OF[t] and r["policy"] == p]
                b = [float(r["return"]) for r in rows if r["task"] == t and r["policy"] == p]
                cells.append(f"{statistics.fmean(a):.1f} → {statistics.fmean(b):.1f}" if a and b else "—")
            out.append(f"| {p} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def main_generic(args, seeds: list[int]) -> None:
    learned = args.learned
    if args.suite == "spatial":
        tasks = list(SPATIAL_TASKS)
    elif args.suite == "heldout":
        tasks = []
        for h in HELDOUT_TASKS:
            tasks += [HELDOUT_OF[h], h]
    else:
        tasks = list(PARALLEL)
    if args.suite == "parallel":
        def names_of(t):
            return PARALLEL[t][1] + list(_parallel_learned(t, learned))

        def learned_of(t):
            return tuple(_parallel_learned(t, learned))
        cells = [(t, p) for t in tasks for p in names_of(t)]
    else:
        def names_of(t):
            return list(_policies(t, learned))

        def learned_of(t):
            return ("learned",)
        cells = [(t, p) for t in tasks for p in names_of(t)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.suite == "parallel":
            futures = [pool.submit(run_parallel_cell, t, p, seeds, learned) for t, p in cells]
        else:
            futures = [pool.submit(run_generic_cell, args.suite, t, p, seeds, learned) for t, p in cells]
        rows = [row for f in futures for row in f.result()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"baselines_{args.suite}_v0"
    with open(args.out_dir / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GEN_FIELDS)
        w.writeheader()
        w.writerows(rows)
    header = (
        f"# Popgen {args.suite} baselines (v0)\n\n"
        f"Generated by `benchmark.py --suite {args.suite}` at commit `{git_rev()}` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')} "
        f"(Python {platform.python_version()}, popgen-gym {popgen_gym.__version__}; "
        f"{platform.system()} {platform.machine()}, {cpu_model()}, {os.cpu_count()} logical CPUs, "
        f"{args.jobs} worker processes)."
        + (f" Learned policies: {', '.join(f'`{p}`' for p in learned)}." if learned else "")
        + "\n\n"
    )
    md = header + (summarize_generic(args.suite, rows, seeds, tasks, names_of, learned_of)
                   if len(seeds) >= 2 else "")
    (args.out_dir / f"{stem}.md").write_text(md)
    print(md)
    print(f"wrote {args.out_dir / (stem + '.csv')} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tasks", default=",".join(CORE_TASKS), help="comma-separated task names (core suite)")
    ap.add_argument("--horizon", type=int, default=None,
                    help="override every task's horizon (smoke runs only; not the registered tasks)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--suite", choices=["core", "spatial", "heldout", "parallel"], default="core")
    ap.add_argument("--learned", action="append", default=None,
                    help="path to a learned policy (popgen_gym.learned) to evaluate alongside, "
                         "attached to the tasks of its family (Commute or SpatialReciprocity); "
                         "repeat for several. In the parallel suite every learner runs it and the "
                         "row is named after the file")
    args = ap.parse_args()
    if args.suite != "core":
        main_generic(args, list(range(args.first_seed, args.first_seed + args.seeds)))
        return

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
