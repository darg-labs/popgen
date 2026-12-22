"""Train a small PPO agent on Popgen/SpatialReciprocity-v0 (CPU, Stable-Baselines3).

Seed discipline (docs/environment.md#seed-splits), as in
``train_commute_ppo.py``:

- training episodes draw their seeds from the DEV split (``seeds.dev_seeds``);
- checkpoints *and* the configuration (``--ent-coefs``) are compared on the
  SELECTION split (``seeds.selection_seeds``) and the best one is kept;
- the sealed benchmark seeds and the held-out variant are never used here.
  The kept policy is evaluated on them only by ``benchmark.py --learned``.

The policy sees the 33-dimensional observation (which already carries the
per-district payoff means and meeting counts that the district-aware
heuristic reads), acts on all 10 actions (no masking), and is trained on the
environment's own reward, unshaped (VecNormalize scales it during training
only). The kept actor is exported to NumPy weights (``popgen_gym.learned``)
tagged with its task family, so evaluating it does not need PyTorch.

    pip install ./crates/popgen-gym stable-baselines3 torch
    python examples/python/train_spatial_ppo.py --steps 1000000 \
        --out crates/popgen-gym/results/learned/spatial_ppo_v0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import popgen_gym
from popgen_gym import make_env, seeds
from popgen_gym.learned import MlpPolicy
from popgen_gym.policies import SPATIAL_POLICIES, run_episode

TASK = "SpatialReciprocity"
FAMILY = "spatial_reciprocity"


class DevSeeds(gym.Wrapper):
    """Every reset draws a fresh DEV seed; the reward is left unchanged."""

    def __init__(self, env, rng: np.random.Generator):
        super().__init__(env)
        self.pool = seeds.dev_seeds(len(seeds.DEV))
        self.rng = rng

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=int(self.rng.choice(self.pool)), options=options)


def export(model: PPO, path: Path) -> None:
    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    arrays = {"n_layers": np.int64(len(layers)), "masked": np.bool_(False), "family": np.str_(FAMILY)}
    for i, lin in enumerate(layers):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **arrays)


def select_score(npz: Path, n: int) -> float:
    policy = MlpPolicy(npz)
    return float(np.mean([run_episode(make_env(TASK), policy, s)["return"] for s in seeds.selection_seeds(n)]))


class Checkpoints(BaseCallback):
    """Export and score a checkpoint every ``every`` steps; keep it in
    ``best_path`` when it beats ``state["best"]`` (shared across configs)."""

    def __init__(self, every: int, out: Path, n_select: int, label: str, state: dict):
        super().__init__()
        self.every, self.out, self.n_select, self.label, self.state = every, out, n_select, label, state
        self.curve, self.next = [], every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            tmp = self.out.with_name(self.out.name + f".{self.label}.step{self.num_timesteps}.npz")
            export(self.model, tmp)
            score = select_score(tmp, self.n_select)
            self.curve.append({"steps": int(self.num_timesteps), "selection_mean_return": round(score, 3)})
            print(f"{self.label} {self.num_timesteps:>8d} steps  selection mean return {score:8.2f}", flush=True)
            if score > self.state["best"]:
                self.state.update(best=score, config=self.label, steps=int(self.num_timesteps))
                tmp.replace(self.out.with_suffix(".npz"))
            else:
                tmp.unlink()
        return True


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1_000_000, help="per configuration")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--every", type=int, default=50_000)
    ap.add_argument("--select", type=int, default=100, help="selection seeds per checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent-coefs", default="0.01,0.05", help="comma-separated; one run each")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("crates/popgen-gym/results/learned/spatial_ppo_v0"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {"best": -np.inf, "config": None, "steps": None}
    runs = {}
    t0 = time.time()
    for ent in [float(x) for x in args.ent_coefs.split(",")]:
        label = f"ent{ent:g}"
        rng = np.random.default_rng(args.seed)
        venv = DummyVecEnv([lambda i=i: DevSeeds(make_env(TASK), np.random.default_rng([args.seed, i]))
                            for i in range(args.envs)])
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=args.gamma)
        hp = dict(n_steps=512, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=args.gamma,
                  gae_lambda=0.95, ent_coef=ent, clip_range=0.2,
                  policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
        model = PPO("MlpPolicy", venv, seed=int(rng.integers(2**31)), verbose=0, device="cpu", **hp)
        cb = Checkpoints(args.every, args.out, args.select, label, state)
        t1 = time.time()
        model.learn(total_timesteps=args.steps, callback=cb)
        runs[label] = {"ent_coef": ent, "curve": cb.curve, "wall_clock_seconds": round(time.time() - t1, 1)}
        venv.close()
    wall = time.time() - t0

    sel = seeds.selection_seeds(args.select)
    reference = {name: round(float(np.mean([run_episode(make_env(TASK), pol, s)["return"] for s in sel])), 3)
                 for name, pol in SPATIAL_POLICIES.items()}
    report = {
        "task": f"Popgen/{TASK}-v0",
        "algorithm": "PPO (Stable-Baselines3), MLP 64x64 tanh, greedy evaluation, no action mask",
        "training_reward": "environment reward, scaled by VecNormalize during training only (no shaping)",
        "hyperparameters": {k: v for k, v in hp.items() if k not in ("policy_kwargs", "ent_coef")}
        | {"net_arch": [64, 64], "ent_coef": "per run, see runs"},
        "total_steps_per_run": args.steps,
        "n_envs": args.envs,
        "training_seeds": f"DEV split, {seeds.DEV.start}-{seeds.DEV.stop - 1}, drawn uniformly per episode",
        "selection_seeds": f"{sel[0]}-{sel[-1]} ({len(sel)} seeds)",
        "selection_rule": "highest selection mean return over every checkpoint of every run",
        "selected": {"run": state["config"], "steps": state["steps"]},
        "best_selection_mean_return": round(state["best"], 3),
        "selection_mean_return_of_heuristics": reference
        | {"note": "oracle is privileged (knows every partner's type)"},
        "runs": runs,
        "wall_clock_seconds": round(wall, 1),
        "torch_threads": args.threads,
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gym.__version__,
        "numpy": np.__version__,
        "popgen_gym": popgen_gym.__version__,
        "python": platform.python_version(),
        "cpu": f"{cpu_model()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.machine()} "
               "(shared with other jobs)",
        "commit": git_rev(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
