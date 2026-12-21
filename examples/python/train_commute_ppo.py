"""Train a small PPO agent on Popgen/Commute-v0 (CPU, Stable-Baselines3).

Seed discipline (docs/environment.md#seed-splits):

- training episodes draw their seeds from the DEV split (``seeds.dev_seeds``);
- checkpoints are compared on the SELECTION split (``seeds.selection_seeds``)
  and the best one is kept;
- the sealed benchmark seeds are never used here. The kept policy is
  evaluated on them only by ``benchmark.py --learned``.

The kept actor is exported to NumPy weights (``popgen_gym.learned``), so
evaluating it does not need PyTorch.

    pip install ./crates/popgen-gym stable-baselines3 torch
    python examples/python/train_commute_ppo.py --steps 400000 \
        --out crates/popgen-gym/results/learned/commute_ppo_v0
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from popgen_gym import make_env, seeds
from popgen_gym.learned import MlpPolicy
from popgen_gym.policies import COMMUTE_POLICIES, run_episode

TASK = "Commute"


class DevSeeds(gym.Wrapper):
    """Every reset draws a fresh DEV seed. During training only, the reward is
    shaped with the potential ``-free-flow ticks-to-go`` (obs[33]), which
    leaves the optimal policy unchanged (Ng et al., 1999) and gets the agent
    past "waiting is cheaper per step than moving". Evaluation always uses the
    environment's own reward."""

    def __init__(self, env, rng: np.random.Generator):
        super().__init__(env)
        self.pool = seeds.dev_seeds(len(seeds.DEV))
        self.rng = rng
        self.phi = 0.0

    @staticmethod
    def potential(obs) -> float:
        return -float(obs[33]) * 128.0

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=int(self.rng.choice(self.pool)), options=options)
        self.phi = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        phi = 0.0 if info["arrived"] else self.potential(obs)
        r += phi - self.phi
        self.phi = phi
        return obs, r, term, trunc, info


def export(model: PPO, path: Path) -> None:
    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    arrays = {"n_layers": np.int64(len(layers)), "masked": np.bool_(True)}
    for i, lin in enumerate(layers):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **arrays)


def select_score(npz: Path, n: int) -> float:
    policy = MlpPolicy(npz)
    return float(np.mean([run_episode(make_env(TASK), policy, s)["return"] for s in seeds.selection_seeds(n)]))


class Checkpoints(BaseCallback):
    def __init__(self, every: int, out: Path, n_select: int):
        super().__init__()
        self.every, self.out, self.n_select = every, out, n_select
        self.best, self.curve, self.next = -np.inf, [], every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            tmp = self.out.with_name(self.out.name + f".step{self.num_timesteps}.npz")
            export(self.model, tmp)
            score = select_score(tmp, self.n_select)
            self.curve.append({"steps": int(self.num_timesteps), "selection_mean_return": round(score, 3)})
            print(f"{self.num_timesteps:>8d} steps  selection mean return {score:8.2f}", flush=True)
            if score > self.best:
                self.best = score
                tmp.replace(self.out.with_suffix(".npz"))
            else:
                tmp.unlink()
        return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--every", type=int, default=25_000)
    ap.add_argument("--select", type=int, default=100, help="selection seeds per checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent-coef", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--out", type=Path, default=Path("crates/popgen-gym/results/learned/commute_ppo_v0"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    venv = DummyVecEnv([lambda i=i: DevSeeds(make_env(TASK), np.random.default_rng([args.seed, i]))
                        for i in range(args.envs)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=args.gamma)
    hp = dict(n_steps=512, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=args.gamma,
              gae_lambda=0.95, ent_coef=args.ent_coef, clip_range=0.2,
              policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
    model = PPO("MlpPolicy", venv, seed=int(rng.integers(2**31)), verbose=0, device="cpu", **hp)
    cb = Checkpoints(args.every, args.out, args.select)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    wall = time.time() - t0

    sel = seeds.selection_seeds(args.select)
    reference = {name: round(float(np.mean([run_episode(make_env(TASK), pol, s)["return"] for s in sel])), 3)
                 for name, pol in COMMUTE_POLICIES.items() if name != "oracle"}
    report = {
        "task": f"Popgen/{TASK}-v0",
        "algorithm": "PPO (Stable-Baselines3), MLP 64x64 tanh, greedy masked evaluation",
        "training_reward": "environment reward plus potential-based shaping, potential = "
                           "-free-flow ticks-to-go, scaled by VecNormalize (training only; "
                           "evaluation uses the environment reward)",
        "hyperparameters": {k: v for k, v in hp.items() if k != "policy_kwargs"} | {"net_arch": [64, 64]},
        "total_steps": args.steps,
        "n_envs": args.envs,
        "training_seeds": f"DEV split, {seeds.DEV.start}-{seeds.DEV.stop - 1}, drawn uniformly per episode",
        "selection_seeds": f"{sel[0]}-{sel[-1]} ({len(sel)} seeds)",
        "best_selection_mean_return": round(cb.best, 3),
        "selection_mean_return_of_heuristics": reference,
        "curve": cb.curve,
        "wall_clock_seconds": round(wall, 1),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
