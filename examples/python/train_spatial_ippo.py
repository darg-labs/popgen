"""Train independent PPO (IPPO) on the PettingZoo ``spatial_reciprocity_parallel_v0``.

Four learners share the road graph with the scripted background, compete for
the same districts and meet each other. Every learner is an independent PPO
learner: it acts on its own 33-dimensional observation, is trained on its
own reward and has a critic on its own observation (no centralised critic,
so this is IPPO, not MAPPO). The four learners share one set of weights
(parameter sharing): each learner of each game is one slot of a
Stable-Baselines3 ``VecEnv``, so one PPO update uses every learner's
experience. The kept actor is exported to NumPy weights
(``popgen_gym.learned``) and evaluated by ``benchmark.py --suite parallel
--learned ...``, with all four learners running it.

Seed discipline (docs/environment.md#seed-splits), as in
``train_spatial_ppo.py``:

- training games draw their seeds from the DEV split (``seeds.dev_seeds``);
- checkpoints *and* the configuration (``--ent-coefs``) are compared on the
  SELECTION split (``seeds.selection_seeds``), with all four learners running
  the checkpoint, and the best one is kept;
- the sealed benchmark seeds and the held-out variants are never used here.

The training record also reports, on the selection seeds, how often the
learners cooperate overall, with the scripted background and with each other
(``partner_types``, which the policy never sees), so the effect of training
against other learners on cooperation can be read off the curve.

    pip install './crates/popgen-gym[multiagent]' stable-baselines3 torch
    python examples/python/train_spatial_ippo.py \
        --out crates/popgen-gym/results/learned/spatial_ippo_v0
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
import pettingzoo
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

import popgen_gym
from popgen_gym import seeds
from popgen_gym.learned import MlpPolicy
from popgen_gym.parallel import spatial_reciprocity_parallel_v0
from popgen_gym.policies import SPATIAL_POLICIES

FACTORY = "spatial_reciprocity_parallel_v0"
FAMILY = "spatial_reciprocity"


class LearnerSlots(VecEnv):
    """``n_games`` copies of the parallel env; slot ``g * L + i`` is learner
    ``i`` of game ``g``. Every game resets on a fresh DEV seed."""

    def __init__(self, n_games: int, seed: int):
        self.games = [spatial_reciprocity_parallel_v0() for _ in range(n_games)]
        self.agents = list(self.games[0].possible_agents)
        self.n_learners = len(self.agents)
        self.pool = seeds.dev_seeds(len(seeds.DEV))
        self.rngs = [np.random.default_rng([seed, g]) for g in range(n_games)]
        g0 = self.games[0]
        super().__init__(n_games * self.n_learners, g0.observation_space(self.agents[0]),
                         g0.action_space(self.agents[0]))
        self._obs = np.zeros((self.num_envs, *self.observation_space.shape), dtype=np.float32)
        self._actions = None

    def _reset_game(self, g: int) -> None:
        obs, _ = self.games[g].reset(seed=int(self.rngs[g].choice(self.pool)))
        for i, a in enumerate(self.agents):
            self._obs[g * self.n_learners + i] = obs[a]

    def reset(self):
        for g in range(len(self.games)):
            self._reset_game(g)
        return self._obs.copy()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        L = self.n_learners
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        for g, game in enumerate(self.games):
            acts = {a: int(self._actions[g * L + i]) for i, a in enumerate(self.agents)}
            obs, rew, _, _, _ = game.step(acts)
            for i, a in enumerate(self.agents):
                k = g * L + i
                self._obs[k] = obs[a]
                rewards[k] = rew[a]
            if not game.agents:  # every learner's episode ends at the horizon
                for i, a in enumerate(self.agents):
                    k = g * L + i
                    dones[k] = True
                    infos[k]["terminal_observation"] = np.asarray(obs[a], dtype=np.float32)
                self._reset_game(g)
        return self._obs.copy(), rewards, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._indices(indices))

    def _indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices


def export(model: PPO, path: Path) -> None:
    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    arrays = {"n_layers": np.int64(len(layers)), "masked": np.bool_(False), "family": np.str_(FAMILY),
              "trained_on": np.str_(FACTORY)}
    for i, lin in enumerate(layers):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **arrays)


class _View:
    """One learner of a parallel env, as the single-agent heuristics see it."""

    def __init__(self, env, i: int):
        self.env, self.i = env, i
        self.unwrapped = self

    def privileged_partner_type(self):
        return self.env.native.partner_types()[self.i]

    def district_types(self):
        return [list(t) for t in self.env.native.district_types()]


def evaluate(policy, seed_list: list[int]) -> dict:
    """Every learner runs ``policy``. Mean over seeds of the mean learner
    return (the benchmark's metric), and cooperation rates over all
    learner-ticks, over ticks paired with a background agent, and over ticks
    paired with another learner."""
    rets, coop, steps = [], 0, 0
    paired = {"background": [0, 0], "learner": [0, 0]}
    for s in seed_list:
        env = spatial_reciprocity_parallel_v0()
        views = [_View(env, i) for i in range(len(env.possible_agents))]
        rng = np.random.default_rng(s)
        obs, _ = env.reset(seed=s)
        totals = dict.fromkeys(env.possible_agents, 0.0)
        while env.agents:
            ptypes = env.native.partner_types()
            acts = {a: int(policy(views[i], obs[a], rng)) for i, a in enumerate(env.possible_agents)}
            for i, a in enumerate(env.possible_agents):
                c = int(acts[a] % 2 == 0)
                coop += c
                steps += 1
                if obs[a][16] > 0.5 and ptypes[i]:
                    kind = "learner" if ptypes[i] == "learner" else "background"
                    paired[kind][0] += c
                    paired[kind][1] += 1
            obs, rew, _, _, _ = env.step(acts)
            for a, r in rew.items():
                totals[a] += r
        rets.append(float(np.mean(list(totals.values()))))
    return {
        "mean_return": round(float(np.mean(rets)), 3),
        "coop_rate": round(coop / steps, 4),
        "coop_rate_vs_background": round(paired["background"][0] / max(paired["background"][1], 1), 4),
        "coop_rate_vs_learner": round(paired["learner"][0] / max(paired["learner"][1], 1), 4),
        "learner_meetings_per_learner_episode": round(paired["learner"][1] / (len(seed_list) * 4), 2),
    }


class Checkpoints(BaseCallback):
    """Export and score a checkpoint every ``every`` learner-steps; keep it in
    ``best_path`` when it beats ``state["best"]`` (shared across configs)."""

    def __init__(self, every: int, out: Path, sel: list[int], label: str, state: dict):
        super().__init__()
        self.every, self.out, self.sel, self.label, self.state = every, out, sel, label, state
        self.curve, self.next = [], every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            tmp = self.out.with_name(self.out.name + f".{self.label}.step{self.num_timesteps}.npz")
            export(self.model, tmp)
            ev = evaluate(MlpPolicy(tmp), self.sel)
            self.curve.append({"learner_steps": int(self.num_timesteps)} | {f"selection_{k}": v for k, v in ev.items()})
            print(f"{self.label} {self.num_timesteps:>9d} learner-steps  selection {ev}", flush=True)
            if ev["mean_return"] > self.state["best"]:
                self.state.update(best=ev["mean_return"], config=self.label, steps=int(self.num_timesteps))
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
    ap.add_argument("--steps", type=int, default=2_000_000, help="learner-steps per configuration "
                    "(4 per joint step of a game)")
    ap.add_argument("--games", type=int, default=4, help="parallel games (4 learner slots each)")
    ap.add_argument("--every", type=int, default=250_000, help="learner-steps between checkpoints")
    ap.add_argument("--select", type=int, default=100, help="selection seeds per checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent-coefs", default="0.01,0.05", help="comma-separated; one run each")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("crates/popgen-gym/results/learned/spatial_ippo_v0"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sel = seeds.selection_seeds(args.select)
    state = {"best": -np.inf, "config": None, "steps": None}
    runs = {}
    t0 = time.time()
    for ent in [float(x) for x in args.ent_coefs.split(",")]:
        label = f"ent{ent:g}"
        rng = np.random.default_rng(args.seed)
        venv = VecNormalize(LearnerSlots(args.games, args.seed), norm_obs=False, norm_reward=True,
                            gamma=args.gamma)
        hp = dict(n_steps=512, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=args.gamma,
                  gae_lambda=0.95, ent_coef=ent, clip_range=0.2,
                  policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
        model = PPO("MlpPolicy", venv, seed=int(rng.integers(2**31)), verbose=0, device="cpu", **hp)
        cb = Checkpoints(args.every, args.out, sel, label, state)
        t1 = time.time()
        model.learn(total_timesteps=args.steps, callback=cb)
        runs[label] = {"ent_coef": ent, "curve": cb.curve, "wall_clock_seconds": round(time.time() - t1, 1)}
        venv.close()
    wall = time.time() - t0

    reference = {name: evaluate(pol, sel) for name, pol in SPATIAL_POLICIES.items() if name != "oracle"}
    report = {
        "env": f"popgen_gym.parallel.{FACTORY}() (default arguments: 4 learners, 28 background, 300 ticks)",
        "algorithm": "independent PPO (Stable-Baselines3 PPO), one actor and one critic shared by the four "
                     "learners (parameter sharing), each on its own observation and reward; no centralised "
                     "critic; MLP 64x64 tanh; greedy evaluation; no action mask",
        "training_reward": "each learner's own environment reward, scaled by VecNormalize during training "
                           "only (no shaping)",
        "hyperparameters": {k: v for k, v in hp.items() if k not in ("policy_kwargs", "ent_coef")}
        | {"net_arch": [64, 64], "ent_coef": "per run, see runs",
           "rollout_learner_steps": 512 * args.games * 4},
        "learner_steps_per_run": args.steps,
        "joint_steps_per_run": args.steps // 4,
        "games": args.games,
        "training_seeds": f"DEV split, {seeds.DEV.start}-{seeds.DEV.stop - 1}, drawn uniformly per game",
        "selection_seeds": f"{sel[0]}-{sel[-1]} ({len(sel)} seeds), every learner running the checkpoint",
        "selection_rule": "highest selection mean return (mean over learners) over every checkpoint of every run",
        "selected": {"run": state["config"], "learner_steps": state["steps"]},
        "best_selection_mean_return": round(state["best"], 3),
        "selection_of_heuristics": reference
        | {"note": "every learner runs the heuristic; the privileged oracle is not run here"},
        "runs": runs,
        "wall_clock_seconds": round(wall, 1),
        "torch_threads": args.threads,
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gym.__version__,
        "pettingzoo": pettingzoo.__version__,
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
