"""Learned policies exported as plain NumPy weights.

A trained actor network (an MLP with tanh hidden layers, as Stable-Baselines3
builds for PPO) is stored as an ``.npz`` of weight matrices and biases, so that
evaluating it needs only NumPy: the benchmark and CI do not need PyTorch.
The policy acts greedily (argmax over action logits) and, for Commute, only
among valid moves. An exported file may name its task family (``family``,
e.g. ``"spatial_reciprocity"``); files without it are Commute policies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class MlpPolicy:
    """``policy(env, obs, rng) -> action`` from exported actor weights."""

    def __init__(self, path: str | Path):
        data = np.load(path, allow_pickle=False)
        n = int(data["n_layers"])
        self.weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(n)]
        self.masked = bool(data["masked"]) if "masked" in data else False
        self.family = str(data["family"]) if "family" in data else "commute"
        self.path = str(path)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.weights):
            x = x @ w.T + b
            if i < len(self.weights) - 1:
                x = np.tanh(x)
        return x

    def __call__(self, env, obs, rng) -> int:
        z = self.logits(obs)
        if self.masked:
            # Commute: wait (0) is always valid; direction d is valid when obs[7 d] is set.
            valid = np.array([True] + [obs[7 * d] > 0.5 for d in range(4)])
            z = np.where(valid, z, -np.inf)
        return int(np.argmax(z))


def load_policy(path: str | Path) -> MlpPolicy:
    return MlpPolicy(path)
