# Quickstart

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/darg-labs/popgen/blob/main/examples/notebooks/quickstart.ipynb)

## In the browser

The [quickstart notebook](https://github.com/darg-labs/popgen/blob/main/examples/notebooks/quickstart.ipynb)
installs `popgen-gym` from GitHub on a free Colab CPU runtime (it installs a minimal Rust toolchain first,
so the first build takes a few minutes), then runs seeded `Popgen/Commute-v0` and
`Popgen/SpatialReciprocity-v0` episodes with the shipped random and heuristic baselines through the
Gymnasium API, prints each episode's return and the mean, and plays one PettingZoo `ParallelEnv` episode.
CI executes it top to bottom on every change and weekly.

## Locally

Building the package compiles the Rust extension, so you need a
[Rust toolchain](https://rustup.rs) (1.90 or newer) and Python 3.10–3.13.

```bash
git clone https://github.com/darg-labs/popgen.git && cd popgen
pip install ./crates/popgen-gym          # in a fresh venv; builds the extension with maturin
python examples/python/quickstart.py
```

or, without a clone:

```bash
pip install "popgen-gym[multiagent] @ git+https://github.com/darg-labs/popgen#subdirectory=crates/popgen-gym"
```

```python
import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import cm_congestion_aware

env = gym.make("Popgen/Commute-v0")
obs, info = env.reset(seed=7)
total, done = 0.0, False
while not done:
    action = cm_congestion_aware(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
status = f"arrived at tick {info['tick']}" if info["arrived"] else "did not arrive"
print(f"congestion-aware routing: {status} (deadline {info['deadline']}), return {total:.1f}")
```

For PettingZoo and the tests, install `"./crates/popgen-gym[test]"` and run
`python -m pytest -q crates/popgen-gym/python/tests`.

Next: the [environment contract](../../docs/environment.md) and the [baselines](../../docs/baselines.md).
