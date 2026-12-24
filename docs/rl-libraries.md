# Training with RL libraries: RLlib and CleanRL-style PPO

The learned baselines in this repo use Stable-Baselines3 PPO
([`baselines.md`](baselines.md)). Two more entry points show how the
`Popgen/*-v0` environments and the PettingZoo `ParallelEnv` plug into other
common training stacks. Both are **plumbing only**: CI runs each for a few
updates on CPU and checks that training runs end to end with finite losses and
finished episodes. Neither has been tuned or measured, and no result from them
appears in [`CLAIMS.md`](../CLAIMS.md).

| script | library | CI smoke run |
|---|---|---|
| [`examples/python/rllib_ppo.py`](../examples/python/rllib_ppo.py) | RLlib (Ray 2.61, new API stack), single-agent | 2 iterations of 256 steps on `Popgen/Commute-v0` |
| [`examples/python/rllib_ppo.py --multiagent`](../examples/python/rllib_ppo.py) | RLlib multi-agent on the PettingZoo `spatial_reciprocity_parallel_v0` (RLlib's `ParallelPettingZooEnv`, one shared policy) | 2 iterations of 256 steps, 4 learners, 60-tick games |
| [`examples/python/cleanrl_ppo.py`](../examples/python/cleanrl_ppo.py) | none (single-file PyTorch PPO in the style of CleanRL) | 3 updates of 2 × 64 steps on `Popgen/Commute-v0` |

Both use the environment's own reward with no shaping. The committed Commute
PPO baseline shapes its training reward with a potential on the free-flow
ticks to go ([`train_commute_ppo.py`](../examples/python/train_commute_ppo.py)),
which it needed to stop waiting in place; expect an unshaped run to learn more
slowly on Commute.

## Install

Both scripts share one pinned, CPU-only environment
([`examples/python/requirements-rl.txt`](../examples/python/requirements-rl.txt),
Linux x86-64, Python 3.12, includes PettingZoo):

```bash
python -m venv .venv-rl && . .venv-rl/bin/activate
pip install -r examples/python/requirements-rl.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install ./crates/popgen-gym          # needs a Rust toolchain
```

On other platforms, `pip install "ray[rllib]==2.61.0" torch "pettingzoo>=1.24"`
and install `popgen-gym` the same way.

## RLlib

RLlib finds environments by name. The script registers two:

```python
from ray.tune.registry import register_env
register_env("popgen", single_env_creator)                     # env_config: env_id, seed
register_env("popgen_spatial_parallel", parallel_env_creator)  # env_config: n_learners, horizon, seed

# single agent
config = PPOConfig().environment("popgen", env_config={"env_id": "Popgen/Commute-v0"})
# multi-agent, one policy shared by every learner
config = (PPOConfig().environment("popgen_spatial_parallel")
          .multi_agent(policies={"shared"}, policy_mapping_fn=lambda aid, ep, **kw: "shared"))
algo = config.env_runners(num_env_runners=0).build_algo()
algo.train()
```

The observations are flat `Box` vectors and every action is valid, so RLlib's
default PPO module is used without changes. Multi-agent games go through
RLlib's `ParallelPettingZooEnv` wrapper; for one policy per learner, list
several policies and map agent IDs to them. The same configs run under Ray
Tune (`tune.Tuner("PPO", param_space=config)`) or with remote env runners
(`num_env_runners=N`).

```bash
python examples/python/rllib_ppo.py --env-id Popgen/SpatialReciprocity-v0 --iterations 20
python examples/python/rllib_ppo.py --multiagent --iterations 20
python examples/python/rllib_ppo.py --smoke && python examples/python/rllib_ppo.py --smoke --multiagent  # CI
```

## CleanRL-style PPO

`cleanrl_ppo.py` is one file of plain PyTorch with CleanRL's `ppo.py`
structure (vectorised rollouts, GAE, clipped objective, value clipping, entropy
bonus, learning-rate annealing). It is meant to be read and edited. It keeps
CleanRL's action-masking hook, with an all-ones mask since every PopGen action
is valid. It prints one JSON line per update and a summary line.

```bash
python examples/python/cleanrl_ppo.py --env-id Popgen/Reciprocity-v0 --total-timesteps 100000
python examples/python/cleanrl_ppo.py --smoke     # what CI runs
```

## Seeds

Both scripts reset every training episode (single- and multi-agent) to a
development seed (`popgen_gym.seeds.dev_seeds`, 0–999), never a sealed one, and
`test_sealed_seeds.py` scans them like every other example. Select checkpoints
on `selection_seeds()` (2000–2999); only `benchmark.py` evaluates on the
sealed benchmark seeds ([`environment.md`](environment.md#seed-splits)).
