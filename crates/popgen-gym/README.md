# popgen-gym

Gymnasium and PettingZoo environments over the PopGen population simulator.
One or a few **focal** agents act inside a seeded **background** population
that the simulator runs itself. Rewards are computed by the simulator from its
own state (need levels, recorded prisoner's-dilemma interactions); nothing is
model-judged, and a seed plus an action sequence replays exactly.

```bash
pip install ./crates/popgen-gym            # from the repository root
pip install "./crates/popgen-gym[test]"    # plus pytest and pettingzoo
```

| ID | Tier | Task |
|---|---|---|
| `Popgen/Wellbeing-v0` | easy | keep one agent's five needs high by choosing its activity each tick |
| `Popgen/Reciprocity-v0` | medium | iterated prisoner's dilemma against a fixed mix of 7 scripted partners |
| `Popgen/ReciprocityCrowd-v0` | hard | the same against 31 partners whose types are drawn per episode |

Multi-agent: `popgen_gym.parallel.reciprocity_parallel_v0()` and
`wellbeing_parallel_v0()` (PettingZoo `ParallelEnv`).

- Contract (spaces, rewards, determinism): [`docs/environment.md`](../../docs/environment.md)
- Baselines: [`docs/baselines.md`](../../docs/baselines.md)
- Benchmark: `python crates/popgen-gym/python/benchmark.py --seeds 30`
