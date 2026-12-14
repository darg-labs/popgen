# PopGen

**Hyper-efficient distributed simulation of human-like agents at scale**

PopGen is a Rust-based simulation framework for modeling hundreds of thousands of autonomous agents with realistic human behavior, driven by LLMs with a custom DSL. Inspired by Erlang's actor model with cheap green threads and message passing.

## RL environments

PopGen is also a reinforcement-learning world. One or a few **focal** agents
act inside a seeded **background** population that the simulator runs itself.
The simulator computes rewards from its own state, so nothing is
model-judged, and a seed plus an action sequence replays exactly.

Episode return, mean ± 95% CI over 30 seeds ([`docs/baselines.md`](docs/baselines.md)):

| ID | tier | random | best heuristic | privileged oracle |
|---|---|---|---|---|
| `Popgen/Wellbeing-v0` | easy | 186.2 ± 7.0 | 243.1 ± 7.5 (most-urgent need) | — (ceiling 300) |
| `Popgen/Reciprocity-v0` | medium | 319.9 ± 7.7 | 484.5 ± 4.4 (tit-for-tat) | 546.4 ± 5.4 |
| `Popgen/ReciprocityCrowd-v0` | hard | 679.7 ± 25.1 | 826.5 ± 30.5 (always-defect) | 906.8 ± 26.2 |

On ReciprocityCrowd, unconditional defection is the strongest simple policy.
Compare learners against it, not against random.

```bash
pip install ./crates/popgen-gym
```

```python
import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import ipd_tit_for_tat

env = gym.make("Popgen/Reciprocity-v0")
obs, info = env.reset(seed=1000)
total, done = 0.0, False
while not done:
    action = ipd_tit_for_tat(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
print(f"tit-for-tat: return {total:.0f} over {info['tick']} ticks")
```

| ID | What the focal agent does | Reward (computed by the simulator) |
|---|---|---|
| `Popgen/Wellbeing-v0` | picks `eat` / `sleep` / `talk` / `work` / `walk` each tick among 63 heuristic agents | mean of its five need levels |
| `Popgen/Reciprocity-v0` | plays `cooperate` / `defect` with the partner the runtime pairs it with; 7 scripted partners (grim-trigger, WSLS, always-defect, always-cooperate) | prisoner's-dilemma payoff of the recorded interaction |
| `Popgen/ReciprocityCrowd-v0` | the same, among 31 partners whose types are drawn per episode | as above |

Multi-agent runs use the PettingZoo `ParallelEnv` factories
`popgen_gym.parallel.reciprocity_parallel_v0()` and `wellbeing_parallel_v0()`.
The contract (spaces, rewards, determinism scope, limitations) is in
[`docs/environment.md`](docs/environment.md). The baselines and how to
reproduce them are in [`docs/baselines.md`](docs/baselines.md).

## Features

- **Massive Scale**: Simulate 100K+ agents using LLM archetypes and efficient batching
- **Human-like Cognition**: Memory, emotions, needs, personality traits based on psychological research
- **LLM-Driven Decisions**: Agents reason and converse using language models
- **Extensible Human Condition**: Plugin architecture for modeling any aspect of human life
- **Distributed Execution**: Hierarchical region-based clustering via NNG
- **Persistent State**: WAL + Sled for durable, recoverable simulations
- **Custom DSL**: TOML-based agent templates + declarative world rules

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Cluster                                  │
├─────────────────────────────────────────────────────────────────┤
│  ┌────────────┐     ┌────────────┐     ┌────────────┐          │
│  │  Region A  │◄───►│  Region B  │◄───►│  Region C  │          │
│  │  (Worker)  │     │  (Worker)  │     │  (Worker)  │          │
│  └─────┬──────┘     └─────┬──────┘     └─────┬──────┘          │
│        │                  │                  │                  │
│  ┌─────▼──────┐     ┌─────▼──────┐     ┌─────▼──────┐          │
│  │  Agents    │     │  Agents    │     │  Agents    │          │
│  │  ┌──────┐  │     │  ┌──────┐  │     │  ┌──────┐  │          │
│  │  │Memory│  │     │  │Memory│  │     │  │Memory│  │          │
│  │  │Emotion│ │     │  │Emotion│ │     │  │Emotion│ │          │
│  │  │Needs │  │     │  │Needs │  │     │  │Needs │  │          │
│  │  └──────┘  │     │  └──────┘  │     │  └──────┘  │          │
│  └────────────┘     └────────────┘     └────────────┘          │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    LLM Layer                              │   │
│  │  Archetypes → Batching → Rate Limiting → Cache → API     │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Rust 1.75+
- OpenAI API key (or compatible LLM API)

### Installation

```bash
git clone https://github.com/skelf-labs/popgen
cd popgen
cargo build --release
```

### Running a Simulation

```bash
# Run the bundled village scenario headlessly (prints live population stats)
cargo run --release -- run examples/village/scenario.toml

# Run for a fixed number of ticks, then save a resumable snapshot
cargo run --release -- run examples/village/scenario.toml --ticks 1000 --snapshot data/snapshot.json

# Override the agent count (when the scenario has no [[population]] groups)
cargo run --release -- --agents 500 run examples/village/scenario.toml

# Check a scenario file parses and references valid templates
cargo run --release -- validate examples/village/scenario.toml

# Generate a world graph
cargo run --release -- generate --output world.json --homes 100 --layout districts

# Serve the web UI (resumes data/snapshot.json if present, else spawns demo agents)
cargo run --release -- serve --open
```

The simulation runs until it reaches the scenario's `ticks` count (or `--ticks`),
or until you press `Ctrl-C`. A snapshot written by `run --snapshot` can be loaded
by `serve` to visualize a previously computed run.

### Scenario Configuration

A scenario is a TOML file describing the population and timing. See
[`examples/village/scenario.toml`](examples/village/scenario.toml):

```toml
name = "Village"

[simulation]
agents = 100            # default count, used when no [[population]] groups are given
ticks_per_second = 20
ticks = 600             # stop after N ticks (omit to run until Ctrl-C)
seed = 42               # optional, for reproducible runs

[world]
width = 1000.0
height = 1000.0

# Agent templates. Unspecified traits are randomized; unspecified needs use defaults.
[templates.villager]
traits = { openness = 0.6, conscientiousness = 0.7, extraversion = 0.5 }
needs  = { social = 0.8, financial = 0.5 }

# Population composition (overrides simulation.agents).
[[population]]
template = "villager"
count = 100
```

> **Note:** LLM-driven decisions are not yet wired into the headless runner —
> agents currently act on a need-driven heuristic (eat / sleep / work / talk /
> wander). Distributed `worker`/`coordinator` modes are also not yet implemented.

## Agent Definition DSL

Define agent templates using TOML:

```toml
[agent.template "villager"]
traits.openness = 0.6
traits.conscientiousness = 0.7
traits.extraversion = 0.5
traits.agreeableness = 0.6
traits.neuroticism = 0.4

needs.social = 0.8
needs.safety = 0.5
needs.financial = 0.5

goals = ["maintain_relationships", "find_work", "stay_healthy"]

[agent.template "merchant"]
extends = "villager"
traits.extraversion = 0.8
traits.conscientiousness = 0.8
goals = ["maximize_profit", "build_reputation", "expand_network"]
```

## World Rules DSL

Define emergent behaviors with declarative rules:

```
rule morning_routine {
    when: time.hour >= 6 && time.hour < 9 && agent.is_home()
    probability: 0.9
    effect: {
        satisfy_need(agent, "physiological", 0.3)
        schedule_action(agent, "commute_to_work", delay: "30m")
    }
}

rule gossip_spread {
    when: agent.relationship(other).trust > 0.5 && agent.has_news()
    probability: 0.3
    effect: {
        share_knowledge(agent, other, agent.recent_observation())
        update_relationship(agent, other, +0.05)
    }
    llm_prompt: "{{agent.name}} shares gossip with {{other.name}}..."
}

rule desperation_behavior {
    when: agent.needs.financial < 0.2 && agent.traits.conscientiousness < 0.4
    probability: (0.2 - agent.needs.financial) * 0.5
    effect: {
        attempt_theft(agent, nearby_target())
        update_stress(agent, +0.3)
    }
}
```

## Cognitive Model

Each agent has a rich cognitive model based on psychological research:

### Memory System (Stanford Generative Agents)

- **Memory Stream**: Complete record of experiences in natural language
- **Retrieval Scoring**: `score = recency + importance + relevance`
- **Reflection**: Periodic synthesis of memories into higher-level insights
- **Tiered Storage**: Working memory → Compressed context → Archival (sled)

### Emotional Model (PAD)

- **Pleasure**: Negative to positive valence
- **Arousal**: Calm to excited
- **Dominance**: Submissive to dominant

### Needs (Maslow-inspired)

- Physiological, Safety, Social, Esteem, Financial

### Personality (Big Five)

- Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism

## Life Simulation Systems

PopGen includes built-in systems for realistic human simulation:

| System | Description |
|--------|-------------|
| **Demographics** | Birth, aging, death, family relationships |
| **Economy** | Work, income, employment, organizations |
| **Mental Health** | Depression, anxiety, PTSD, coping mechanisms |
| **Crime** | Theft, assault, legal consequences, incarceration |
| **Transportation** | Movement, commuting, pathfinding |
| **Relationships** | Trust, closeness, sentiment, relationship types |

## Extensibility

Create custom condition systems to model any aspect of human life:

```rust
struct ReligionSystem;

impl ConditionSystem for ReligionSystem {
    type State = ReligionState;
    type Event = ReligionEvent;

    fn id(&self) -> ConditionId { "religion".into() }
    fn name(&self) -> &str { "Religion & Spirituality" }

    fn tick(&self, agent: &CoreState, state: &mut Self::State, ctx: &TickContext) -> Vec<Self::Event> {
        // Religious practices, faith effects on coping, etc.
    }

    fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String> {
        state.faith.map(|f| format!("{} practices {} with piety {:.1}",
            agent.name, f.name, state.piety))
    }
}
```

## Scaling with LLM Archetypes

For 100K+ agents, PopGen uses the archetype system inspired by MIT AgentTorch:

1. **Cluster agents** by demographic/behavioral similarity
2. **Query LLM once per archetype** per decision type
3. **Apply decisions with variation** to individual agents
4. **Cache archetype responses** for repeated situations

This reduces LLM API calls by 1000x+ while maintaining behavioral diversity.

## Research Foundations

PopGen incorporates insights from recent research:

- [Stanford Generative Agents](https://arxiv.org/abs/2304.03442) - Memory, retrieval, reflection
- [Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109) - Validation methodology
- [AgentSociety](https://arxiv.org/abs/2502.08691) - Large-scale async architecture
- [AgentTorch (MIT AAMAS 2025)](https://www.media.mit.edu/posts/new-paper-on-limits-of-agency-at-aamas-2025/) - LLM archetypes
- [MemGPT](https://memgpt.ai) - Tiered memory architecture

## Crate Structure

```
popgen/
├── popgen-core      # Agent types, cognitive model, plugin traits
├── popgen-runtime   # Async scheduler, event loop, tokio integration
├── popgen-llm       # LLM integration, batching, archetypes
├── popgen-dsl       # DSL parser and compiler
├── popgen-world     # Graph-based world, transportation
├── popgen-systems   # Built-in condition systems
├── popgen-persist   # Sled, WAL, serialization
├── popgen-cluster   # NNG, distribution, regions
└── popgen-cli       # Command-line interface
```

## Documentation

- [Architecture](docs/architecture.md) - Detailed system design
- [DSL Reference](docs/dsl-reference.md) - Full DSL syntax
- [Life Systems](docs/life-systems.md) - Built-in simulation systems
- [Plugin Guide](docs/plugin-guide.md) - Creating custom condition systems
- [Deployment](docs/deployment.md) - Single-node and cluster setup

## License

MIT OR Apache-2.0
