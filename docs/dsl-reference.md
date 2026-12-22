# PopGen DSL Reference

> **Status: design document.** Scenario files (see
> [`examples/village/scenario.toml`](../examples/village/scenario.toml)) and
> their agent templates work today. The rule layer and most of the syntax
> below are planned and not yet implemented (`popgen-dsl` is a placeholder),
> and the CLI currently supports the `ollama` and `mock` LLM providers only.
> See the [README](../README.md#status).

This document provides a complete reference for PopGen's domain-specific language.

## Overview

PopGen uses a two-layer DSL:
1. **TOML Layer**: Agent templates, system configuration
2. **Rule Layer**: Declarative world rules with conditions and effects

## Agent Templates (TOML)

### Basic Template

```toml
[agent.template "template_name"]
# Personality traits (Big Five, 0.0-1.0)
traits.openness = 0.5
traits.conscientiousness = 0.5
traits.extraversion = 0.5
traits.agreeableness = 0.5
traits.neuroticism = 0.5

# Initial needs (0.0-1.0, higher = more satisfied)
needs.physiological = 0.8
needs.safety = 0.7
needs.social = 0.5
needs.esteem = 0.5
needs.financial = 0.5

# Goals (array of goal identifiers)
goals = ["survive", "socialize", "work"]

# Initial location (optional)
location = "home"
```

### Template Inheritance

```toml
[agent.template "base_villager"]
traits.agreeableness = 0.6
needs.social = 0.7
goals = ["maintain_relationships", "find_work"]

[agent.template "merchant"]
extends = "base_villager"
traits.extraversion = 0.8
traits.conscientiousness = 0.8
goals = ["maximize_profit", "build_reputation"]
# Inherited: agreeableness = 0.6, social = 0.7

[agent.template "hermit"]
extends = "base_villager"
traits.extraversion = 0.2
traits.openness = 0.9
needs.social = 0.2
# Overrides social need
```

### Trait Distributions

Instead of fixed values, use distributions:

```toml
[agent.template "random_citizen"]
traits.openness = { distribution = "normal", mean = 0.5, std = 0.15 }
traits.extraversion = { distribution = "uniform", min = 0.3, max = 0.7 }
traits.neuroticism = { distribution = "beta", alpha = 2, beta = 5 }

# Conditional traits
[agent.template "anxious_type"]
traits.neuroticism = { distribution = "normal", mean = 0.7, std = 0.1, min = 0.5 }
```

### Archetype Assignment

```toml
[agent.template "citizen"]
archetype_cluster = "demographics"  # Cluster by demographic factors
# OR
archetype_cluster = "personality"   # Cluster by Big Five traits
# OR
archetype_cluster = "custom"
archetype_features = ["age", "income", "education"]
```

## System Configuration (TOML)

### Simulation Settings

```toml
[simulation]
# Number of agents to create
agents = 10000

# Tick rate in milliseconds
tick_rate_ms = 100

# Virtual time scale (1.0 = real-time, 10.0 = 10x faster)
time_scale = 1.0

# Random seed (optional, for reproducibility)
seed = 12345

# Maximum simulation duration
max_duration = "7d"  # 7 days
```

### LLM Configuration

```toml
[llm]
provider = "openai"  # openai, anthropic, local
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

# Rate limiting
max_requests_per_minute = 500
max_tokens_per_minute = 100000

# Batching
batch_size = 10
batch_timeout_ms = 100

# Caching
cache_enabled = true
cache_ttl_secs = 3600

# Tiered decision thresholds
[llm.tiers]
rule_based_threshold = 0.3    # Below this, use rules
archetype_threshold = 0.6     # Below this, use archetype cache
local_model_threshold = 0.8   # Below this, use local embeddings
# Above 0.8: full LLM call
```

### Memory Configuration

```toml
[memory]
# Working memory size
working_memory_size = 20

# Memory stream limits
max_memories = 1000
max_memories_per_day = 100

# Retrieval settings
retrieval_k = 10
recency_decay = 0.995

# Reflection settings
reflection_threshold = 150.0
reflection_questions = 3
max_reflection_depth = 3

# Importance scoring
importance_model = "llm"  # llm, heuristic
```

### Persistence Configuration

```toml
[persistence]
data_dir = "./data"

# WAL settings
wal_buffer_size = "64MB"
wal_flush_interval_ms = 100

# Snapshot settings
snapshot_interval_secs = 300
keep_snapshots = 5

# Embedded database settings
db_cache_size = "1GB"
```

### Condition Systems

```toml
[systems.demographics]
enabled = true
[systems.demographics.mortality]
base_rate_by_age = { "0-18" = 0.0001, "18-40" = 0.0005, "40-60" = 0.002, "60+" = 0.01 }
health_multiplier = true

[systems.demographics.fertility]
age_range = [18, 45]
relationship_requirement = 0.7

[systems.economy]
enabled = true
unemployment_rate = 0.05
wage_distribution = "log_normal"
min_wage = 15.0

[systems.mental_health]
enabled = true
stress_decay_rate = 0.01
therapy_effectiveness = 0.3

[systems.crime]
enabled = true
types = ["theft", "assault", "fraud"]
enforcement_rate = 0.3
```

## World Rules

### Basic Rule Syntax

```
rule rule_name {
    when: <condition_expression>
    probability: <float 0.0-1.0>  // optional
    cooldown: <duration>          // optional
    priority: <integer>           // optional
    effect: {
        <effect_statements>
    }
    llm_prompt: "<template>"      // optional
}
```

### Condition Expressions

**Agent Properties:**
```
agent.id
agent.name
agent.traits.openness
agent.traits.conscientiousness
agent.traits.extraversion
agent.traits.agreeableness
agent.traits.neuroticism
agent.needs.physiological
agent.needs.safety
agent.needs.social
agent.needs.esteem
agent.needs.financial
agent.emotion.pleasure
agent.emotion.arousal
agent.emotion.dominance
agent.location
```

**System-specific Properties:**
```
agent.demographics.age
agent.demographics.health
agent.economy.income
agent.economy.job
agent.mental_health.stress
agent.mental_health.mood
```

**Relationships:**
```
agent.relationship(other).trust
agent.relationship(other).closeness
agent.relationship(other).sentiment
agent.relationship(other).kind
agent.knows(other)
```

**Spatial:**
```
agent.is_home()
agent.is_at_work()
agent.can_see(other)
agent.distance_to(other)
agent.nearby_agents()
agent.nearby_agents(radius: 100)
```

**Temporal:**
```
time.hour
time.day
time.weekday
time.is_weekend
time.is_night
```

**Operators:**
```
&&    // AND
||    // OR
!     // NOT
==    // equals
!=    // not equals
<     // less than
<=    // less than or equal
>     // greater than
>=    // greater than or equal
```

### Effect Statements

**Need Modification:**
```
satisfy_need(agent, "social", 0.2)
reduce_need(agent, "financial", 0.1)
```

**Relationship Modification:**
```
update_relationship(agent, other, +0.1)
update_trust(agent, other, -0.2)
set_relationship_kind(agent, other, "friend")
```

**Emotional Modification:**
```
update_emotion(agent, pleasure: +0.2, arousal: -0.1)
update_stress(agent, +0.3)
```

**Memory:**
```
add_observation(agent, "{{agent.name}} saw {{other.name}} at the market")
share_knowledge(agent, other, agent.recent_observation())
```

**Movement:**
```
move_to(agent, "market")
move_toward(agent, other)
schedule_movement(agent, "work", delay: "1h")
```

**Actions:**
```
initiate_conversation(agent, other)
end_conversation(agent, other)
perform_action(agent, "work", duration: "8h")
schedule_action(agent, "sleep", delay: "12h")
```

**System-specific:**
```
attempt_theft(agent, target)
report_crime(agent, crime_id)
seek_therapy(agent)
apply_for_job(agent, organization)
```

### LLM Prompt Templates

Use Handlebars-style templates:

```
llm_prompt: "{{agent.name}}, a {{agent.demographics.age}}-year-old {{agent.economy.job}}, considers their options. They are feeling {{agent.emotion.describe()}} and their most urgent need is {{agent.needs.most_urgent()}}. What do they decide to do?"
```

**Available Variables:**
- `{{agent.*}}` - All agent properties
- `{{other.*}}` - Other agent in interaction
- `{{context}}` - Situation context
- `{{memories}}` - Retrieved relevant memories

### Example Rules

**Morning Routine:**
```
rule morning_routine {
    when: time.hour >= 6 && time.hour < 9 && agent.is_home()
    probability: 0.9
    cooldown: "1d"
    effect: {
        satisfy_need(agent, "physiological", 0.3)
        update_emotion(agent, arousal: +0.1)
        schedule_action(agent, "commute_to_work", delay: "30m")
    }
}
```

**Gossip Spreading:**
```
rule gossip_spread {
    when: agent.relationship(other).trust > 0.5 &&
          agent.has_recent_observation() &&
          agent.can_see(other)
    probability: 0.3
    effect: {
        share_knowledge(agent, other, agent.recent_observation())
        update_relationship(agent, other, +0.05)
        add_observation(agent, "{{agent.name}} shared news with {{other.name}}")
    }
    llm_prompt: "{{agent.name}} decides to share some gossip with {{other.name}}. What do they say about {{agent.recent_observation()}}?"
}
```

**Desperation Behavior:**
```
rule desperation_theft {
    when: agent.needs.financial < 0.2 &&
          agent.traits.conscientiousness < 0.4 &&
          !agent.economy.has_job()
    probability: (0.2 - agent.needs.financial) * 0.5
    effect: {
        attempt_theft(agent, nearby_target())
        update_stress(agent, +0.3)
        update_emotion(agent, pleasure: -0.2, dominance: +0.1)
    }
}
```

**Grief Response:**
```
rule grief_response {
    when: event.type == "death" &&
          agent.relationship(event.deceased).closeness > 0.8
    priority: 100
    effect: {
        add_condition(agent, "grief", { loss: event.deceased })
        reduce_need(agent, "social", 0.3)
        update_emotion(agent, pleasure: -0.8, arousal: -0.3)
        schedule_action(agent, "mourning_period", duration: "7d")
    }
}
```

**Social Gathering:**
```
rule organize_party {
    when: agent.traits.extraversion > 0.7 &&
          agent.needs.social < 0.5 &&
          time.is_weekend
    probability: 0.1
    cooldown: "30d"
    effect: {
        create_event(agent, "party", {
            location: agent.home,
            time: time.now + "6h",
            invitees: agent.friends()
        })
    }
    llm_prompt: "{{agent.name}} is feeling social and decides to throw a party. Who do they invite and what kind of party is it?"
}
```

## Plugin DSL Extensions

Plugins can extend the DSL with custom syntax:

```toml
# Religion plugin configuration
[systems.religion]
enabled = true
faiths = ["christianity", "islam", "buddhism", "atheism", "spiritual"]
default_distribution = { atheism = 0.3, christianity = 0.4, islam = 0.15, buddhism = 0.1, spiritual = 0.05 }

# Education plugin configuration
[systems.education]
enabled = true
levels = ["none", "primary", "secondary", "tertiary", "postgrad"]
effects_on_income = true
```

Plugin-specific rule conditions:
```
rule religious_comfort {
    when: agent.mental_health.stress > 0.7 &&
          agent.religion.faith != null &&
          agent.religion.piety > 0.5
    effect: {
        update_stress(agent, -0.2)
        satisfy_need(agent, "esteem", 0.1)
    }
}
```

## Validation

Run the validator to check your configuration:

```bash
popgen validate config.toml scenario.rules
```

The validator checks:
- TOML syntax
- Rule syntax
- Template inheritance cycles
- Undefined references
- Type mismatches
- Probability ranges
