# PopGen Life Simulation Systems

This document describes the built-in systems that model aspects of human life.

## Overview

PopGen includes several built-in condition systems that work together to create realistic human simulation:

| System | Description |
|--------|-------------|
| Demographics | Birth, aging, death, family relationships |
| Economy | Work, income, employment, organizations |
| Mental Health | Mood, stress, conditions, coping |
| Crime | Offenses, legal system, incarceration |
| Transportation | Movement, commuting, pathfinding |
| Relationships | Trust, closeness, social bonds |

## Demographics System

### Age and Life Stages

Agents progress through life stages based on age:

| Stage | Age Range | Characteristics |
|-------|-----------|-----------------|
| Child | 0-12 | Limited autonomy, dependent on parents |
| Adolescent | 13-17 | Growing independence, education focus |
| Young Adult | 18-35 | Career building, relationship formation |
| Adult | 36-55 | Peak earning, family responsibilities |
| Middle Age | 56-65 | Career consolidation, empty nest |
| Elder | 66+ | Retirement, health focus |

### Mortality

Mortality is modeled as a probability per time unit, influenced by:

- **Base rate by age**: Increases exponentially with age
- **Health multiplier**: Poor health increases risk
- **Lifestyle factors**: Stress, substance use
- **Environmental factors**: Crime, accidents

```toml
[systems.demographics.mortality]
base_rate_by_age = {
    "0-18" = 0.0001,
    "18-40" = 0.0005,
    "40-60" = 0.002,
    "60-80" = 0.01,
    "80+" = 0.05
}
health_multiplier = true
```

### Birth and Reproduction

Births create new agents with inherited traits:

```toml
[systems.demographics.fertility]
age_range = [18, 45]
relationship_requirement = 0.7  # Closeness threshold
max_children = 4
pregnancy_duration = "270d"
```

Trait inheritance uses a blend of parent traits with mutation:

```rust
child_trait = (parent1_trait * 0.4 + parent2_trait * 0.4 + random * 0.2)
```

### Family Relationships

The system tracks family relationships:

- **Parent-Child**: Created at birth
- **Siblings**: Share at least one parent
- **Partners**: Romantic relationships with high closeness
- **Extended**: Grandparents, aunts/uncles, cousins

Family relationships receive bonus closeness and trust.

## Economy System

### Employment

Agents can be employed by organizations:

```rust
struct Employment {
    employer: OrganizationId,
    job: JobType,
    schedule: WorkSchedule,
    income: f32,
    satisfaction: f32,
    tenure: Duration,
}
```

### Job Types

| Category | Examples | Traits Favored |
|----------|----------|----------------|
| Manual | Construction, Factory | Low openness, high conscientiousness |
| Service | Retail, Food | High extraversion, agreeableness |
| Professional | Engineering, Law | High conscientiousness, openness |
| Creative | Art, Design | High openness |
| Leadership | Management | High extraversion, dominance |

### Organizations

```rust
struct Organization {
    id: OrganizationId,
    name: String,
    kind: OrgKind,
    location: NodeId,
    employees: Vec<AgentId>,
    resources: Resources,
    reputation: f32,
}

enum OrgKind {
    Business,
    Government,
    NonProfit,
    Educational,
    Healthcare,
}
```

### Economic Actions

| Action | Effect |
|--------|--------|
| Work | Earn income, satisfy esteem need |
| Trade | Exchange goods/services |
| Purchase | Spend money, satisfy needs |
| JobSearch | Look for employment |
| StartBusiness | Create new organization |

### Income and Wealth

Income follows a log-normal distribution:

```toml
[systems.economy]
wage_distribution = "log_normal"
wage_mean = 50000
wage_std = 30000
min_wage = 15000
```

Financial need satisfaction correlates with income relative to expenses.

## Mental Health System

### Mood and Stress

```rust
struct MentalHealthState {
    baseline_mood: f32,      // Personality-based default
    current_mood: f32,       // Current state
    stress_level: f32,       // Accumulated stress
    resilience: f32,         // Stress resistance
}
```

Mood affects decision-making and LLM prompts.

### Mental Conditions

| Condition | Triggers | Effects |
|-----------|----------|---------|
| Depression | Prolonged low mood, loss | Reduced motivation, social withdrawal |
| Anxiety | Stress, trauma | Avoidance behavior, hypervigilance |
| PTSD | Traumatic events | Flashbacks, emotional numbing |
| Addiction | Substance use, stress | Compulsive behavior, tolerance |
| Grief | Death of close relation | Sadness, yearning, adjustment |

### Grief Stages

Based on Kübler-Ross model (non-linear):

1. **Denial**: Disbelief, emotional numbness
2. **Anger**: Frustration, irritability
3. **Bargaining**: What-if thinking
4. **Depression**: Deep sadness, withdrawal
5. **Acceptance**: Integration, new normal

### Coping Mechanisms

| Mechanism | Type | Effect |
|-----------|------|--------|
| Social Support | Adaptive | Reduces stress, improves mood |
| Exercise | Adaptive | Reduces stress, improves health |
| Therapy | Adaptive | Treats conditions, builds resilience |
| Substance Use | Maladaptive | Temporary relief, long-term harm |
| Isolation | Maladaptive | Avoids triggers, increases loneliness |
| Aggression | Maladaptive | Releases tension, damages relationships |

### Treatment

```toml
[systems.mental_health]
therapy_effectiveness = 0.3  # Per session improvement
therapy_cost = 150
medication_effectiveness = 0.2
social_support_factor = 0.1
```

## Crime System

### Crime Types

| Crime | Severity | Drivers |
|-------|----------|---------|
| Theft | Minor | Financial desperation, opportunity |
| Assault | Moderate | Anger, conflict escalation |
| Fraud | Moderate | Financial need, low conscience |
| Drug Dealing | Moderate | Financial need, social network |
| Murder | Severe | Extreme conflict, premeditation |
| Vandalism | Minor | Boredom, aggression |

### Crime Propensity

Propensity is calculated from multiple factors:

```rust
propensity = base_propensity
    * need_desperation_factor
    * trait_factor
    * opportunity_factor
    * deterrence_factor
```

Where:
- `need_desperation_factor`: Higher when financial/physiological needs unmet
- `trait_factor`: Lower conscientiousness increases propensity
- `opportunity_factor`: Based on environment, surveillance
- `deterrence_factor`: Based on enforcement rate, past punishment

### Legal System

```rust
struct LegalConsequence {
    crime: Crime,
    detected: bool,          // Witnessed or discovered
    reported: bool,          // Reported to authorities
    investigated: bool,      // Investigation opened
    arrested: bool,          // Suspect apprehended
    charged: bool,           // Formal charges filed
    convicted: bool,         // Found guilty
    sentence: Option<Sentence>,
}

enum Sentence {
    Fine { amount: f32 },
    CommunityService { hours: u32 },
    Probation { duration: Duration },
    Incarceration { duration: Duration },
}
```

### Incarceration Effects

While incarcerated, agents:
- Cannot work (job loss)
- Limited social interaction
- Increased stress
- Criminal network formation
- Reduced post-release opportunities

### Witness System

Crimes may be observed by nearby agents:
- Observation probability based on distance, attention
- Witnesses may report based on relationship to victim/perpetrator
- Reputation impact from observed crimes

## Transportation System

### World Graph

The world is represented as a graph:

```rust
struct WorldGraph {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

struct Node {
    id: NodeId,
    kind: NodeKind,
    position: (f64, f64),
    capacity: u32,
}

struct Edge {
    from: NodeId,
    to: NodeId,
    distance: f32,
    travel_mode: TravelMode,
    capacity: u32,
}
```

### Node Types

| Type | Examples | Purpose |
|------|----------|---------|
| Residential | Houses, Apartments | Home locations |
| Commercial | Shops, Offices | Work, shopping |
| Industrial | Factories, Warehouses | Manufacturing |
| Recreational | Parks, Gyms | Leisure |
| Transit | Stations, Stops | Transportation hubs |
| Public | Government, Schools | Services |

### Movement Modes

```rust
enum MovementMode {
    Walking { speed: f32 },                    // ~5 km/h
    PublicTransit { route: RouteId },          // Scheduled, shared
    PersonalVehicle { vehicle: VehicleId },    // On-demand, faster
    Rideshare { driver: AgentId },             // Social, cost-sharing
    Cycling { speed: f32 },                    // ~15 km/h
}
```

### Pathfinding

A* algorithm with cost function:

```rust
cost = distance_cost + time_cost + mode_preference + congestion_penalty
```

Agents consider:
- Travel time
- Physical effort
- Financial cost
- Social opportunity (rideshare)

### Commuting Patterns

Daily commute patterns emerge from:
- Home location
- Work location
- Work schedule
- Preferred travel mode
- Time constraints

## Relationships System

### Relationship Attributes

```rust
struct Relationship {
    trust: f32,           // -1.0 to 1.0
    closeness: f32,       // 0.0 to 1.0
    sentiment: f32,       // -1.0 to 1.0
    interaction_count: u32,
    last_interaction: Instant,
    kind: RelationshipKind,
}
```

### Relationship Kinds

| Kind | Trust Bonus | Closeness Bonus |
|------|-------------|-----------------|
| Acquaintance | 0 | 0 |
| Friend | +0.2 | +0.3 |
| Close Friend | +0.3 | +0.5 |
| Partner | +0.4 | +0.8 |
| Family | +0.3 | +0.5 |
| Coworker | +0.1 | +0.1 |
| Rival | -0.3 | +0.1 |

### Relationship Dynamics

Relationships evolve through:
- **Positive interactions**: Increase trust, closeness
- **Negative interactions**: Decrease trust, sentiment
- **Time decay**: Relationships fade without interaction
- **Shared experiences**: Accelerate bonding
- **Gossip**: Second-hand information affects sentiment

### Social Networks

Agents form clusters based on:
- Geographic proximity
- Shared organizations (work, school)
- Common interests (from traits)
- Family ties
- Transitive connections (friends of friends)

## System Interactions

The systems interact to create emergent behavior:

```
Economy (job loss) → Mental Health (stress increase)
                  → Crime (desperation theft)
                  → Demographics (health decline)

Mental Health (grief) → Relationships (seeking support)
                     → Economy (reduced productivity)
                     → Crime (coping substance use)

Crime (incarceration) → Economy (job loss)
                     → Relationships (family strain)
                     → Mental Health (depression)
```

## Configuration Example

Complete life systems configuration:

```toml
[systems.demographics]
enabled = true
[systems.demographics.mortality]
base_rate_by_age = { "0-18" = 0.0001, "18-40" = 0.0005, "40-60" = 0.002, "60+" = 0.01 }
[systems.demographics.fertility]
age_range = [18, 45]
relationship_requirement = 0.7

[systems.economy]
enabled = true
unemployment_rate = 0.05
wage_distribution = "log_normal"
min_wage = 15000

[systems.mental_health]
enabled = true
stress_decay_rate = 0.01
therapy_effectiveness = 0.3
social_support_factor = 0.1

[systems.crime]
enabled = true
types = ["theft", "assault", "fraud"]
enforcement_rate = 0.3
incarceration_effects = true

[systems.transportation]
enabled = true
default_speed = 5.0
congestion_modeling = true

[systems.relationships]
enabled = true
decay_rate = 0.001
interaction_bonus = 0.05
```
