# PopGen Plugin Guide

This guide explains how to create custom condition systems (plugins) to extend PopGen with new aspects of the human condition.

## Overview

The human condition is vast—no simulation can model everything. PopGen's plugin architecture lets you add new systems for:

- Religion & spirituality
- Education & learning
- Politics & civic engagement
- Hobbies & interests
- Sexuality & identity
- Culture & traditions
- Health & medical conditions
- And more...

## The ConditionSystem Trait

Every plugin implements the `ConditionSystem` trait:

```rust
use popgen_core::plugin::*;
use popgen_core::agent::CoreState;
use popgen_core::ids::ConditionId;
use serde::Serialize;

pub trait ConditionSystem: Send + Sync + 'static {
    /// State type stored per-agent
    type State: Serialize + Default + Send + Sync;

    /// Events this system can emit
    type Event: Serialize + Send + Sync;

    /// Unique identifier
    fn id(&self) -> ConditionId;

    /// Human-readable name
    fn name(&self) -> &str;

    /// Description of what this system models
    fn description(&self) -> &str;

    /// Initialize state for a new agent
    fn init_agent(&self, agent: &CoreState, rng: &mut dyn RngCore) -> Self::State;

    /// Process a simulation tick
    fn tick(
        &self,
        agent: &CoreState,
        state: &mut Self::State,
        ctx: &TickContext,
    ) -> Vec<Self::Event>;

    /// React to events from other systems
    fn on_event(&self, agent: &CoreState, state: &mut Self::State, event: &AnyEvent);

    /// Provide context for LLM prompts
    fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String>;

    /// DSL schema for configuration (optional)
    fn dsl_schema(&self) -> Option<DslSchema> {
        None
    }
}
```

## Example: Religion Plugin

Let's build a complete religion/spirituality plugin.

### Step 1: Define State

```rust
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Unique identifier for a faith/religion
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FaithId(pub u32);

/// Per-agent religious state
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReligionState {
    /// Current faith (None = atheist/agnostic)
    pub faith: Option<FaithId>,

    /// Piety/devotion level (0.0-1.0)
    pub piety: f32,

    /// Religious practices engaged in
    pub practices: SmallVec<[PracticeId; 4]>,

    /// Spiritual experiences
    pub experiences: Vec<SpiritualExperience>,

    /// Religious community membership
    pub community: Option<CommunityId>,

    /// Doubt level (0.0-1.0)
    pub doubt: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunityId(pub u64);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpiritualExperience {
    pub kind: ExperienceKind,
    pub intensity: f32,
    pub timestamp: i64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum ExperienceKind {
    Peace,
    Awe,
    Connection,
    Revelation,
    Crisis,
}
```

### Step 2: Define Events

```rust
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ReligionEvent {
    /// Agent converted to a new faith
    Conversion {
        from: Option<FaithId>,
        to: Option<FaithId>,
    },

    /// Agent had a spiritual experience
    SpiritualExperience {
        kind: ExperienceKind,
        intensity: f32,
    },

    /// Agent joined a religious community
    JoinedCommunity {
        community: CommunityId,
    },

    /// Agent left a religious community
    LeftCommunity {
        community: CommunityId,
    },

    /// Agent's faith provided comfort during crisis
    FaithComfort {
        crisis_type: String,
        comfort_level: f32,
    },
}
```

### Step 3: Implement the Trait

```rust
use popgen_core::plugin::*;
use popgen_core::agent::CoreState;
use rand::Rng;

pub struct ReligionSystem {
    /// Available faiths in this simulation
    faiths: Vec<Faith>,
    /// Default faith distribution
    faith_distribution: Vec<(FaithId, f32)>,
}

struct Faith {
    id: FaithId,
    name: String,
    practices: Vec<Practice>,
    comfort_factor: f32,  // How much comfort faith provides
}

struct Practice {
    id: PracticeId,
    name: String,
    frequency: PracticeFrequency,
    piety_gain: f32,
}

enum PracticeFrequency {
    Daily,
    Weekly,
    Monthly,
    Yearly,
}

impl ConditionSystem for ReligionSystem {
    type State = ReligionState;
    type Event = ReligionEvent;

    fn id(&self) -> ConditionId {
        "religion".into()
    }

    fn name(&self) -> &str {
        "Religion & Spirituality"
    }

    fn description(&self) -> &str {
        "Models religious beliefs, practices, communities, and spiritual experiences"
    }

    fn init_agent(&self, agent: &CoreState, rng: &mut dyn RngCore) -> Self::State {
        // Assign faith based on distribution
        let roll: f32 = rng.random();
        let mut cumulative = 0.0;
        let mut faith = None;

        for (faith_id, probability) in &self.faith_distribution {
            cumulative += probability;
            if roll < cumulative {
                faith = Some(*faith_id);
                break;
            }
        }

        // Initial piety influenced by conscientiousness and agreeableness
        let base_piety = if faith.is_some() {
            (agent.traits.conscientiousness + agent.traits.agreeableness) / 2.0
        } else {
            0.0
        };

        ReligionState {
            faith,
            piety: base_piety,
            practices: SmallVec::new(),
            experiences: Vec::new(),
            community: None,
            doubt: 0.0,
        }
    }

    fn tick(
        &self,
        agent: &CoreState,
        state: &mut Self::State,
        ctx: &TickContext,
    ) -> Vec<Self::Event> {
        let mut events = Vec::new();

        // Only process if agent has faith
        let Some(faith_id) = state.faith else {
            return events;
        };

        let faith = self.faiths.iter().find(|f| f.id == faith_id);
        let Some(faith) = faith else {
            return events;
        };

        // Check for practice opportunities (ctx.time is a jiff::Timestamp;
        // view it as a UTC civil datetime to read the hour and weekday)
        let now = ctx.time.to_zoned_datetime(jiff::tz::TimeZone::UTC);
        let hour = now.hour();
        let weekday = now.weekday();

        for practice in &faith.practices {
            let should_practice = match practice.frequency {
                PracticeFrequency::Daily => hour == 7 || hour == 20,
                PracticeFrequency::Weekly => weekday == jiff::civil::Weekday::Sunday && hour == 10,
                _ => false,
            };

            if should_practice && state.piety > 0.3 {
                // Practicing increases piety
                state.piety = (state.piety + practice.piety_gain).min(1.0);

                // Small chance of spiritual experience
                let experience_chance = state.piety * 0.1;
                let mut rng = rand::rng();
                if rng.random::<f32>() < experience_chance {
                    let experience = SpiritualExperience {
                        kind: ExperienceKind::Peace,
                        intensity: rng.random::<f32>() * 0.5 + 0.5,
                        timestamp: ctx.time.as_second(),
                    };
                    state.experiences.push(experience.clone());
                    events.push(ReligionEvent::SpiritualExperience {
                        kind: experience.kind,
                        intensity: experience.intensity,
                    });
                }
            }
        }

        // Piety decays slightly without practice
        state.piety = (state.piety - 0.001).max(0.0);

        // High openness + low piety can lead to doubt
        if agent.traits.openness > 0.7 && state.piety < 0.3 {
            state.doubt = (state.doubt + 0.01).min(1.0);

            // High doubt can lead to loss of faith
            if state.doubt > 0.9 {
                let old_faith = state.faith;
                state.faith = None;
                state.doubt = 0.0;
                events.push(ReligionEvent::Conversion {
                    from: old_faith,
                    to: None,
                });
            }
        }

        events
    }

    fn on_event(&self, agent: &CoreState, state: &mut Self::State, event: &AnyEvent) {
        match event {
            // Death of a loved one - faith can provide comfort
            AnyEvent::Death { agent_id, .. } => {
                // Check if deceased was close to this agent
                if let Some(rel) = agent.relationships.get(agent_id) {
                    if rel.closeness > 0.5 && state.faith.is_some() && state.piety > 0.5 {
                        // Faith provides comfort during grief
                        let comfort = state.piety * 0.3;
                        // This would reduce grief impact - coordinated with mental health system
                    }
                }
            }

            // High stress can either strengthen or weaken faith
            AnyEvent::EmotionChange { agent_id, emotion } if *agent_id == agent.id => {
                if emotion == "stressed" {
                    let mut rng = rand::rng();
                    if rng.random::<f32>() > 0.5 {
                        // Stress strengthens faith (seeking comfort)
                        state.piety = (state.piety + 0.05).min(1.0);
                    } else {
                        // Stress causes doubt
                        state.doubt = (state.doubt + 0.05).min(1.0);
                    }
                }
            }

            _ => {}
        }
    }

    fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String> {
        let faith = state.faith?;
        let faith_info = self.faiths.iter().find(|f| f.id == faith)?;

        let piety_desc = match state.piety {
            p if p > 0.8 => "devoutly",
            p if p > 0.5 => "regularly",
            p if p > 0.2 => "occasionally",
            _ => "nominally",
        };

        Some(format!(
            "{} {} practices {}",
            agent.name, piety_desc, faith_info.name
        ))
    }

    fn dsl_schema(&self) -> Option<DslSchema> {
        Some(DslSchema {
            config_fields: vec![
                ConfigField {
                    name: "faiths".to_string(),
                    field_type: FieldType::Array(Box::new(FieldType::String)),
                    description: "Available faiths in simulation".to_string(),
                    default: None,
                },
                ConfigField {
                    name: "default_distribution".to_string(),
                    field_type: FieldType::Map(
                        Box::new(FieldType::String),
                        Box::new(FieldType::Float),
                    ),
                    description: "Probability distribution of faiths".to_string(),
                    default: None,
                },
            ],
            rule_templates: vec![
                RuleTemplate {
                    name: "religious_comfort".to_string(),
                    description: "Faith provides comfort during crisis".to_string(),
                    example: r#"
rule religious_comfort {
    when: agent.mental_health.stress > 0.7 &&
          agent.religion.faith != null &&
          agent.religion.piety > 0.5
    effect: {
        update_stress(agent, -0.2)
        add_observation(agent, "{{agent.name}} found comfort in their faith")
    }
}
"#.to_string(),
                },
            ],
        })
    }
}
```

### Step 4: Register the Plugin

```rust
// In your simulation setup
use popgen_core::plugin::ConditionRegistry;

fn setup_simulation() -> ConditionRegistry {
    let mut registry = ConditionRegistry::new();

    // Register built-in systems
    registry.register(DemographicsSystem::new());
    registry.register(EconomySystem::new());
    registry.register(MentalHealthSystem::new());

    // Register custom plugin
    registry.register(ReligionSystem::new(config));

    registry
}
```

## Cross-System Communication

Plugins communicate through the event system:

### Emitting Events

```rust
fn tick(&self, agent: &CoreState, state: &mut Self::State, ctx: &TickContext) -> Vec<Self::Event> {
    let mut events = Vec::new();

    // Emit custom event
    events.push(ReligionEvent::Conversion {
        from: old_faith,
        to: new_faith,
    });

    events
}
```

### Receiving Events

```rust
fn on_event(&self, agent: &CoreState, state: &mut Self::State, event: &AnyEvent) {
    match event {
        AnyEvent::Death { agent_id, .. } => {
            // React to death event from demographics system
        }
        AnyEvent::Custom { source, kind, data } if source.0 == "mental_health" => {
            // React to custom event from mental health system
        }
        _ => {}
    }
}
```

## DSL Integration

### Configuration

Your plugin's configuration is defined in TOML:

```toml
[systems.religion]
enabled = true
faiths = ["christianity", "islam", "buddhism", "hinduism", "atheism"]
default_distribution = {
    christianity = 0.35,
    islam = 0.20,
    buddhism = 0.10,
    hinduism = 0.15,
    atheism = 0.20
}
```

### Rules

Users can write rules using your plugin's state:

```
rule weekly_worship {
    when: time.weekday == "sunday" &&
          time.hour == 10 &&
          agent.religion.faith != null &&
          agent.religion.piety > 0.3
    probability: 0.8
    effect: {
        move_to(agent, agent.religion.community.location)
        satisfy_need(agent, "social", 0.2)
    }
}
```

## Best Practices

### 1. Keep State Minimal

Only store what's necessary. Large state increases serialization cost.

```rust
// Good: Essential data only
pub struct EducationState {
    level: EducationLevel,
    years_completed: u8,
    current_institution: Option<InstitutionId>,
}

// Bad: Too much detail
pub struct EducationState {
    every_class_ever_taken: Vec<Class>,
    every_grade_ever_received: Vec<Grade>,
    every_teacher_name: Vec<String>,
    // ...
}
```

### 2. Use SmallVec for Small Collections

```rust
use smallvec::SmallVec;

// Stack-allocated for typical cases
pub practices: SmallVec<[PracticeId; 4]>,
```

### 3. Provide Meaningful LLM Context

```rust
fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String> {
    // Only return context when relevant
    if !state.is_relevant_to_current_situation() {
        return None;
    }

    // Be concise but informative
    Some(format!(
        "{} is a {} with {} years of education",
        agent.name,
        state.level.describe(),
        state.years_completed
    ))
}
```

### 4. Handle Edge Cases

```rust
fn tick(&self, agent: &CoreState, state: &mut Self::State, ctx: &TickContext) -> Vec<Self::Event> {
    // Early return if system doesn't apply
    if !state.is_active() {
        return Vec::new();
    }

    // Defensive coding
    let Some(value) = state.get_value() else {
        return Vec::new();
    };

    // ...
}
```

### 5. Document Your DSL Extensions

```rust
fn dsl_schema(&self) -> Option<DslSchema> {
    Some(DslSchema {
        config_fields: vec![
            ConfigField {
                name: "education_levels".to_string(),
                field_type: FieldType::Array(Box::new(FieldType::String)),
                description: "Available education levels from lowest to highest".to_string(),
                default: Some(r#"["none", "primary", "secondary", "tertiary", "postgrad"]"#.to_string()),
            },
        ],
        rule_templates: vec![
            RuleTemplate {
                name: "education_income_bonus".to_string(),
                description: "Higher education increases income potential".to_string(),
                example: "...".to_string(),
            },
        ],
    })
}
```

## Testing Your Plugin

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_init_agent() {
        let system = ReligionSystem::new_test();
        let agent = CoreState::test_agent();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let state = system.init_agent(&agent, &mut rng);

        assert!(state.piety >= 0.0 && state.piety <= 1.0);
    }

    #[test]
    fn test_faith_provides_comfort() {
        let system = ReligionSystem::new_test();
        let agent = CoreState::test_agent();
        let mut state = ReligionState {
            faith: Some(FaithId(1)),
            piety: 0.8,
            ..Default::default()
        };

        let event = AnyEvent::Death {
            agent_id: AgentId::new(),
            cause: "natural".to_string(),
        };

        system.on_event(&agent, &mut state, &event);

        // Verify faith-based coping was triggered
        // ...
    }
}
```

## Distribution

To distribute your plugin:

1. Create a new crate: `popgen-plugin-religion`
2. Depend on `popgen-core`
3. Export your `ConditionSystem` implementation
4. Document configuration and DSL extensions
5. Publish to crates.io

Users can then:

```toml
# In their Cargo.toml
[dependencies]
popgen-plugin-religion = "0.1"
```

```rust
// In their setup
registry.register(popgen_plugin_religion::ReligionSystem::new(config));
```
