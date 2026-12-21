//! Scenario loading for the `run` command.
//!
//! A scenario is a TOML file describing a simulation: how fast to tick, how
//! many ticks to run, the world size, named agent templates, and the
//! population composition. This is a pragmatic, self-contained loader (not the
//! full `popgen-dsl`), sufficient to drive headless local runs.
//!
//! ```toml
//! name = "Village"
//!
//! [simulation]
//! agents = 100            # default count when no [[population]] blocks are given
//! ticks_per_second = 10
//! ticks = 300             # stop after this many ticks (omit to run until Ctrl-C)
//! seed = 42               # optional, for reproducible runs
//!
//! [world]
//! width = 1000.0
//! height = 1000.0
//!
//! [templates.villager]
//! traits = { openness = 0.6, conscientiousness = 0.7, extraversion = 0.5 }
//! needs  = { social = 0.8, financial = 0.4 }
//!
//! [[population]]
//! template = "villager"
//! count = 100
//! ```

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use popgen_core::agent::CoreState;
use popgen_core::cognitive::{EmotionalState, NeedState};
use popgen_core::traits::Traits;
use popgen_core::AgentId;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

/// A full simulation scenario parsed from TOML.
#[derive(Debug, Deserialize)]
pub struct Scenario {
    /// Human-readable scenario name.
    #[serde(default = "default_name")]
    pub name: String,

    /// Simulation timing/size knobs.
    #[serde(default)]
    pub simulation: SimulationConfig,

    /// World bounds used to place agents.
    #[serde(default)]
    pub world: WorldConfig,

    /// Named agent templates, referenced by population groups.
    #[serde(default)]
    pub templates: HashMap<String, Template>,

    /// Population composition. When empty, `simulation.agents` random agents
    /// are spawned instead.
    #[serde(default)]
    pub population: Vec<PopulationGroup>,

    /// Built-in condition systems (demographics, economy, mental health, crime).
    #[serde(default)]
    pub systems: SystemsConfig,

    /// LLM provider settings. When absent, agents use the need-driven heuristic
    /// (no LLM calls).
    pub llm: Option<LlmSettings>,

    /// Decision-tier routing settings (used only when `llm` is set).
    #[serde(default)]
    pub routing: RoutingSettings,

    /// Optional social-context signal (Schelling / row-4 study). When set,
    /// each LLM decision prompt is augmented with the count of nearby agents
    /// currently doing `signal_action` within `radius`. The heuristic ignores
    /// this — that's the structural gap the experiment tests.
    pub social: Option<SocialSettings>,

    /// Optional dyadic-pairing scheduler (row-3 / reciprocity / IPD study).
    /// When set, agents are paired up each tick and partner-interaction
    /// history is surfaced into the LLM's prompt. The heuristic is stateless
    /// and ignores it.
    pub reciprocity: Option<ReciprocitySettings>,
}

/// Configuration for the neighbor-action social signal (row 4 / Schelling).
#[derive(Debug, Clone, Deserialize)]
pub struct SocialSettings {
    /// Which action to count among nearby agents (e.g. `"attend_event"`).
    pub signal_action: String,
    /// Euclidean radius for "nearby" in world units.
    pub radius: f32,
}

/// Convert the scenario-level social settings into the runtime-level config.
pub fn social_signal_config(
    s: &Option<SocialSettings>,
) -> Option<popgen_runtime::config::SocialSignalConfig> {
    s.as_ref()
        .map(|x| popgen_runtime::config::SocialSignalConfig {
            signal_action: x.signal_action.clone(),
            radius: x.radius,
        })
}

/// Configuration for the dyadic-pairing scheduler (row-3 / reciprocity / IPD).
#[derive(Debug, Clone, Deserialize)]
pub struct ReciprocitySettings {
    /// How many recent interactions with the current partner to surface in
    /// the LLM's prompt (default 3).
    #[serde(default = "default_history_depth")]
    pub history_depth: usize,
    /// Optional prompt-framing variant. One of `"neutral"` (default),
    /// `"strategic"`, `"adversarial"`, `"maximise"`, `"fair"`. Used by the
    /// prompt-framing ablation.
    pub prompt_framing: Option<String>,
}

fn default_history_depth() -> usize {
    3
}

/// Convert the scenario-level reciprocity settings into the runtime-level
/// dyadic-pairing config.
pub fn dyadic_pairing_config(
    s: &Option<ReciprocitySettings>,
) -> Option<popgen_runtime::config::DyadicPairingConfig> {
    s.as_ref()
        .map(|x| popgen_runtime::config::DyadicPairingConfig {
            history_depth: x.history_depth,
            prompt_framing: x.prompt_framing.clone(),
        })
}

/// LLM provider settings.
#[derive(Debug, Clone, Deserialize)]
pub struct LlmSettings {
    /// "ollama" (Ollama / Ollama Cloud) or "mock".
    pub provider: String,
    /// Model name (e.g. "gpt-oss:20b").
    #[serde(default = "default_model")]
    pub model: String,
    /// Host base URL.
    #[serde(default = "default_host")]
    pub host: String,
    /// Sampling temperature (0.0 = deterministic; recommended for reproducibility).
    #[serde(default)]
    pub temperature: f32,
}

/// Decision-tier routing settings.
#[derive(Debug, Clone, Deserialize)]
pub struct RoutingSettings {
    /// "static-t0" | "static-t1" | "static-t2" | "static-t3" | "threshold".
    #[serde(default = "default_policy")]
    pub policy: String,
    /// Number of archetype clusters for T2 batching.
    #[serde(default = "default_clusters")]
    pub clusters: usize,
    /// T2 per-agent variation probability.
    #[serde(default = "default_variation")]
    pub variation: f32,
    /// Optional per-tick cap on full (T3) calls.
    pub budget_full_calls_per_tick: Option<usize>,
    /// Action menu offered to the LLM. When unset, the need-only vocabulary
    /// (matching the heuristic). Set a richer menu (e.g. add "help") to test the
    /// positive case where the heuristic is structurally unable to reproduce the
    /// LLM's behavior.
    pub actions: Option<Vec<String>>,
}

impl Default for RoutingSettings {
    fn default() -> Self {
        Self {
            policy: default_policy(),
            clusters: default_clusters(),
            variation: default_variation(),
            budget_full_calls_per_tick: None,
            actions: None,
        }
    }
}

/// The LLM action menu: the routing override, or the need-only default vocabulary.
pub fn decision_actions(routing: &RoutingSettings) -> Vec<String> {
    routing.actions.clone().unwrap_or_else(|| {
        ["eat", "sleep", "talk", "work", "walk"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    })
}

/// Configuration for the built-in condition systems.
#[derive(Debug, Deserialize)]
pub struct SystemsConfig {
    /// Whether to register and tick the condition systems.
    #[serde(default)]
    pub enabled: bool,
    /// Ticks per simulated day. Small values (e.g. 1) make daily systems act
    /// every tick — useful for short experiment runs.
    #[serde(default = "default_ticks_per_day")]
    pub ticks_per_day: u64,
}

impl Default for SystemsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ticks_per_day: default_ticks_per_day(),
        }
    }
}

/// Simulation timing and default population size.
#[derive(Debug, Deserialize)]
pub struct SimulationConfig {
    /// Default number of agents when no population groups are defined.
    #[serde(default = "default_agents")]
    pub agents: usize,

    /// Target ticks per second.
    #[serde(default = "default_tps")]
    pub ticks_per_second: u32,

    /// Total ticks to run before stopping. `None` runs until interrupted.
    pub ticks: Option<u64>,

    /// RNG seed for reproducible runs.
    pub seed: Option<u64>,

    /// Multiplier on the default need-decay rates. >1 creates scarcity (needs
    /// decay faster than one action/tick can replenish across all needs), making
    /// decision quality consequential. `None` = engine default (no scaling).
    pub need_decay_scale: Option<f32>,
}

/// Need-decay factors, optionally scaled to create scarcity.
pub fn need_decay_factors(scale: Option<f32>) -> popgen_core::cognitive::NeedDecayFactors {
    let mut nd = popgen_core::cognitive::NeedDecayFactors::default();
    if let Some(s) = scale {
        nd.physiological *= s;
        nd.safety *= s;
        nd.social *= s;
        nd.esteem *= s;
        nd.financial *= s;
    }
    nd
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            agents: default_agents(),
            ticks_per_second: default_tps(),
            ticks: None,
            seed: None,
            need_decay_scale: None,
        }
    }
}

/// World bounds for agent placement.
#[derive(Debug, Deserialize)]
pub struct WorldConfig {
    /// World width in meters.
    #[serde(default = "default_dim")]
    pub width: f32,
    /// World height in meters.
    #[serde(default = "default_dim")]
    pub height: f32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            width: default_dim(),
            height: default_dim(),
        }
    }
}

/// An agent template: trait/need overrides applied on top of defaults.
#[derive(Debug, Default, Deserialize)]
pub struct Template {
    /// Big Five trait overrides (unspecified traits are randomized).
    #[serde(default)]
    pub traits: TraitsSpec,
    /// Initial need overrides (unspecified needs use defaults).
    #[serde(default)]
    pub needs: NeedsSpec,
    /// Optional scripted-action override. Agents from this template ignore
    /// the decision pipeline (heuristic and LLM both) and play `forced_action`
    /// every tick. Used for adversarial-partner experiments such as
    /// `examples/society_reciprocity_adversarial/scenario.toml` where one
    /// half of the population is a hard-coded always-defect baseline.
    pub forced_action: Option<String>,
    /// Optional named scripted policy. Stateful per-partner adversaries:
    /// `"grim_trigger"` (cooperate until partner ever defects against this
    /// agent, then defect forever against that partner) and
    /// `"wsls"` (win-stay-lose-shift: repeat last own action if the partner
    /// cooperated last, switch otherwise). Mutually exclusive with
    /// `forced_action`; if both are set, `forced_policy` wins.
    pub forced_policy: Option<String>,
}

/// Optional Big Five trait overrides.
#[derive(Debug, Default, Deserialize)]
pub struct TraitsSpec {
    pub openness: Option<f32>,
    pub conscientiousness: Option<f32>,
    pub extraversion: Option<f32>,
    pub agreeableness: Option<f32>,
    pub neuroticism: Option<f32>,
}

impl TraitsSpec {
    /// Produce per-agent traits: random baseline with specified values pinned.
    fn to_traits(&self, rng: &mut StdRng) -> Traits {
        let mut t = Traits::random(rng);
        if let Some(v) = self.openness {
            t.openness = v;
        }
        if let Some(v) = self.conscientiousness {
            t.conscientiousness = v;
        }
        if let Some(v) = self.extraversion {
            t.extraversion = v;
        }
        if let Some(v) = self.agreeableness {
            t.agreeableness = v;
        }
        if let Some(v) = self.neuroticism {
            t.neuroticism = v;
        }
        t.clamp();
        t
    }
}

/// Optional initial need overrides.
#[derive(Debug, Default, Deserialize)]
pub struct NeedsSpec {
    pub physiological: Option<f32>,
    pub safety: Option<f32>,
    pub social: Option<f32>,
    pub esteem: Option<f32>,
    pub financial: Option<f32>,
}

impl NeedsSpec {
    /// Returns overridden needs, or `None` if nothing was specified (keep defaults).
    fn to_needs(&self) -> Option<NeedState> {
        if self.physiological.is_none()
            && self.safety.is_none()
            && self.social.is_none()
            && self.esteem.is_none()
            && self.financial.is_none()
        {
            return None;
        }
        let mut n = NeedState::default();
        if let Some(v) = self.physiological {
            n.physiological = v;
        }
        if let Some(v) = self.safety {
            n.safety = v;
        }
        if let Some(v) = self.social {
            n.social = v;
        }
        if let Some(v) = self.esteem {
            n.esteem = v;
        }
        if let Some(v) = self.financial {
            n.financial = v;
        }
        Some(n)
    }
}

/// A group of agents instantiated from a template.
#[derive(Debug, Deserialize)]
pub struct PopulationGroup {
    /// Template name (must exist in `templates`).
    pub template: String,
    /// How many agents to spawn from this template.
    pub count: usize,
}

/// A single agent ready to be spawned into the runtime.
pub struct AgentSpec {
    pub core: CoreState,
    pub x: f32,
    pub y: f32,
    pub needs: Option<NeedState>,
    pub emotions: Option<EmotionalState>,
    /// Optional scripted-action override. When `Some(s)`, the agent ignores
    /// the decision pipeline (heuristic and LLM both) and plays `s` every
    /// tick. Used for adversarial-partner experiments.
    pub forced_action: Option<String>,
    /// Optional named scripted policy (`"grim_trigger"` or `"wsls"`).
    /// Stateful per-partner; resolved each tick by the runtime against
    /// the current pairing and the agent's dyadic history with that
    /// partner.
    pub forced_policy: Option<String>,
}

impl Scenario {
    /// Parse a scenario from a TOML file.
    pub fn load(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read scenario file: {}", path.display()))?;
        let scenario: Scenario = toml::from_str(&contents)
            .with_context(|| format!("failed to parse scenario file: {}", path.display()))?;
        scenario.validate()?;
        Ok(scenario)
    }

    /// Validate cross-references (e.g. population groups point at real templates).
    pub fn validate(&self) -> Result<()> {
        for group in &self.population {
            if !self.templates.contains_key(&group.template) {
                anyhow::bail!(
                    "population references unknown template '{}' (defined templates: {})",
                    group.template,
                    if self.templates.is_empty() {
                        "none".to_string()
                    } else {
                        self.templates
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                );
            }
        }
        Ok(())
    }

    /// Total agents this scenario will spawn, honoring an optional CLI override
    /// of the default (template-less) count.
    pub fn agent_count(&self, agents_override: Option<usize>) -> usize {
        if self.population.is_empty() {
            agents_override.unwrap_or(self.simulation.agents)
        } else {
            self.population.iter().map(|g| g.count).sum()
        }
    }

    /// Build the concrete list of agents to spawn.
    ///
    /// `agents_override` overrides the default count only when no population
    /// groups are defined.
    pub fn build_agents(&self, agents_override: Option<usize>) -> Vec<AgentSpec> {
        let mut rng = match self.simulation.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let total = self.agent_count(agents_override);
        let mut specs = Vec::with_capacity(total);
        let mut index = 0usize;

        // (template name or None for anonymous, count)
        let mut plan: Vec<(Option<&str>, usize)> = Vec::new();
        if self.population.is_empty() {
            plan.push((None, agents_override.unwrap_or(self.simulation.agents)));
        } else {
            for group in &self.population {
                plan.push((Some(group.template.as_str()), group.count));
            }
        }

        for (template_name, count) in plan {
            let template = template_name.and_then(|name| self.templates.get(name));
            for _ in 0..count {
                let traits = match template {
                    Some(t) => t.traits.to_traits(&mut rng),
                    None => Traits::random(&mut rng),
                };
                // Start from template/default needs, then add small per-agent
                // variation so otherwise-identical agents don't act in lockstep.
                let base_needs = template
                    .and_then(|t| t.needs.to_needs())
                    .unwrap_or_default();
                let needs = jitter_needs(base_needs, &mut rng);
                let label = template_name.unwrap_or("Agent");
                let mut core = CoreState {
                    // Deterministic ID from the seeded RNG so runs are reproducible.
                    id: AgentId::from_rng(&mut rng),
                    name: format!("{}_{}", label, index),
                    traits,
                    ..Default::default()
                };
                // Seed demographics when condition systems are active. A
                // declining age pyramid (more young than old, 0..85) is far more
                // realistic than uniform-over-adults; gender gates fertility.
                if self.systems.enabled {
                    let age = (85.0 * (1.0 - rng.gen::<f32>().sqrt())) as u32;
                    core.properties.insert("age".to_string(), age.to_string());
                    let gender = if rng.gen::<bool>() { "female" } else { "male" };
                    core.properties
                        .insert("gender".to_string(), gender.to_string());
                }
                let x = rng.gen::<f32>() * self.world.width;
                let y = rng.gen::<f32>() * self.world.height;
                let forced_action = template.and_then(|t| t.forced_action.clone());
                let forced_policy = template.and_then(|t| t.forced_policy.clone());
                specs.push(AgentSpec {
                    core,
                    x,
                    y,
                    needs: Some(needs),
                    emotions: None,
                    forced_action,
                    forced_policy,
                });
                index += 1;
            }
        }

        specs
    }
}

/// Apply ±0.1 uniform variation to each need, clamped to [0.0, 1.0].
fn jitter_needs(mut n: NeedState, rng: &mut StdRng) -> NeedState {
    let mut j = |base: f32| (base + (rng.gen::<f32>() - 0.5) * 0.2).clamp(0.0, 1.0);
    n.physiological = j(n.physiological);
    n.safety = j(n.safety);
    n.social = j(n.social);
    n.esteem = j(n.esteem);
    n.financial = j(n.financial);
    n
}

fn default_name() -> String {
    "Untitled Scenario".to_string()
}

fn default_agents() -> usize {
    100
}

fn default_tps() -> u32 {
    10
}

fn default_dim() -> f32 {
    1000.0
}

fn default_ticks_per_day() -> u64 {
    1
}

fn default_model() -> String {
    "gpt-oss:20b".to_string()
}

fn default_host() -> String {
    "https://api.ollama.com".to_string()
}

fn default_policy() -> String {
    "static-t3".to_string()
}

fn default_clusters() -> usize {
    16
}

fn default_variation() -> f32 {
    0.15
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_scenario() {
        let toml = r#"
            name = "Test"
            [simulation]
            agents = 50
            ticks = 100
        "#;
        let scenario: Scenario = toml::from_str(toml).unwrap();
        assert_eq!(scenario.name, "Test");
        assert_eq!(scenario.simulation.agents, 50);
        assert_eq!(scenario.simulation.ticks, Some(100));
        assert_eq!(scenario.agent_count(None), 50);
        assert_eq!(scenario.agent_count(Some(7)), 7);
        assert_eq!(scenario.build_agents(None).len(), 50);
    }

    #[test]
    fn parses_population_with_templates() {
        let toml = r#"
            [simulation]
            seed = 1
            [templates.villager]
            traits = { extraversion = 0.9 }
            needs = { social = 0.2 }
            [[population]]
            template = "villager"
            count = 5
        "#;
        let scenario: Scenario = toml::from_str(toml).unwrap();
        scenario.validate().unwrap();
        let agents = scenario.build_agents(None);
        assert_eq!(agents.len(), 5);
        // Pinned trait is applied exactly.
        assert_eq!(agents[0].core.traits.extraversion, 0.9);
        // Need override is applied, then jittered by at most ±0.1.
        let social = agents[0].needs.unwrap().social;
        assert!(
            (social - 0.2).abs() <= 0.1 + 1e-6,
            "social {social} out of jitter range"
        );
    }

    #[test]
    fn rejects_unknown_template() {
        let toml = r#"
            [[population]]
            template = "ghost"
            count = 1
        "#;
        let scenario: Scenario = toml::from_str(toml).unwrap();
        assert!(scenario.validate().is_err());
    }
}
