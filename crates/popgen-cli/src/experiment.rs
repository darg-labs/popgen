//! Decision-tier routing experiment: sweep policies × seeds, measure cost vs.
//! fidelity against a full-LLM reference run, and write a summary for offline
//! Pareto analysis.
//!
//! Runs are **step-locked** ([`popgen_runtime::Runtime::run_steplocked`]) so each
//! is deterministic and every tick is processed regardless of LLM latency. The
//! reference policy is `static-t3` (full per-agent LLM); every other policy is
//! scored against the reference with the same seed.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use popgen_core::agent::CoreState;
use popgen_core::cognitive::NeedState;
use popgen_core::AgentId;
use popgen_llm::{
    Budget, GenericLlmService, LearnedPolicy, LlmConfig, ProviderConfig, StaticPolicy,
    ThresholdPolicy, Tier, TieredRouter, FEATURE_DIM,
};
use popgen_runtime::integration::{SharedDecisionRouter, SharedLlmService};
use popgen_runtime::{RuntimeBuilder, RuntimeConfig};

use crate::metrics::{action_label, js_divergence, l1};
use crate::scenario::{LlmSettings, RoutingSettings, Scenario};

/// The reference policy every other policy is compared against.
const REFERENCE_POLICY: &str = "static-t3";

/// Canonical action classes for the distilled multiclass predictor (M7).
const ACTION_CLASSES: [&str; 7] = ["eat", "sleep", "talk", "work", "walk", "help", "other"];

/// Index of an action string's canonical class.
fn action_class(action: &str) -> usize {
    let label = action_label(action);
    ACTION_CLASSES.iter().position(|&c| c == label).unwrap_or(5)
}

/// Outcome of a single (policy, seed) run.
struct RunResult {
    policy: String,
    seed: u64,
    population: usize,
    calls: usize,
    tokens: usize,
    /// Activity histogram aggregated over all ticks.
    actions: BTreeMap<&'static str, u64>,
    /// Tier usage histogram aggregated over all ticks.
    tiers: BTreeMap<&'static str, u64>,
    /// Condition-system outcome fractions (employed/depressed/...).
    macro_frac: BTreeMap<&'static str, f64>,
    /// Action chosen per (tick, agent) — for per-decision agreement with the
    /// reference run (same seed ⇒ same agents and tick sequence).
    per_decision: HashMap<(u64, AgentId), &'static str>,
    /// Fraction of decisions that were the prosocial "help" action (the
    /// cooperation rate — the macro-statistic for the positive case).
    help_rate: f64,
    /// Fraction of decisions that were the "attend_event" action (the
    /// conformity rate — the macro-statistic for the Schelling / row-4 study).
    attend_event_rate: f64,
    /// Fraction of decisions that were "cooperate" (the cooperation rate —
    /// the macro-statistic for the IPD / row-3 study).
    cooperate_rate: f64,
    /// Fraction of decisions that were "invest" (the savings/planning rate —
    /// the macro-statistic for the row-5 study).
    invest_rate: f64,
    /// P(cooperate | partner cooperated last with me). NaN if no such pair.
    /// Headline number for the row-3 / reciprocity study; tit-for-tat
    /// produces high `cond_coop_given_coop` and low `cond_coop_given_defect`.
    cond_coop_given_coop: f64,
    /// P(cooperate | partner defected last with me). NaN if no such pair.
    cond_coop_given_defect: f64,
    /// Raw counts behind the conditional-cooperation rates: numerator and
    /// denominator for each condition. Lets readers compute Fisher exact
    /// or binomial CIs offline.
    cond_k_given_coop: u64,
    cond_n_given_coop: u64,
    cond_k_given_defect: u64,
    cond_n_given_defect: u64,
    /// Per-decision rows for mixed-effects analysis. Each row is one
    /// LLM-agent decision in a paired interaction where a same-partner
    /// predecessor exists (the partner-action conditional applies).
    decisions: Vec<DecisionRow>,
}

/// One per-decision observation for mixed-effects modelling: the LLM
/// agent's action conditioned on the same-partner predecessor's action,
/// with the run-level grouping factors needed for clustered analysis.
#[derive(Debug, Clone)]
struct DecisionRow {
    policy: String,
    seed: u64,
    tick: u64,
    agent_id: String,
    partner_id: String,
    /// "cooperate" or "defect" (the partner's last action against this agent).
    partner_prev_action: String,
    /// The LLM agent's chosen action this tick. Usually "cooperate" or
    /// "defect"; may be a need-driven action under the unrestricted menu.
    my_action: String,
}

/// Fraction of decisions that disagree with the reference, matched by
/// (tick, agent). 0 = identical to the reference run; 1 = fully divergent.
fn disagreement(
    routed: &HashMap<(u64, AgentId), &'static str>,
    reference: &HashMap<(u64, AgentId), &'static str>,
) -> f64 {
    let mut common = 0u64;
    let mut disagree = 0u64;
    for (k, action) in routed {
        if let Some(ref_action) = reference.get(k) {
            common += 1;
            if action != ref_action {
                disagree += 1;
            }
        }
    }
    if common == 0 {
        0.0
    } else {
        disagree as f64 / common as f64
    }
}

/// Mean and sample standard deviation of a slice.
fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    (mean, var.sqrt())
}

/// Run the full sweep and write `summary.csv` + `results.json` to `out_dir`.
pub async fn run_experiment(
    scenario_path: &str,
    out_dir: PathBuf,
    seeds: Vec<u64>,
    policies: Vec<String>,
    ticks_override: Option<u64>,
    noise_floor: bool,
    model_override: Option<String>,
) -> anyhow::Result<()> {
    let path = Path::new(scenario_path);
    if !path.exists() {
        anyhow::bail!("scenario file not found: {}", path.display());
    }
    // Validate the scenario once and require an [llm] section.
    let base = Scenario::load(path)?;
    if base.llm.is_none() {
        anyhow::bail!("experiment requires an [llm] section in the scenario");
    }
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;

    // Ensure the reference policy is included and runs first per seed.
    let mut policy_list: Vec<String> = vec![REFERENCE_POLICY.to_string()];
    for p in &policies {
        if p != REFERENCE_POLICY {
            policy_list.push(p.clone());
        }
    }

    let mut results: Vec<RunResult> = Vec::new();
    for &seed in &seeds {
        for policy in &policy_list {
            tracing::info!("Running policy={} seed={}", policy, seed);
            let r = run_one(
                scenario_path,
                seed,
                policy,
                ticks_override,
                model_override.as_deref(),
            )
            .await?;
            tracing::info!(
                "  → pop {} | calls {} | tokens {} | tiers {:?}",
                r.population,
                r.calls,
                r.tokens,
                r.tiers
            );
            results.push(r);
        }

        // Noise floor: a second independent all-T3 run. Its disagreement vs the
        // reference is the irreducible floor from LLM sampling (+ resulting
        // trajectory drift) — any policy near it is as faithful as the LLM is to
        // itself.
        if noise_floor {
            let mut r = run_one(
                scenario_path,
                seed,
                "static-t3",
                ticks_override,
                model_override.as_deref(),
            )
            .await?;
            r.policy = "t3-noise-floor".to_string();
            tracing::info!(
                "  → noise floor (t3 vs t3): pop {} | calls {}",
                r.population,
                r.calls
            );
            results.push(r);
        }
    }

    write_summary(&out_dir, &results)?;
    tracing::info!("Wrote {} to {}", "summary.csv", out_dir.display());
    write_decisions(&out_dir, &results)?;
    tracing::info!("Wrote {} to {}", "decisions.csv", out_dir.display());
    Ok(())
}

/// Train the learned router on reference (full-LLM) runs.
///
/// Runs `static-t3` over the given seeds, labeling each decision by whether the
/// need-driven heuristic disagrees with the LLM, then fits a logistic regression
/// and writes the weights for `learned:<path>` routing.
pub async fn train(
    scenario_path: &str,
    out: PathBuf,
    seeds: Vec<u64>,
    ticks_override: Option<u64>,
    threshold: f32,
) -> anyhow::Result<()> {
    let path = Path::new(scenario_path);
    let base = Scenario::load(path)?;
    let llm = base
        .llm
        .clone()
        .ok_or_else(|| anyhow::anyhow!("train requires an [llm] section"))?;

    let mut samples: Vec<(Vec<f32>, f32)> = Vec::new(); // divergence labels (M6 router)
    let mut action_samples: Vec<(Vec<f32>, usize)> = Vec::new(); // action labels (M7 distill)
    let (mut heuristic_correct, mut total) = (0usize, 0usize);
    for &seed in &seeds {
        tracing::info!("Collecting reference samples: seed={}", seed);
        let mut scenario = Scenario::load(path)?;
        scenario.simulation.seed = Some(seed);
        let ticks = ticks_override.or(scenario.simulation.ticks).unwrap_or(200);

        let (_svc, router) = build_service_and_router(&llm, "static-t3", &scenario.routing)?;
        let config = RuntimeConfig {
            ticks_per_second: scenario.simulation.ticks_per_second,
            seed,
            need_decay: crate::scenario::need_decay_factors(scenario.simulation.need_decay_scale),
            decision_actions: crate::scenario::decision_actions(&scenario.routing),
            social_signal: crate::scenario::social_signal_config(&scenario.social),
            dyadic_pairing: crate::scenario::dyadic_pairing_config(&scenario.reciprocity),
            ..RuntimeConfig::default()
        };
        let runtime = RuntimeBuilder::new()
            .config(config)
            .decision_router(router)
            .build()
            .map_err(|e| anyhow::anyhow!("build runtime: {}", e))?;
        if scenario.systems.enabled {
            let registry = runtime.plugin_registry();
            for system in popgen_systems::SystemsRegistry::with_defaults_ticks_per_day(
                scenario.systems.ticks_per_day,
            )
            .into_systems()
            {
                registry.register(system);
            }
        }
        for spec in scenario.build_agents(None) {
            runtime.spawn_agent_full_scripted(
                spec.core,
                spec.x,
                spec.y,
                spec.needs,
                spec.emotions,
                spec.forced_action,
                spec.forced_policy,
            );
        }

        runtime
            .run_steplocked(ticks, |_tick, outcome| {
                for rec in &outcome.decisions {
                    let x = popgen_llm::feature_vector(&rec.features).to_vec();
                    let needs = NeedState {
                        physiological: rec.features.needs[0],
                        safety: rec.features.needs[1],
                        social: rec.features.needs[2],
                        esteem: rec.features.needs[3],
                        financial: rec.features.needs[4],
                    };
                    let ref_class = action_class(&rec.action);
                    let heuristic_class = action_class(needs.heuristic_action());
                    // M6: divergence label (heuristic disagrees with the LLM).
                    samples.push((
                        x.clone(),
                        if heuristic_class != ref_class {
                            1.0
                        } else {
                            0.0
                        },
                    ));
                    // M7: distillation target (the LLM's action class).
                    action_samples.push((x, ref_class));
                    if heuristic_class == ref_class {
                        heuristic_correct += 1;
                    }
                    total += 1;
                }
            })
            .await;
    }

    // M6 — divergence router weights.
    let (w, b) = crate::learned::train_logreg(&samples, FEATURE_DIM, 400, 0.5, 1e-4);
    let (acc, pos_rate) = crate::learned::report(&samples, &w, b, threshold);
    tracing::info!(
        "Router trained on {} samples (divergence rate {:.3}); train accuracy {:.3}",
        samples.len(),
        pos_rate,
        acc
    );
    crate::learned::save(
        &crate::learned::Weights {
            weights: w,
            bias: b,
            threshold,
        },
        &out,
    )?;
    tracing::info!("Wrote learned router weights to {}", out.display());

    // M7 — distillation: how well can a cheap model reproduce the LLM's action,
    // and does it beat the free heuristic? (The core "what does the LLM add?".)
    let distilled = crate::learned::train_multiclass(
        &action_samples,
        ACTION_CLASSES.len(),
        FEATURE_DIM,
        400,
        0.5,
        1e-4,
    );
    let distilled_correct = action_samples
        .iter()
        .filter(|(x, y)| crate::learned::predict_class(&distilled, x) == *y)
        .count();
    let denom = total.max(1) as f64;
    tracing::info!(
        "Distillation (vs LLM reference): heuristic action accuracy {:.1}% | distilled action accuracy {:.1}% \
         — the gap is what the LLM adds over a cheap learned policy",
        100.0 * heuristic_correct as f64 / denom,
        100.0 * distilled_correct as f64 / denom,
    );
    Ok(())
}

/// Run one (policy, seed) simulation step-locked and collect its metrics.
async fn run_one(
    scenario_path: &str,
    seed: u64,
    policy: &str,
    ticks_override: Option<u64>,
    model_override: Option<&str>,
) -> anyhow::Result<RunResult> {
    let mut scenario = Scenario::load(Path::new(scenario_path))?;
    scenario.simulation.seed = Some(seed); // drives agent generation
    let ticks = ticks_override.or(scenario.simulation.ticks).unwrap_or(200);

    // Cross-model ablation: --model overrides the scenario's llm.model. The
    // rest of the scenario (action menu, social signal, world, seed) stays
    // fixed so the only varying factor is the model under test.
    if let (Some(name), Some(llm_cfg)) = (model_override, scenario.llm.as_mut()) {
        llm_cfg.model = name.to_string();
    }

    let llm = scenario.llm.clone().expect("checked present");
    let (service, router) = build_service_and_router(&llm, policy, &scenario.routing)?;

    let config = RuntimeConfig {
        ticks_per_second: scenario.simulation.ticks_per_second,
        seed,
        need_decay: crate::scenario::need_decay_factors(scenario.simulation.need_decay_scale),
        decision_actions: crate::scenario::decision_actions(&scenario.routing),
        social_signal: crate::scenario::social_signal_config(&scenario.social),
        dyadic_pairing: crate::scenario::dyadic_pairing_config(&scenario.reciprocity),
        ..RuntimeConfig::default()
    };
    let runtime = RuntimeBuilder::new()
        .config(config)
        .decision_router(router)
        .build()
        .map_err(|e| anyhow::anyhow!("build runtime: {}", e))?;

    if scenario.systems.enabled {
        let registry = runtime.plugin_registry();
        for system in popgen_systems::SystemsRegistry::with_defaults_ticks_per_day(
            scenario.systems.ticks_per_day,
        )
        .into_systems()
        {
            registry.register(system);
        }
    }

    for spec in scenario.build_agents(None) {
        runtime.spawn_agent_full_scripted(
            spec.core,
            spec.x,
            spec.y,
            spec.needs,
            spec.emotions,
            spec.forced_action,
            spec.forced_policy,
        );
    }

    let mut actions: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut tiers: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut per_decision: HashMap<(u64, AgentId), &'static str> = HashMap::new();
    let snapshot = runtime
        .run_steplocked(ticks, |tick, outcome| {
            for rec in &outcome.decisions {
                let label = action_label(&rec.action);
                *actions.entry(label).or_insert(0) += 1;
                let tlabel = rec.tier.map(|t| t.label()).unwrap_or("heuristic");
                *tiers.entry(tlabel).or_insert(0) += 1;
                per_decision.insert((tick, rec.agent_id), label);
            }
        })
        .await;

    let m = service.metrics();
    let total_actions: u64 = actions.values().sum();
    let rate = |label: &str| -> f64 {
        actions.get(label).copied().unwrap_or(0) as f64 / total_actions.max(1) as f64
    };
    let help_rate = rate("help");
    let attend_event_rate = rate("attend_event");
    let cooperate_rate = rate("cooperate");
    let invest_rate = rate("invest");

    // Row-3 / reciprocity statistics: conditional cooperation rates and the
    // underlying raw counts, derived from the dyadic histories. For each
    // non-scripted agent, walk its (partner, my, theirs, tick) entries
    // chronologically; for each entry with a same-partner predecessor,
    // classify by the partner's previous action. Counts let Fisher exact
    // and binomial CIs be computed downstream.
    let cond_counts = conditional_cooperation_counts(&runtime);
    let cond_coop_given_coop = cond_counts.p_c();
    let cond_coop_given_defect = cond_counts.p_d();
    let decisions = extract_decision_rows(&runtime, policy, seed);

    Ok(RunResult {
        policy: policy.to_string(),
        seed,
        population: snapshot.len(),
        calls: m.calls,
        tokens: m.total_tokens(),
        actions,
        tiers,
        macro_frac: macro_fractions(&snapshot),
        per_decision,
        help_rate,
        attend_event_rate,
        cooperate_rate,
        invest_rate,
        cond_coop_given_coop,
        cond_coop_given_defect,
        cond_k_given_coop: cond_counts.k_given_coop,
        cond_n_given_coop: cond_counts.n_given_coop,
        cond_k_given_defect: cond_counts.k_given_defect,
        cond_n_given_defect: cond_counts.n_given_defect,
        decisions,
    })
}

/// Raw counts behind the conditional-cooperation metric (row-3 study).
/// Numerator = number of LLM-agent decisions that cooperated; denominator =
/// number of LLM-agent decisions for which a previous-with-this-partner
/// action of the given type exists. Fisher exact and CIs are computable
/// downstream from the pair `(k, n)`.
#[derive(Debug, Clone, Copy, Default)]
struct CondCoopCounts {
    /// Number of LLM-agent decisions whose action is `cooperate` and whose
    /// previous-with-this-partner action by the partner was `cooperate`.
    pub k_given_coop: u64,
    /// Denominator for `k_given_coop`.
    pub n_given_coop: u64,
    /// Number of LLM-agent decisions whose action is `cooperate` and whose
    /// previous-with-this-partner action by the partner was `defect`.
    pub k_given_defect: u64,
    /// Denominator for `k_given_defect`.
    pub n_given_defect: u64,
}

impl CondCoopCounts {
    fn p_c(&self) -> f64 {
        if self.n_given_coop == 0 {
            f64::NAN
        } else {
            self.k_given_coop as f64 / self.n_given_coop as f64
        }
    }
    fn p_d(&self) -> f64 {
        if self.n_given_defect == 0 {
            f64::NAN
        } else {
            self.k_given_defect as f64 / self.n_given_defect as f64
        }
    }
}

/// Compute the conditional-cooperation raw counts from the runtime's
/// dyadic histories. Agents with a scripted-action override (adversarial-
/// partner experiments) are excluded from both numerator and denominator so
/// their fixed-strategy behaviour does not contaminate the LLM-agent
/// cooperation statistics. The rate accessors `p_c()` / `p_d()` on the
/// returned struct give the conditional probabilities.
fn conditional_cooperation_counts(runtime: &popgen_runtime::Runtime) -> CondCoopCounts {
    let mut c = CondCoopCounts::default();
    for (_a, _p, prev, curr) in walk_paired_decisions(runtime) {
        let me_coop = curr.my_action.contains("cooperate");
        if prev.partner_action.contains("cooperate") {
            c.n_given_coop += 1;
            if me_coop {
                c.k_given_coop += 1;
            }
        } else if prev.partner_action.contains("defect") {
            c.n_given_defect += 1;
            if me_coop {
                c.k_given_defect += 1;
            }
        }
    }
    c
}

/// Extract per-decision rows for downstream mixed-effects analysis.
/// One row per (LLM agent, partner) windowed pair: the LLM agent's action
/// this tick, conditioned on the partner's action the previous tick.
fn extract_decision_rows(
    runtime: &popgen_runtime::Runtime,
    policy: &str,
    seed: u64,
) -> Vec<DecisionRow> {
    let mut out = Vec::new();
    for (agent, partner, prev, curr) in walk_paired_decisions(runtime) {
        let partner_prev_action = if prev.partner_action.contains("cooperate") {
            "cooperate"
        } else if prev.partner_action.contains("defect") {
            "defect"
        } else {
            // Skip non-game previous actions (the LLM picked a need-driven
            // action last time and there is no cooperate/defect signal to
            // condition on).
            continue;
        };
        out.push(DecisionRow {
            policy: policy.to_string(),
            seed,
            tick: curr.tick,
            agent_id: agent.0.to_string(),
            partner_id: partner.0.to_string(),
            partner_prev_action: partner_prev_action.to_string(),
            my_action: curr.my_action.clone(),
        });
    }
    out
}

/// Walk the runtime's dyadic histories and yield (agent, partner, prev, curr)
/// for every same-partner window pair on a non-scripted agent. Shared between
/// `conditional_cooperation_counts` and `extract_decision_rows`.
fn walk_paired_decisions(
    runtime: &popgen_runtime::Runtime,
) -> Vec<(
    popgen_core::AgentId,
    popgen_core::AgentId,
    popgen_runtime::actor::DyadicEntry,
    popgen_runtime::actor::DyadicEntry,
)> {
    use std::collections::HashMap as HM;
    let scripted = runtime.scripted_agent_ids();
    let mut by_pair: HM<
        (popgen_core::AgentId, popgen_core::AgentId),
        Vec<popgen_runtime::actor::DyadicEntry>,
    > = HM::new();
    for (agent, entry) in runtime.dyadic_entries() {
        if scripted.contains(&agent) {
            continue;
        }
        by_pair
            .entry((agent, entry.partner))
            .or_default()
            .push(entry);
    }
    for v in by_pair.values_mut() {
        v.sort_by_key(|e| e.tick);
    }
    let mut rows = Vec::new();
    for ((agent, partner), entries) in &by_pair {
        for w in entries.windows(2) {
            rows.push((*agent, *partner, w[0].clone(), w[1].clone()));
        }
    }
    rows
}

/// Build a fresh LLM service (kept concrete for cost metrics) and a router for
/// the given policy.
fn build_service_and_router(
    llm: &LlmSettings,
    policy: &str,
    routing: &RoutingSettings,
) -> anyhow::Result<(Arc<GenericLlmService>, SharedDecisionRouter)> {
    let provider_cfg = match llm.provider.as_str() {
        "ollama" => ProviderConfig::Ollama {
            host: llm.host.clone(),
            model: llm.model.clone(),
            api_key: std::env::var("OLLAMA_API_KEY").ok(),
        },
        "mock" => ProviderConfig::Mock,
        other => anyhow::bail!("unknown llm provider '{}'", other),
    };
    let config = LlmConfig {
        provider: provider_cfg,
        temperature: llm.temperature,
        ..LlmConfig::default()
    };
    let provider =
        popgen_llm::create_provider(&config).map_err(|e| anyhow::anyhow!("LLM provider: {}", e))?;
    let service = Arc::new(
        GenericLlmService::from_config(provider, &config)
            .map_err(|e| anyhow::anyhow!("LLM service: {}", e))?,
    );
    let svc: SharedLlmService = service.clone();

    let (k, v, budget) = (
        routing.clusters,
        routing.variation,
        routing.budget_full_calls_per_tick,
    );
    let apply_budget = |mut r: TieredRouter<StaticPolicy>| {
        r = r.with_clusters(k).with_variation(v);
        if let Some(b) = budget {
            r = r.with_budget(Budget::per_tick(b));
        }
        r
    };

    let router: SharedDecisionRouter = match policy {
        "static-t0" => Arc::new(apply_budget(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T0Heuristic),
        ))),
        "static-t1" => Arc::new(apply_budget(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T1Cache),
        ))),
        "static-t2" => Arc::new(apply_budget(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T2Batch),
        ))),
        "static-t3" => Arc::new(apply_budget(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T3Full),
        ))),
        // "threshold" or "threshold:N" — adaptive policy with an optional per-tick
        // full-call budget N (the most-uncertain agents keep T3, the rest are
        // demoted to T2). Tracing N draws the adaptive cost–fidelity curve.
        p if p == "threshold" || p.starts_with("threshold:") => {
            let budget_n = p
                .strip_prefix("threshold:")
                .and_then(|s| s.parse::<usize>().ok())
                .or(budget);
            let mut r = TieredRouter::new(svc, ThresholdPolicy::default())
                .with_clusters(k)
                .with_variation(v);
            if let Some(b) = budget_n {
                r = r.with_budget(Budget::per_tick(b));
            }
            Arc::new(r)
        }
        // "learned:<weights.json>[:N]" — the trained router, optional budget N.
        p if p.starts_with("learned:") => {
            let rest = p.strip_prefix("learned:").unwrap();
            let (path, budget_n) = match rest.rsplit_once(':') {
                Some((path, n)) if n.parse::<usize>().is_ok() => (path, n.parse::<usize>().ok()),
                _ => (rest, budget),
            };
            let w = crate::learned::load(Path::new(path))?;
            let arr: [f32; FEATURE_DIM] = w
                .weights
                .clone()
                .try_into()
                .map_err(|_| anyhow::anyhow!("weights length must be {}", FEATURE_DIM))?;
            let mut r = TieredRouter::new(svc, LearnedPolicy::new(arr, w.bias, w.threshold))
                .with_clusters(k)
                .with_variation(v);
            if let Some(b) = budget_n {
                // The learned router's cheap tier is the (faithful) heuristic, so
                // over-budget demotions fall back to T0, not lossy T2 batching.
                r = r.with_budget(Budget::per_tick(b).demoting_to(Tier::T0Heuristic));
            }
            Arc::new(r)
        }
        other => anyhow::bail!("unknown routing policy '{}'", other),
    };
    Ok((service, router))
}

/// Condition-system outcome fractions from a final snapshot.
fn macro_fractions(snapshot: &[(CoreState, (f32, f32))]) -> BTreeMap<&'static str, f64> {
    let mut out = BTreeMap::new();
    let n = snapshot.len();
    if n == 0 {
        return out;
    }
    let count = |key: &str| -> usize {
        snapshot
            .iter()
            .filter(|(c, _)| c.properties.get(key).map(|v| v == "true").unwrap_or(false))
            .count()
    };
    out.insert("employed", count("employed") as f64 / n as f64);
    out.insert("depressed", count("depressed") as f64 / n as f64);
    out.insert("anxious", count("anxious") as f64 / n as f64);
    out.insert("incarcerated", count("incarcerated") as f64 / n as f64);
    out
}

/// Write the per-decision CSV: one row per LLM-agent decision with a
/// same-partner predecessor. Used downstream for mixed-effects modelling
/// (action ~ partner_prev_action * model + (1 | seed/agent/partner)).
fn write_decisions(out_dir: &Path, results: &[RunResult]) -> anyhow::Result<()> {
    let mut csv =
        String::from("policy,seed,tick,agent_id,partner_id,partner_prev_action,my_action\n");
    for r in results {
        for d in &r.decisions {
            csv.push_str(&format!(
                "{},{},{},{},{},{},{}\n",
                d.policy,
                d.seed,
                d.tick,
                d.agent_id,
                d.partner_id,
                d.partner_prev_action,
                d.my_action,
            ));
        }
    }
    std::fs::write(out_dir.join("decisions.csv"), &csv)?;
    Ok(())
}

/// Write the cost–fidelity summary CSV (the experiment's headline artifact).
fn write_summary(out_dir: &Path, results: &[RunResult]) -> anyhow::Result<()> {
    // Reference run per seed for fidelity comparison.
    let mut reference: BTreeMap<u64, &RunResult> = BTreeMap::new();
    for r in results {
        if r.policy == REFERENCE_POLICY {
            reference.insert(r.seed, r);
        }
    }

    // Per-run rows.
    let mut csv = String::from(
        "policy,seed,population,calls,tokens,disagree_vs_ref,action_js_vs_ref,macro_l1_vs_ref,\
         help_rate,attend_event_rate,cooperate_rate,invest_rate,\
         cond_coop_given_coop,cond_coop_given_defect,\
         cond_k_given_coop,cond_n_given_coop,cond_k_given_defect,cond_n_given_defect,\
         employed,depressed,anxious,incarcerated\n",
    );
    // Collect per-policy series for aggregation.
    // Per policy: (tokens, disagree, calls) series.
    type PolicySeries = (Vec<f64>, Vec<f64>, Vec<f64>);
    let mut by_policy: BTreeMap<String, PolicySeries> = BTreeMap::new();
    for r in results {
        let (disagree, action_js, macro_l1) = match reference.get(&r.seed) {
            Some(refr) => (
                disagreement(&r.per_decision, &refr.per_decision),
                js_divergence(&r.actions, &refr.actions),
                l1(&r.macro_frac, &refr.macro_frac),
            ),
            None => (f64::NAN, f64::NAN, f64::NAN),
        };
        let f = |k: &str| r.macro_frac.get(k).copied().unwrap_or(0.0);
        // Render NaN as empty (CSV-friendly) for the conditional-cooperation
        // cells when a model never paired or never had a same-partner repeat.
        let nan_str = |x: f64| {
            if x.is_nan() {
                String::new()
            } else {
                format!("{:.3}", x)
            }
        };
        csv.push_str(&format!(
            "{},{},{},{},{},{:.4},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3}\n",
            r.policy, r.seed, r.population, r.calls, r.tokens, disagree, action_js, macro_l1,
            r.help_rate, r.attend_event_rate, r.cooperate_rate, r.invest_rate,
            nan_str(r.cond_coop_given_coop), nan_str(r.cond_coop_given_defect),
            r.cond_k_given_coop, r.cond_n_given_coop,
            r.cond_k_given_defect, r.cond_n_given_defect,
            f("employed"), f("depressed"), f("anxious"), f("incarcerated"),
        ));
        let e = by_policy.entry(r.policy.clone()).or_default();
        e.0.push(r.tokens as f64);
        e.1.push(disagree);
        e.2.push(r.calls as f64);
    }
    std::fs::write(out_dir.join("summary.csv"), &csv)?;

    // Aggregate across seeds — the cost–fidelity Pareto points.
    let mut agg =
        String::from("policy,n_seeds,mean_calls,mean_tokens,mean_disagree,std_disagree\n");
    for (policy, (tokens, disagree, calls)) in &by_policy {
        let (mc, _) = mean_std(calls);
        let (mt, _) = mean_std(tokens);
        let (md, sd) = mean_std(disagree);
        agg.push_str(&format!(
            "{},{},{:.1},{:.0},{:.4},{:.4}\n",
            policy,
            disagree.len(),
            mc,
            mt,
            md,
            sd
        ));
    }
    std::fs::write(out_dir.join("summary_by_policy.csv"), &agg)?;

    print!(
        "\n=== per run ===\n{}\n=== by policy (Pareto) ===\n{}",
        csv, agg
    );
    Ok(())
}
