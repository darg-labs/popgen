//! Decision-tier routing experiment: sweep policies × seeds, measure cost vs.
//! fidelity against a full-LLM reference run, and write a summary for offline
//! Pareto analysis.
//!
//! Runs are **step-locked** ([`popgen_runtime::Runtime::run_steplocked`]) so each
//! is deterministic and every tick is processed regardless of LLM latency. The
//! reference policy is `static-t3` (full per-agent LLM); every other policy is
//! scored against the reference with the same seed.

use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use popgen_core::agent::CoreState;
use popgen_llm::{
    Budget, GenericLlmService, LlmConfig, ProviderConfig, StaticPolicy, ThresholdPolicy, Tier,
    TieredRouter,
};
use popgen_runtime::integration::{SharedDecisionRouter, SharedLlmService};
use popgen_runtime::{RuntimeBuilder, RuntimeConfig};

use crate::metrics::{action_label, js_divergence, l1};
use crate::scenario::{LlmSettings, RoutingSettings, Scenario};

/// The reference policy every other policy is compared against.
const REFERENCE_POLICY: &str = "static-t3";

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
}

/// Run the full sweep and write `summary.csv` + `results.json` to `out_dir`.
pub async fn run_experiment(
    scenario_path: &str,
    out_dir: PathBuf,
    seeds: Vec<u64>,
    policies: Vec<String>,
    ticks_override: Option<u64>,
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
            let r = run_one(scenario_path, seed, policy, ticks_override).await?;
            tracing::info!(
                "  → pop {} | calls {} | tokens {} | tiers {:?}",
                r.population,
                r.calls,
                r.tokens,
                r.tiers
            );
            results.push(r);
        }
    }

    write_summary(&out_dir, &results)?;
    tracing::info!("Wrote {} to {}", "summary.csv", out_dir.display());
    Ok(())
}

/// Run one (policy, seed) simulation step-locked and collect its metrics.
async fn run_one(
    scenario_path: &str,
    seed: u64,
    policy: &str,
    ticks_override: Option<u64>,
) -> anyhow::Result<RunResult> {
    let mut scenario = Scenario::load(Path::new(scenario_path))?;
    scenario.simulation.seed = Some(seed); // drives agent generation
    let ticks = ticks_override
        .or(scenario.simulation.ticks)
        .unwrap_or(200);

    let llm = scenario.llm.clone().expect("checked present");
    let (service, router) = build_service_and_router(&llm, policy, &scenario.routing)?;

    let config = RuntimeConfig {
        ticks_per_second: scenario.simulation.ticks_per_second,
        seed,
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
        runtime.spawn_agent_full(spec.core, spec.x, spec.y, spec.needs, spec.emotions);
    }

    let mut actions: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut tiers: BTreeMap<&'static str, u64> = BTreeMap::new();
    let snapshot = runtime
        .run_steplocked(ticks, |_tick, outcome| {
            for rec in &outcome.decisions {
                *actions.entry(action_label(&rec.action)).or_insert(0) += 1;
                let tlabel = rec.tier.map(|t| t.label()).unwrap_or("heuristic");
                *tiers.entry(tlabel).or_insert(0) += 1;
            }
        })
        .await;

    let m = service.metrics();
    Ok(RunResult {
        policy: policy.to_string(),
        seed,
        population: snapshot.len(),
        calls: m.calls,
        tokens: m.total_tokens(),
        actions,
        tiers,
        macro_frac: macro_fractions(&snapshot),
    })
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
            r = r.with_budget(Budget { max_full_calls_per_tick: b });
        }
        r
    };

    let router: SharedDecisionRouter = match policy {
        "static-t0" => Arc::new(apply_budget(TieredRouter::new(svc, StaticPolicy::new(Tier::T0Heuristic)))),
        "static-t1" => Arc::new(apply_budget(TieredRouter::new(svc, StaticPolicy::new(Tier::T1Cache)))),
        "static-t2" => Arc::new(apply_budget(TieredRouter::new(svc, StaticPolicy::new(Tier::T2Batch)))),
        "static-t3" => Arc::new(apply_budget(TieredRouter::new(svc, StaticPolicy::new(Tier::T3Full)))),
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
                r = r.with_budget(Budget { max_full_calls_per_tick: b });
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

/// Write the cost–fidelity summary CSV (the experiment's headline artifact).
fn write_summary(out_dir: &Path, results: &[RunResult]) -> anyhow::Result<()> {
    // Reference run per seed for fidelity comparison.
    let mut reference: BTreeMap<u64, &RunResult> = BTreeMap::new();
    for r in results {
        if r.policy == REFERENCE_POLICY {
            reference.insert(r.seed, r);
        }
    }

    let mut csv = String::from(
        "policy,seed,population,calls,tokens,action_js_vs_ref,macro_l1_vs_ref,\
         employed,depressed,anxious,incarcerated\n",
    );
    for r in results {
        let (action_js, macro_l1) = match reference.get(&r.seed) {
            Some(refr) => (
                js_divergence(&r.actions, &refr.actions),
                l1(&r.macro_frac, &refr.macro_frac),
            ),
            None => (f64::NAN, f64::NAN),
        };
        let f = |k: &str| r.macro_frac.get(k).copied().unwrap_or(0.0);
        csv.push_str(&format!(
            "{},{},{},{},{},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3}\n",
            r.policy,
            r.seed,
            r.population,
            r.calls,
            r.tokens,
            action_js,
            macro_l1,
            f("employed"),
            f("depressed"),
            f("anxious"),
            f("incarcerated"),
        ));
    }

    std::fs::write(out_dir.join("summary.csv"), &csv)?;
    print!("\n{}", csv);
    Ok(())
}
