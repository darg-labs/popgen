//! PopGen CLI - Command-line interface for running simulations

mod experiment;
mod learned;
mod metrics;
mod scenario;

use clap::Parser;
use rand::Rng;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "popgen")]
#[command(author, version, about = "Distributed human-like agent simulation", long_about = None)]
struct Cli {
    /// Configuration file path
    #[arg(short, long, default_value = "popgen.toml")]
    config: String,

    /// Number of agents to simulate
    #[arg(short, long)]
    agents: Option<usize>,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(clap::Subcommand)]
enum Commands {
    /// Run a simulation
    Run {
        /// Scenario file to load
        scenario: String,

        /// Total ticks to run before stopping (overrides scenario; omit to run until Ctrl-C)
        #[arg(long)]
        ticks: Option<u64>,

        /// Save a final snapshot to this path (resumable by `serve`)
        #[arg(long)]
        snapshot: Option<PathBuf>,

        /// Run step-locked (advance only after each tick's agents finish) — fast,
        /// deterministic batch execution; required for large/systems-heavy runs.
        #[arg(long)]
        steplocked: bool,
    },
    /// Generate a new world
    Generate {
        /// Output file path
        #[arg(short, long, default_value = "world.json")]
        output: PathBuf,

        /// World width in meters
        #[arg(long, default_value = "1000")]
        width: f32,

        /// World height in meters
        #[arg(long, default_value = "1000")]
        height: f32,

        /// Layout strategy (grid, organic, radial, districts)
        #[arg(long, default_value = "grid")]
        layout: String,

        /// Number of homes
        #[arg(long, default_value = "50")]
        homes: u32,

        /// Number of workplaces
        #[arg(long, default_value = "10")]
        workplaces: u32,

        /// Number of shops
        #[arg(long, default_value = "8")]
        shops: u32,

        /// Number of restaurants
        #[arg(long, default_value = "5")]
        restaurants: u32,

        /// Number of parks
        #[arg(long, default_value = "3")]
        parks: u32,

        /// Number of schools
        #[arg(long, default_value = "2")]
        schools: u32,

        /// Number of hospitals
        #[arg(long, default_value = "1")]
        hospitals: u32,

        /// Number of transit stops
        #[arg(long, default_value = "4")]
        transit: u32,

        /// Random seed (for reproducibility)
        #[arg(long)]
        seed: Option<u64>,

        /// Config file (overrides CLI args)
        #[arg(short = 'C', long)]
        config_file: Option<PathBuf>,

        /// Output format (json, pretty)
        #[arg(long, default_value = "pretty")]
        format: String,
    },
    /// Run a decision-tier routing experiment (sweep policies × seeds).
    Experiment {
        /// Scenario file (must include an [llm] section).
        scenario: String,
        /// Output directory for summary.csv.
        #[arg(long, default_value = "experiment_out")]
        out: PathBuf,
        /// Seeds to sweep (comma-separated).
        #[arg(long, value_delimiter = ',', default_value = "0")]
        seeds: Vec<u64>,
        /// Routing policies to compare (comma-separated). static-t3 is always
        /// included as the reference.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "static-t0,static-t2,threshold"
        )]
        policies: Vec<String>,
        /// Override the scenario's tick count.
        #[arg(long)]
        ticks: Option<u64>,
        /// Also run a second all-T3 pass per seed to measure the LLM noise floor.
        #[arg(long)]
        noise_floor: bool,
        /// Override the scenario's `llm.model` (e.g. `gemma3:27b`,
        /// `gpt-oss:120b`). Used to ablate the same scenario across multiple
        /// Ollama Cloud models.
        #[arg(long)]
        model: Option<String>,
    },
    /// Train the learned router on reference (full-LLM) runs.
    Train {
        /// Scenario file (must include an [llm] section).
        scenario: String,
        /// Output weights file.
        #[arg(long, default_value = "learned_weights.json")]
        out: PathBuf,
        /// Seeds whose reference runs provide training data.
        #[arg(long, value_delimiter = ',', default_value = "0")]
        seeds: Vec<u64>,
        /// Override the scenario's tick count.
        #[arg(long)]
        ticks: Option<u64>,
        /// Divergence-probability threshold for routing to T3 at inference.
        #[arg(long, default_value = "0.5")]
        threshold: f32,
    },
    /// Validate configuration files
    Validate {
        /// Files to validate
        files: Vec<String>,
    },
    /// Start in cluster worker mode
    Worker {
        /// Coordinator address
        #[arg(long)]
        coordinator: String,
    },
    /// Start as cluster coordinator
    Coordinator {
        /// Bind address
        #[arg(long, default_value = "tcp://0.0.0.0:5555")]
        bind: String,
    },
    /// Start the API server with embedded UI
    Serve {
        /// HTTP bind address
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        /// Open browser automatically
        #[arg(long)]
        open: bool,
    },
}

/// Generate a world with the given parameters
#[allow(clippy::too_many_arguments)] // one parameter per `generate` CLI flag
fn generate_world(
    output: PathBuf,
    width: f32,
    height: f32,
    layout: String,
    homes: u32,
    workplaces: u32,
    shops: u32,
    restaurants: u32,
    parks: u32,
    schools: u32,
    hospitals: u32,
    transit: u32,
    seed: Option<u64>,
    config_file: Option<PathBuf>,
    format: String,
) -> anyhow::Result<()> {
    use popgen_world::generator::{
        BuildingConfig, LayoutStrategy, WorldGenerator, WorldGeneratorConfig,
    };

    // Build configuration
    let config = if let Some(config_path) = config_file {
        let contents = std::fs::read_to_string(&config_path)?;
        let config: WorldGeneratorConfig = toml::from_str(&contents)?;
        tracing::info!("Loaded configuration from {}", config_path.display());
        config
    } else {
        let layout_strategy = LayoutStrategy::from_str(&layout)
            .ok_or_else(|| anyhow::anyhow!("Unknown layout strategy: {}", layout))?;

        WorldGeneratorConfig {
            world_size: (width, height),
            layout: layout_strategy,
            buildings: BuildingConfig {
                homes,
                workplaces,
                shops,
                restaurants,
                parks,
                schools,
                hospitals,
                transit_stops: transit,
            },
            seed,
            ..Default::default()
        }
    };

    tracing::info!(
        "Generating world {}x{} with {} layout...",
        config.world_size.0,
        config.world_size.1,
        match &config.layout {
            LayoutStrategy::Grid { .. } => "grid",
            LayoutStrategy::Organic { .. } => "organic",
            LayoutStrategy::Radial { .. } => "radial",
            LayoutStrategy::Districts { .. } => "districts",
        }
    );

    // Generate the world
    let mut generator = WorldGenerator::new(config);
    let (world, stats) = generator.generate_with_stats();

    tracing::info!(
        "Generated {} nodes and {} edges",
        stats.node_count,
        stats.edge_count
    );
    tracing::info!(
        "  Homes: {}, Workplaces: {}, Shops: {}",
        stats.home_count,
        stats.workplace_count,
        stats.shop_count
    );
    tracing::info!("  Roads: {}", stats.road_count);

    // Serialize to output
    let world_data = WorldData::from_world(&world);

    let json = match format.as_str() {
        "json" => serde_json::to_string(&world_data)?,
        _ => serde_json::to_string_pretty(&world_data)?, // "pretty" and anything else
    };

    std::fs::write(&output, json)?;
    tracing::info!("Saved world to {}", output.display());

    Ok(())
}

/// Serializable world data for JSON output
#[derive(serde::Serialize, serde::Deserialize)]
struct WorldData {
    nodes: Vec<NodeData>,
    edges: Vec<EdgeData>,
    bounds: ((f32, f32), (f32, f32)),
}

#[derive(serde::Serialize, serde::Deserialize)]
struct NodeData {
    id: u64,
    name: String,
    node_type: String,
    position: (f32, f32),
}

#[derive(serde::Serialize, serde::Deserialize)]
struct EdgeData {
    from: u64,
    to: u64,
    distance: f32,
    travel_time: f32,
    edge_type: String,
}

impl WorldData {
    fn from_world(world: &popgen_world::World) -> Self {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        // Collect all nodes by type
        for node_type in [
            popgen_world::NodeType::Road,
            popgen_world::NodeType::Home,
            popgen_world::NodeType::Workplace,
            popgen_world::NodeType::Shop,
            popgen_world::NodeType::Restaurant,
            popgen_world::NodeType::Park,
            popgen_world::NodeType::School,
            popgen_world::NodeType::Hospital,
            popgen_world::NodeType::Transit,
        ] {
            for &node_id in world.nodes_by_type(node_type) {
                if let Some(node) = world.get_node(node_id) {
                    nodes.push(NodeData {
                        id: node_id.0,
                        name: node.name.clone(),
                        node_type: node.node_type.as_str().to_string(),
                        position: node.position,
                    });

                    // Get edges from this node
                    for (to_id, weight) in world.get_connections(node_id) {
                        edges.push(EdgeData {
                            from: node_id.0,
                            to: to_id.0,
                            distance: weight.distance,
                            travel_time: weight.travel_time,
                            edge_type: match weight.edge_type {
                                popgen_world::EdgeType::Walk => "walk",
                                popgen_world::EdgeType::Drive => "drive",
                                popgen_world::EdgeType::Transit => "transit",
                                popgen_world::EdgeType::Internal => "internal",
                            }
                            .to_string(),
                        });
                    }
                }
            }
        }

        // Remove duplicate edges (since graph is bidirectional)
        edges.sort_by(|a, b| {
            let a_key = (a.from.min(a.to), a.from.max(a.to));
            let b_key = (b.from.min(b.to), b.from.max(b.to));
            a_key.cmp(&b_key)
        });
        edges.dedup_by(|a, b| {
            let a_key = (a.from.min(a.to), a.from.max(a.to));
            let b_key = (b.from.min(b.to), b.from.max(b.to));
            a_key == b_key
        });

        Self {
            nodes,
            edges,
            bounds: world.world_bounds(),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Snapshot {
    agents: Vec<AgentSnapshot>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct AgentSnapshot {
    core: popgen_core::agent::CoreState,
    x: f32,
    y: f32,
}

const SNAPSHOT_PATH: &str = "./data/snapshot.json";

/// Load a scenario, run the simulation headlessly, and report progress.
async fn run_simulation(
    scenario_path: String,
    agents_override: Option<usize>,
    ticks_override: Option<u64>,
    snapshot_path: Option<PathBuf>,
    steplocked: bool,
) -> anyhow::Result<()> {
    let path = std::path::Path::new(&scenario_path);
    if !path.exists() {
        anyhow::bail!(
            "scenario file not found: {}\n\
             Try the bundled example:\n    cargo run -- run examples/village/scenario.toml",
            path.display()
        );
    }

    let scenario = scenario::Scenario::load(path)?;
    let target_ticks = ticks_override.or(scenario.simulation.ticks);

    tracing::info!(
        "Loaded scenario '{}' @ {} ticks/s",
        scenario.name,
        scenario.simulation.ticks_per_second
    );

    // Build the runtime configured from the scenario. A fixed default seed
    // keeps runs reproducible; the scenario can override it.
    let config = popgen_runtime::RuntimeConfig {
        ticks_per_second: scenario.simulation.ticks_per_second,
        seed: scenario.simulation.seed.unwrap_or(0),
        need_decay: scenario::need_decay_factors(scenario.simulation.need_decay_scale),
        decision_actions: scenario::decision_actions(&scenario.routing),
        social_signal: scenario::social_signal_config(&scenario.social),
        dyadic_pairing: scenario::dyadic_pairing_config(&scenario.reciprocity),
        ..popgen_runtime::RuntimeConfig::default()
    };
    let mut builder = popgen_runtime::RuntimeBuilder::new().config(config);
    if let Some(llm) = &scenario.llm {
        builder = builder.decision_router(build_llm_router(llm, &scenario.routing)?);
        tracing::info!(
            "LLM routing enabled: provider={}, model={}, policy={}",
            llm.provider,
            llm.model,
            scenario.routing.policy
        );
    }
    let runtime = builder
        .build()
        .map_err(|e| anyhow::anyhow!("failed to build runtime: {}", e))?;
    let handle = runtime.handle();

    // Register the built-in condition systems (must happen before run()).
    if scenario.systems.enabled {
        let tpd = scenario.systems.ticks_per_day;
        let registry = runtime.plugin_registry();
        for system in
            popgen_systems::SystemsRegistry::with_defaults_ticks_per_day(tpd).into_systems()
        {
            registry.register(system);
        }
        tracing::info!("Enabled condition systems ({} ticks/day)", tpd);
    }

    // Spawn the population.
    let specs = scenario.build_agents(agents_override);
    let spawned = specs.len();
    for spec in specs {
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
    tracing::info!("Spawned {} agents", spawned);

    // Step-locked path: advance tick-by-tick (no free-running tick loop), correct
    // for large/systems-heavy runs where the loop would otherwise outrun the
    // agent task. Requires a finite tick count.
    if steplocked {
        let target = target_ticks.ok_or_else(|| {
            anyhow::anyhow!("--steplocked requires a tick count (scenario `ticks` or --ticks)")
        })?;
        tracing::info!("Running {} ticks step-locked", target);
        let report_every = (target / 15).max(1);
        let snapshot = runtime
            .run_steplocked(target, |tick, outcome| {
                if tick % report_every == 0 || tick + 1 == target {
                    let mut acts: std::collections::BTreeMap<&str, usize> = Default::default();
                    for r in &outcome.decisions {
                        *acts.entry(activity_label(Some(&r.action))).or_insert(0) += 1;
                    }
                    println!(
                        "[tick {:>6}/{}] {} agents | acts {:?}",
                        tick,
                        target,
                        outcome.decisions.len(),
                        acts
                    );
                }
            })
            .await;
        tracing::info!("Finished {} ticks | {} agents", target, snapshot.len());
        if scenario.systems.enabled {
            tracing::info!("Macro-stats: {}", macro_stats(&snapshot));
        }
        if let Some(snap) = snapshot_path {
            match save_snapshot_vec(&snapshot, &snap) {
                Ok(n) => tracing::info!("Saved snapshot of {} agents to {}", n, snap.display()),
                Err(e) => tracing::warn!("Failed to save snapshot: {}", e),
            }
        }
        return Ok(());
    }

    match target_ticks {
        Some(t) => tracing::info!("Running for {} ticks (press Ctrl-C to stop early)", t),
        None => tracing::info!("Running until interrupted (press Ctrl-C to stop)"),
    }

    // Drive the runtime in the background; the tick loop starts immediately.
    let run_task = tokio::spawn(async move { runtime.run().await });
    handle.start().await.ok();

    // Progress loop: stop precisely at the target tick (using tick events) or
    // on Ctrl-C, printing a status line roughly twice a second.
    let mut ticks_rx = handle.subscribe_ticks();
    let mut report = tokio::time::interval(Duration::from_millis(500));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!();
                tracing::info!("Interrupted.");
                break;
            }
            ev = ticks_rx.recv() => {
                use tokio::sync::broadcast::error::RecvError;
                match ev {
                    // Tick indices are 0-based, so completing index t-1 means
                    // exactly t ticks have run.
                    Ok(popgen_runtime::TickEvent::TickComplete { tick, .. }) => {
                        if target_ticks.is_some_and(|t| tick + 1 >= t) {
                            break;
                        }
                    }
                    // Lagged: a later event will still cross the target.
                    Ok(_) | Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => break,
                }
            }
            _ = report.tick() => {
                println!("{}", status_line(&handle, handle.tick(), target_ticks).await);
            }
        }
    }

    // Final summary + optional snapshot — collected while the runtime is still
    // ticking, since agent queries are serviced during the tick loop.
    let final_tick = handle.tick();
    let summary = population_summary(&handle, usize::MAX).await;
    tracing::info!(
        "Finished at tick {} | {} agents | {}",
        final_tick,
        handle.agent_count(),
        summary
    );

    // Condition-system macro-statistics (from agent properties).
    if scenario.systems.enabled {
        let agents = handle.snapshot().await;
        tracing::info!("Macro-stats: {}", macro_stats(&agents));
    }

    if let Some(snap) = snapshot_path {
        match save_snapshot(&handle, &snap).await {
            Ok(n) => tracing::info!("Saved snapshot of {} agents to {}", n, snap.display()),
            Err(e) => tracing::warn!("Failed to save snapshot: {}", e),
        }
    }

    // Shut down cleanly.
    handle.shutdown().await.ok();
    let _ = run_task.await;
    Ok(())
}

/// Build a decision router (LLM provider + routing policy) from scenario config.
///
/// For the Ollama provider, the API key is read from `OLLAMA_API_KEY` (set for
/// Ollama Cloud; unset for a local Ollama daemon).
fn build_llm_router(
    llm: &scenario::LlmSettings,
    routing: &scenario::RoutingSettings,
) -> anyhow::Result<popgen_runtime::integration::SharedDecisionRouter> {
    use popgen_llm::{
        Budget, GenericLlmService, LlmConfig, ProviderConfig, StaticPolicy, ThresholdPolicy, Tier,
        TieredRouter,
    };
    use std::sync::Arc;

    let provider_cfg = match llm.provider.as_str() {
        "ollama" => ProviderConfig::Ollama {
            host: llm.host.clone(),
            model: llm.model.clone(),
            api_key: std::env::var("OLLAMA_API_KEY").ok(),
        },
        "mock" => ProviderConfig::Mock,
        other => anyhow::bail!("unknown llm provider '{}' (use 'ollama' or 'mock')", other),
    };
    let config = LlmConfig {
        provider: provider_cfg,
        temperature: llm.temperature,
        ..LlmConfig::default()
    };
    let provider =
        popgen_llm::create_provider(&config).map_err(|e| anyhow::anyhow!("LLM provider: {}", e))?;
    let service = GenericLlmService::from_config(provider, &config)
        .map_err(|e| anyhow::anyhow!("LLM service: {}", e))?;
    let svc: popgen_runtime::integration::SharedLlmService = Arc::new(service);

    let (k, v, budget) = (
        routing.clusters,
        routing.variation,
        routing.budget_full_calls_per_tick,
    );
    let with_extras = |mut r: TieredRouter<StaticPolicy>| {
        r = r.with_clusters(k).with_variation(v);
        if let Some(b) = budget {
            r = r.with_budget(Budget::per_tick(b));
        }
        r
    };

    let router: popgen_runtime::integration::SharedDecisionRouter = match routing.policy.as_str() {
        "static-t0" => Arc::new(with_extras(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T0Heuristic),
        ))),
        "static-t1" => Arc::new(with_extras(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T1Cache),
        ))),
        "static-t2" => Arc::new(with_extras(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T2Batch),
        ))),
        "static-t3" => Arc::new(with_extras(TieredRouter::new(
            svc,
            StaticPolicy::new(Tier::T3Full),
        ))),
        "threshold" => {
            let mut r = TieredRouter::new(svc, ThresholdPolicy::default())
                .with_clusters(k)
                .with_variation(v);
            if let Some(b) = budget {
                r = r.with_budget(Budget::per_tick(b));
            }
            Arc::new(r)
        }
        other => anyhow::bail!(
            "unknown routing policy '{}' (static-t0|static-t1|static-t2|static-t3|threshold)",
            other
        ),
    };
    Ok(router)
}

/// Summarize condition-system macro-statistics from a population snapshot.
fn macro_stats(agents: &[(popgen_core::agent::CoreState, (f32, f32))]) -> String {
    if agents.is_empty() {
        return "no agents".to_string();
    }
    let n = agents.len();
    let prop_f = |c: &popgen_core::agent::CoreState, k: &str| -> Option<f32> {
        c.properties.get(k).and_then(|v| v.parse().ok())
    };
    let prop_bool = |c: &popgen_core::agent::CoreState, k: &str| -> bool {
        c.properties.get(k).map(|v| v == "true").unwrap_or(false)
    };

    let mut ages = Vec::new();
    let (mut employed, mut depressed, mut anxious, mut incarcerated) = (0usize, 0, 0, 0);
    // Working-age (18–66) employment is the directly-calibratable quantity.
    let (mut working_age, mut working_age_emp) = (0usize, 0usize);
    for (core, _) in agents {
        if let Some(a) = prop_f(core, "age") {
            ages.push(a);
            if (18.0..67.0).contains(&a) {
                working_age += 1;
                if prop_bool(core, "employed") {
                    working_age_emp += 1;
                }
            }
        }
        if prop_bool(core, "employed") {
            employed += 1;
        }
        if prop_bool(core, "depressed") {
            depressed += 1;
        }
        if prop_bool(core, "anxious") {
            anxious += 1;
        }
        if prop_bool(core, "incarcerated") {
            incarcerated += 1;
        }
    }
    let mean_age = if ages.is_empty() {
        0.0
    } else {
        ages.iter().sum::<f32>() / ages.len() as f32
    };
    let pct = |c: usize| 100.0 * c as f32 / n as f32;
    let wa_emp_pct = if working_age > 0 {
        100.0 * working_age_emp as f32 / working_age as f32
    } else {
        0.0
    };
    format!(
        "pop {} | mean_age {:.1} | working-age employed {:.1}% (unemployment {:.1}%) | \
         employed(all) {:.0}% | depressed {:.1}% | anxious {:.1}% | incarcerated {:.1}%",
        n,
        mean_age,
        wa_emp_pct,
        100.0 - wa_emp_pct,
        pct(employed),
        pct(depressed),
        pct(anxious),
        pct(incarcerated)
    )
}

/// Build a one-line progress report for the current tick.
async fn status_line(
    handle: &popgen_runtime::RuntimeHandle,
    tick: u64,
    target: Option<u64>,
) -> String {
    let avg_ms = handle.stats().avg_tick_us as f64 / 1000.0;
    let progress = match target {
        Some(t) => format!("{:>6}/{}", tick, t),
        None => format!("{:>6}", tick),
    };
    // Sample a bounded number of agents to keep periodic reporting cheap.
    let summary = population_summary(handle, 128).await;
    format!(
        "[tick {}] {} agents | {:.2} ms/tick | {}",
        progress,
        handle.agent_count(),
        avg_ms,
        summary
    )
}

/// Aggregate activity distribution, average needs, and mood over a sample of
/// agents. Queries are issued concurrently so they resolve within one tick.
async fn population_summary(handle: &popgen_runtime::RuntimeHandle, sample: usize) -> String {
    use std::collections::BTreeMap;

    let ids = handle.all_agent_ids();
    let take = ids.len().min(sample);
    if take == 0 {
        return "no agents".to_string();
    }

    let states =
        futures::future::join_all(ids.iter().take(take).map(|id| handle.get_agent(id))).await;

    let mut acts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let (mut phys, mut saf, mut soc, mut est, mut fin) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    let (mut pleasure, mut arousal) = (0.0f64, 0.0);
    let mut counted = 0u64;

    for state in states.into_iter().flatten() {
        counted += 1;
        phys += state.needs.physiological as f64;
        saf += state.needs.safety as f64;
        soc += state.needs.social as f64;
        est += state.needs.esteem as f64;
        fin += state.needs.financial as f64;
        pleasure += state.emotions.pleasure as f64;
        arousal += state.emotions.arousal as f64;
        *acts
            .entry(activity_label(state.current_activity.as_deref()))
            .or_insert(0) += 1;
    }

    if counted == 0 {
        return "no agent data".to_string();
    }

    let c = counted as f64;
    let acts_str = acts
        .iter()
        .map(|(k, v)| format!("{} {}", k, v))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "acts[{}] | needs phy {:.2} saf {:.2} soc {:.2} est {:.2} fin {:.2} | mood P {:+.2} A {:+.2}",
        acts_str,
        phys / c,
        saf / c,
        soc / c,
        est / c,
        fin / c,
        pleasure / c,
        arousal / c
    )
}

/// Map an activity description to a short, stable label for reporting.
fn activity_label(activity: Option<&str>) -> &'static str {
    match activity {
        Some(a) if a.contains("eat") => "eat",
        Some(a) if a.contains("sleep") => "sleep",
        Some(a) if a.contains("talk") => "talk",
        Some(a) if a.contains("work") => "work",
        Some(a) if a.contains("walk") => "walk",
        Some(_) => "other",
        None => "idle",
    }
}

/// Persist a resumable snapshot (compatible with `serve`'s loader).
async fn save_snapshot(
    handle: &popgen_runtime::RuntimeHandle,
    path: &std::path::Path,
) -> anyhow::Result<usize> {
    let agents = handle.snapshot().await;
    let snapshot = Snapshot {
        agents: agents
            .into_iter()
            .map(|(core, (x, y))| AgentSnapshot { core, x, y })
            .collect(),
    };
    let count = snapshot.agents.len();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serde_json::to_string_pretty(&snapshot)?)?;
    Ok(count)
}

/// Persist a resumable snapshot from an owned agent list (step-locked path).
fn save_snapshot_vec(
    agents: &[(popgen_core::agent::CoreState, (f32, f32))],
    path: &std::path::Path,
) -> anyhow::Result<usize> {
    let snapshot = Snapshot {
        agents: agents
            .iter()
            .map(|(core, (x, y))| AgentSnapshot {
                core: core.clone(),
                x: *x,
                y: *y,
            })
            .collect(),
    };
    let count = snapshot.agents.len();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serde_json::to_string_pretty(&snapshot)?)?;
    Ok(count)
}

/// Validate one or more scenario files, reporting per-file results.
fn validate_files(files: &[String]) -> anyhow::Result<()> {
    if files.is_empty() {
        anyhow::bail!("no files to validate; pass one or more scenario .toml paths");
    }

    let mut had_error = false;
    for file in files {
        match scenario::Scenario::load(std::path::Path::new(file)) {
            Ok(s) => tracing::info!(
                "OK   {} — '{}', {} template(s), {} agent(s)",
                file,
                s.name,
                s.templates.len(),
                s.agent_count(None)
            ),
            Err(e) => {
                had_error = true;
                tracing::error!("FAIL {} — {:#}", file, e);
            }
        }
    }

    if had_error {
        anyhow::bail!("validation failed");
    }
    tracing::info!("All {} file(s) valid", files.len());
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Initialize logging
    let filter = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt().with_env_filter(filter).init();

    tracing::info!("PopGen v{}", env!("CARGO_PKG_VERSION"));

    match cli.command {
        Some(Commands::Run {
            scenario,
            ticks,
            snapshot,
            steplocked,
        }) => {
            run_simulation(scenario, cli.agents, ticks, snapshot, steplocked).await?;
        }
        Some(Commands::Generate {
            output,
            width,
            height,
            layout,
            homes,
            workplaces,
            shops,
            restaurants,
            parks,
            schools,
            hospitals,
            transit,
            seed,
            config_file,
            format,
        }) => {
            generate_world(
                output,
                width,
                height,
                layout,
                homes,
                workplaces,
                shops,
                restaurants,
                parks,
                schools,
                hospitals,
                transit,
                seed,
                config_file,
                format,
            )?;
        }
        Some(Commands::Experiment {
            scenario,
            out,
            seeds,
            policies,
            ticks,
            noise_floor,
            model,
        }) => {
            experiment::run_experiment(&scenario, out, seeds, policies, ticks, noise_floor, model)
                .await?;
        }
        Some(Commands::Train {
            scenario,
            out,
            seeds,
            ticks,
            threshold,
        }) => {
            experiment::train(&scenario, out, seeds, ticks, threshold).await?;
        }
        Some(Commands::Validate { files }) => {
            validate_files(&files)?;
        }
        Some(Commands::Worker { coordinator: _ }) => {
            anyhow::bail!("distributed `worker` mode is not yet implemented");
        }
        Some(Commands::Coordinator { bind: _ }) => {
            anyhow::bail!("distributed `coordinator` mode is not yet implemented");
        }
        Some(Commands::Serve { bind, open }) => {
            tracing::info!("Starting API server on http://{}", bind);

            // 1. Build the runtime
            let runtime = popgen_runtime::RuntimeBuilder::new()
                .config(popgen_runtime::RuntimeConfig::default())
                .build()
                .expect("Failed to build runtime");

            // 2. Get handle BEFORE running (run() consumes self)
            let handle = runtime.handle();

            // 3. Create AppState with handle
            let app_state = popgen_api::AppState::with_runtime(handle.clone());

            // 4. Wire StateSync callbacks to AppState
            {
                let state_sync = runtime.state_sync();
                state_sync.set_spatial_callback(popgen_api::bridge::create_spatial_callback(
                    app_state.clone(),
                ));
                state_sync.set_status_callback(popgen_api::bridge::create_status_callback(
                    app_state.clone(),
                ));
                state_sync.set_event_callback(popgen_api::bridge::create_event_callback(
                    app_state.clone(),
                ));
            }

            // 5. Resume from snapshot or spawn demo agents
            let snapshot_path = std::path::PathBuf::from(SNAPSHOT_PATH);
            if snapshot_path.exists() {
                tracing::info!("Found snapshot at {}", snapshot_path.display());
                let contents = std::fs::read_to_string(&snapshot_path)?;
                let snapshot: Snapshot = serde_json::from_str(&contents)
                    .map_err(|e| anyhow::anyhow!("Failed to parse snapshot: {}", e))?;

                let resumed_count = snapshot.agents.len();
                for agent in snapshot.agents {
                    runtime.spawn_agent_at(agent.core, agent.x, agent.y);
                }
                tracing::info!("Resumed {} agents from snapshot", resumed_count);
            } else {
                let num_agents = cli.agents.unwrap_or(100);
                let mut rng = rand::thread_rng();
                for i in 0..num_agents {
                    let core = popgen_core::agent::CoreState {
                        id: popgen_core::AgentId::new(),
                        name: format!("Agent_{}", i),
                        ..Default::default()
                    };
                    let x = rng.gen::<f32>() * 1000.0;
                    let y = rng.gen::<f32>() * 1000.0;
                    runtime.spawn_agent_at(core, x, y);
                }
                tracing::info!("Spawned {} demo agents", num_agents);
            }

            // 6. Run runtime in background task
            let runtime_task = tokio::spawn(async move {
                if let Err(e) = runtime.run().await {
                    tracing::error!("Runtime error: {}", e);
                }
            });

            // 7. Start periodic snapshot task
            let snapshot_handle = tokio::spawn({
                let handle = handle.clone();
                async move {
                    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(300));
                    interval.tick().await; // skip immediate first tick
                    loop {
                        interval.tick().await;
                        let agents = handle.snapshot().await;
                        let snapshot = Snapshot {
                            agents: agents
                                .into_iter()
                                .map(|(core, (x, y))| AgentSnapshot { core, x, y })
                                .collect(),
                        };
                        if let Err(e) = std::fs::create_dir_all("./data") {
                            tracing::warn!("Failed to create data directory: {}", e);
                            continue;
                        }
                        match serde_json::to_string_pretty(&snapshot) {
                            Ok(json) => {
                                if let Err(e) = std::fs::write(SNAPSHOT_PATH, json) {
                                    tracing::warn!("Failed to write snapshot: {}", e);
                                } else {
                                    tracing::info!(
                                        "Saved snapshot with {} agents",
                                        snapshot.agents.len()
                                    );
                                }
                            }
                            Err(e) => {
                                tracing::warn!("Failed to serialize snapshot: {}", e);
                            }
                        }
                    }
                }
            });

            // 8. Start the server
            let server = popgen_api::Server::new(app_state, bind);

            if open {
                let url = format!("http://{}", bind);
                if let Err(e) = open::that(&url) {
                    tracing::warn!("Failed to open browser: {}", e);
                }
            }

            // Run server (blocks until shutdown)
            server.run().await?;

            // 9. Final snapshot on shutdown
            tracing::info!("Saving final snapshot...");
            let agents = handle.snapshot().await;
            let final_snapshot = Snapshot {
                agents: agents
                    .into_iter()
                    .map(|(core, (x, y))| AgentSnapshot { core, x, y })
                    .collect(),
            };
            if std::fs::create_dir_all("./data").is_ok() {
                if let Ok(json) = serde_json::to_string_pretty(&final_snapshot) {
                    let _ = std::fs::write(SNAPSHOT_PATH, json);
                }
            }

            // 10. Cleanup on server shutdown
            tracing::info!("Shutting down runtime...");
            handle.shutdown().await.ok();
            snapshot_handle.abort();
            runtime_task.abort();
        }
        None => {
            tracing::info!("No command specified. Use --help for usage.");
        }
    }

    Ok(())
}
