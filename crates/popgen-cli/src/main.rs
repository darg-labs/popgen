//! PopGen CLI - Command-line interface for running simulations

use clap::Parser;
use rand::Rng;
use std::net::SocketAddr;
use std::path::PathBuf;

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

    tracing::info!("Generating world {}x{} with {} layout...",
        config.world_size.0, config.world_size.1,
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

    tracing::info!("Generated {} nodes and {} edges", stats.node_count, stats.edge_count);
    tracing::info!("  Homes: {}, Workplaces: {}, Shops: {}",
        stats.home_count, stats.workplace_count, stats.shop_count);
    tracing::info!("  Roads: {}", stats.road_count);

    // Serialize to output
    let world_data = WorldData::from_world(&world);

    let json = match format.as_str() {
        "json" => serde_json::to_string(&world_data)?,
        "pretty" | _ => serde_json::to_string_pretty(&world_data)?,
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
                            }.to_string(),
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

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Initialize logging
    let filter = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .init();

    tracing::info!("PopGen v{}", env!("CARGO_PKG_VERSION"));

    match cli.command {
        Some(Commands::Run { scenario }) => {
            tracing::info!("Running scenario: {}", scenario);
            // TODO: Implement simulation runner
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
        Some(Commands::Validate { files }) => {
            tracing::info!("Validating {} files", files.len());
            // TODO: Implement validation
        }
        Some(Commands::Worker { coordinator }) => {
            tracing::info!("Starting worker, coordinator: {}", coordinator);
            // TODO: Implement worker mode
        }
        Some(Commands::Coordinator { bind }) => {
            tracing::info!("Starting coordinator on {}", bind);
            // TODO: Implement coordinator mode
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
                                    tracing::info!("Saved snapshot with {} agents", snapshot.agents.len());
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
