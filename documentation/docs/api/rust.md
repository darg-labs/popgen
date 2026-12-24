# Rust crates

The simulator is a Cargo workspace of twelve crates. They are not published
on crates.io, so there is no docs.rs page; build the API documentation
locally from a clone:

```bash
git clone https://github.com/darg-labs/popgen.git && cd popgen
cargo doc --workspace --no-deps --open
```

| Crate | What it holds |
|---|---|
| [`popgen-core`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-core) | Agent types, cognitive model, plugin traits |
| [`popgen-runtime`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-runtime) | Tick scheduler, actors, event bus, decision tiers |
| [`popgen-llm`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-llm) | LLM providers (Ollama, mock), batching, cache |
| [`popgen-dsl`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-dsl) | Rule DSL (placeholder, not yet implemented) |
| [`popgen-world`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-world) | Graph-based world, layouts, pathfinding |
| [`popgen-systems`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-systems) | Life systems |
| [`popgen-persist`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-persist) | Embedded database (redb), WAL, snapshots |
| [`popgen-cluster`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-cluster) | Cluster protocol and regions (single-node today) |
| [`popgen-api`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-api) | REST/WebSocket API server |
| [`popgen-cli`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-cli) | `popgen` command-line interface |
| [`popgen-env`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-env) | Reset/step core for the RL environments |
| [`popgen-gym`](https://github.com/darg-labs/popgen/tree/main/crates/popgen-gym) | Python package: Gymnasium and PettingZoo environments ([Python API](environments.md)) |

The design is described in [Architecture](../../../docs/architecture.md).
