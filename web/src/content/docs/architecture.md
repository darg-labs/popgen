---
title: "Architecture"
description: "Understanding the PopGen system architecture"
order: 2
---

PopGen is designed as a collection of reusable Rust libraries with a separate web frontend.

## Crate Structure

| Crate | Purpose |
|-------|---------|
| `popgen-core` | Agent types, cognitive models, traits |
| `popgen-runtime` | Async scheduler, actor system, tick loop |
| `popgen-llm` | LLM provider trait, caching, rate limiting |
| `popgen-api` | Axum REST API and WebSocket server |
| `popgen-persist` | WAL, snapshots, sled storage |
| `popgen-world` | World generation, graph, pathfinding |
| `popgen-dsl` | Scenario definition language |
| `popgen-cli` | Command-line interface |

## Simulation Lifecycle

```
Stopped → Starting → Running → Pausing → Paused → Resuming → Running
   ↑___________________________________________________________↓
```

State transitions are guarded by a formal state machine in `popgen-api`.

## Data Flow

1. **Tick Loop** (`popgen-runtime`) executes phases:
   - Perception
   - State Update
   - Decision (LLM calls)
   - Action
   - Emit

2. **State Sync** broadcasts updates via WebSocket

3. **Web Frontend** renders agents in real-time using PixiJS

## Concurrency Model

- Agent actors run in sharded pools
- LLM calls are semaphore-guarded
- Tick loop runs at configurable TPS
- WebSocket sends delta-compressed updates
