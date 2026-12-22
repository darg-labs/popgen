# PopGen Architecture

> **Status:** parts of this document describe the planned design rather than
> the current code: multi-node distribution (worker/coordinator), rkyv
> zero-copy state transfer and tiered memory storage are not implemented.
> Simulations run on a single node today. See the [README](../README.md#status).

This document provides a detailed overview of PopGen's system architecture.

## System Overview

PopGen is designed around three core principles:

1. **Erlang-inspired concurrency**: Cheap green threads, message passing, supervision
2. **Research-backed cognition**: Stanford Generative Agents memory and reflection
3. **Scale through archetypes**: MIT AgentTorch-inspired clustering for 100K+ agents

## Core Components

### 1. Agent Runtime

Each agent runs as a lightweight async task (tokio green thread):

```
┌─────────────────────────────────────────────────────────┐
│                    Agent Runtime                         │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────┐    │
│  │                  Agent Task                      │    │
│  │  ┌─────────────┐  ┌─────────────────────────┐   │    │
│  │  │   Inbox     │  │      Agent State        │   │    │
│  │  │  (channel)  │  │  ┌─────────────────┐    │   │    │
│  │  └──────┬──────┘  │  │  CoreState      │    │   │    │
│  │         │         │  │  - id, name     │    │   │    │
│  │         ▼         │  │  - traits       │    │   │    │
│  │  ┌─────────────┐  │  │  - location     │    │   │    │
│  │  │  Process    │  │  │  - relationships│    │   │    │
│  │  │  Message    │  │  └─────────────────┘    │   │    │
│  │  └──────┬──────┘  │  ┌─────────────────┐    │   │    │
│  │         │         │  │  ConditionStates│    │   │    │
│  │         ▼         │  │  (plugin data)  │    │   │    │
│  │  ┌─────────────┐  │  └─────────────────┘    │   │    │
│  │  │  Decision   │──┤  ┌─────────────────┐    │   │    │
│  │  │  (may LLM)  │  │  │  MemoryStream   │    │   │    │
│  │  └──────┬──────┘  │  │  - observations │    │   │    │
│  │         │         │  │  - reflections  │    │   │    │
│  │         ▼         │  │  - plans        │    │   │    │
│  │  ┌─────────────┐  │  └─────────────────┘    │   │    │
│  │  │   Action    │  │  ┌─────────────────┐    │   │    │
│  │  │  (yield)    │  │  │  EmotionalState │    │   │    │
│  │  └─────────────┘  │  │  NeedState      │    │   │    │
│  │                   │  └─────────────────┘    │   │    │
│  └───────────────────┴─────────────────────────┘   │    │
├─────────────────────────────────────────────────────┤    │
│              Async Task Scheduler (tokio)           │    │
└─────────────────────────────────────────────────────┘    │
```

**Key design decisions:**

- **Non-blocking**: Agents yield when waiting for LLM responses
- **Bounded mailboxes**: Backpressure prevents memory exhaustion
- **Zero-copy serialization**: rkyv for efficient state transfer

### 2. Memory System

Based on Stanford Generative Agents with enhancements:

```
┌─────────────────────────────────────────────────────────┐
│                    Memory System                         │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌─────────────────────────────────────────────────┐    │
│  │              Working Memory                      │    │
│  │  Recent memories kept in LLM context window     │    │
│  │  (configurable, typically last 10-20 items)     │    │
│  └─────────────────────┬───────────────────────────┘    │
│                        │ overflow                        │
│                        ▼                                 │
│  ┌─────────────────────────────────────────────────┐    │
│  │              Memory Stream                       │    │
│  │  Full history of observations, reflections      │    │
│  │  In-memory with embedding index                 │    │
│  └─────────────────────┬───────────────────────────┘    │
│                        │ persist                        │
│                        ▼                                 │
│  ┌─────────────────────────────────────────────────┐    │
│  │              Archival Storage                    │    │
│  │  Embedded database with full-text search        │    │
│  │  Retrieved on demand via semantic similarity    │    │
│  └─────────────────────────────────────────────────┘    │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Retrieval Algorithm:**

```
retrieve(query, k):
    for each memory m:
        recency = 0.995 ^ hours_since(m.last_accessed)
        importance = m.importance  // LLM-scored 0-1
        relevance = cosine_sim(embed(query), m.embedding)

        score = α_recency * recency +
                α_importance * importance +
                α_relevance * relevance

    return top_k(memories, by=score)
```

All α weights default to 1.0 (Stanford configuration).

### 3. LLM Integration

The LLM layer is designed for high throughput and cost efficiency:

```
┌─────────────────────────────────────────────────────────┐
│                   LLM Pipeline                           │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Agent Decision Request                                  │
│         │                                                │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Tier Check  │──── Tier 1 (rule-based) ──────► Done   │
│  └──────┬──────┘                                        │
│         │ Tier 2+                                        │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Archetype   │──── Cache hit ────────────────► Done   │
│  │ Lookup      │                                        │
│  └──────┬──────┘                                        │
│         │ Cache miss                                     │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Request     │  Group by archetype + situation        │
│  │ Queue       │                                        │
│  └──────┬──────┘                                        │
│         │                                                │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Batcher     │  Combine prompts for batch API         │
│  └──────┬──────┘                                        │
│         │                                                │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Rate        │  Token budget, requests/min            │
│  │ Limiter     │                                        │
│  └──────┬──────┘                                        │
│         │                                                │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ LLM API     │  OpenAI, Anthropic, local              │
│  └──────┬──────┘                                        │
│         │                                                │
│         ▼                                                │
│  ┌─────────────┐                                        │
│  │ Response    │  Parse, validate, cache                │
│  │ Handler     │                                        │
│  └──────┬──────┘                                        │
│         │                                                │
│         ▼                                                │
│  Dispatch to Agent Inbox                                 │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Decision Tiers:**

| Tier | Description | LLM Cost |
|------|-------------|----------|
| 1 | Rule-based reflexive actions | None |
| 2 | Archetype cache lookup | None (cached) |
| 3 | Local embedding model | Minimal |
| 4 | Full LLM call | Full |

### 4. Distributed Architecture

Hierarchical region-based distribution via NNG:

```
┌─────────────────────────────────────────────────────────────┐
│                    Cluster Topology                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│                  ┌──────────────────┐                        │
│                  │   Coordinator    │                        │
│                  │  ┌────────────┐  │                        │
│                  │  │Region Index│  │                        │
│                  │  │Load Balance│  │                        │
│                  │  │Time Sync   │  │                        │
│                  │  └────────────┘  │                        │
│                  └────────┬─────────┘                        │
│                           │ PUB/SUB                          │
│         ┌─────────────────┼─────────────────┐               │
│         │                 │                 │               │
│         ▼                 ▼                 ▼               │
│   ┌──────────┐      ┌──────────┐      ┌──────────┐         │
│   │ Region A │      │ Region B │      │ Region C │         │
│   │ Worker   │◄────►│ Worker   │◄────►│ Worker   │         │
│   └────┬─────┘ PAIR └────┬─────┘ PAIR └────┬─────┘         │
│        │                 │                 │                │
│   ┌────┴────┐       ┌────┴────┐       ┌────┴────┐          │
│   │ Agents  │       │ Agents  │       │ Agents  │          │
│   │ Graph   │       │ Graph   │       │ Graph   │          │
│   │ Store   │       │ Store   │       │ Store   │          │
│   └─────────┘       └─────────┘       └─────────┘          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**NNG Patterns:**

- **PUB/SUB**: Coordinator broadcasts time sync, global events
- **PAIR**: Direct worker-to-worker for adjacent regions
- **REQ/REP**: Cross-region agent messages, migrations

**Region Partitioning:**

Regions are created by graph partitioning:
1. Community detection (Louvain algorithm)
2. Spatial locality (k-means on node positions)
3. Load balancing (dynamic rebalancing based on agent density)

**Agent Migration:**

When an agent moves between regions:
1. Source worker serializes agent state via rkyv
2. State sent to destination worker via REQ/REP
3. Destination worker deserializes and spawns agent task
4. Source worker removes agent from local registry

### 5. Persistence Layer

Hybrid WAL + embedded database ([redb](https://crates.io/crates/redb)) for
durability and performance:

```
┌─────────────────────────────────────────────────────────┐
│                   Persistence Stack                      │
├─────────────────────────────────────────────────────────┤
│                                                          │
│   State Changes (agent state, memories, events)          │
│         │                                                │
│         ▼                                                │
│   ┌─────────────┐                                       │
│   │ WAL Buffer  │  In-memory ring buffer                │
│   │ (bounded)   │  Configurable size (default 64MB)     │
│   └──────┬──────┘                                       │
│          │ async flush (batched, every 100ms)           │
│          ▼                                               │
│   ┌─────────────┐                                       │
│   │ WAL File    │  Append-only, sequential writes       │
│   │ (fsync)     │  CRC32 checksums per entry            │
│   └──────┬──────┘                                       │
│          │ background compaction thread                 │
│          ▼                                               │
│   ┌─────────────┐                                       │
│   │ redb file   │  B-tree, sorted by key                │
│   │             │  ACID transactions, one file          │
│   └─────────────┘                                       │
│                                                          │
│   Recovery:                                              │
│   1. Load last snapshot                                 │
│   2. Replay WAL from last checkpoint                    │
│   3. Verify checksums                                   │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Database tables:**

| Table | Key | Value |
|------|-----|-------|
| `agents` | AgentId | Serialized CoreState + ConditionStates |
| `memories` | MemoryId | Serialized Memory |
| `graph` | NodeId | Node metadata, edges |
| `events` | EventId | Event log entry |
| `snapshots` | timestamp | Full state snapshot |
| `archetypes` | ArchetypeId | Archetype definition + cache |

### 6. Plugin System

The `ConditionSystem` trait enables extensible human condition modeling:

```rust
trait ConditionSystem: Send + Sync + 'static {
    type State: Archive + Serialize + Default;
    type Event: Archive + Serialize;

    fn id(&self) -> ConditionId;
    fn name(&self) -> &str;

    fn init_agent(&self, agent: &CoreState, rng: &mut dyn RngCore) -> Self::State;
    fn tick(&self, agent: &CoreState, state: &mut Self::State, ctx: &TickContext) -> Vec<Self::Event>;
    fn on_event(&self, agent: &CoreState, state: &mut Self::State, event: &AnyEvent);
    fn llm_context(&self, agent: &CoreState, state: &Self::State) -> Option<String>;
    fn dsl_schema(&self) -> Option<DslSchema>;
}
```

**State Composition:**

Agent state is composed of core state plus plugin states:

```
┌─────────────────────────────────────────────────────────┐
│                    Agent State                           │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────┐    │
│  │                CoreState                         │    │
│  │  id, name, traits, location, relationships      │    │
│  └─────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────┐    │
│  │            ConditionStates (dynamic)             │    │
│  │  ┌─────────┬─────────┬─────────┬─────────┐      │    │
│  │  │  Demo-  │ Economy │ Mental  │ Custom  │      │    │
│  │  │ graphics│  State  │ Health  │ Plugin  │      │    │
│  │  │ (age,   │ (job,   │ (mood,  │ (user   │      │    │
│  │  │ health) │ income) │ stress) │ defined)│      │    │
│  │  └─────────┴─────────┴─────────┴─────────┘      │    │
│  │  Stored as rkyv bytes with computed offsets     │    │
│  └─────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

## Data Flow

### Agent Decision Cycle

```
1. Receive message/event from inbox
2. Update internal state (emotions, needs decay)
3. Retrieve relevant memories
4. Check condition system triggers
5. Determine decision tier
6. If LLM needed:
   a. Compose prompt with memory + condition context
   b. Submit to LLM pipeline
   c. Yield until response
7. Execute decision
8. Create observation memory
9. Check reflection trigger
10. Schedule next actions
```

### Event Propagation

```
1. Agent A generates event (e.g., Death)
2. Event published to local event bus
3. All local condition systems receive event
4. If cross-region: event forwarded via NNG
5. Remote workers distribute to affected agents
6. Affected agents update state and respond
```

## Performance Considerations

### Memory Efficiency

- **rkyv zero-copy**: No deserialization overhead for reads
- **SmallVec**: Stack allocation for small collections
- **Interned strings**: Common strings stored once
- **Embedding indices**: Separate from memory for efficient similarity search

### Throughput Optimization

- **LLM archetypes**: 1000x reduction in API calls
- **Request batching**: Amortize network overhead
- **Tiered decisions**: Most decisions avoid LLM entirely
- **Async I/O**: Non-blocking persistence

### Scalability

- **Horizontal scaling**: Add workers for more capacity
- **Region locality**: Minimize cross-region communication
- **Load balancing**: Dynamic region rebalancing
- **Graceful degradation**: Shed load under pressure

## Configuration

See [deployment.md](deployment.md) for full configuration reference.
