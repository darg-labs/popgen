# PopGen Deployment Guide

> **Status: design document.** Single-node runs (`popgen run`, `popgen serve`,
> `popgen experiment`) work today. The cluster deployment below (`worker` /
> `coordinator`, Docker Compose, Kubernetes) is the planned design and is not
> yet implemented; the CLI currently supports the `ollama` and `mock` LLM
> providers only. See the [README](../README.md#status).

This guide covers single-node and cluster deployment of PopGen simulations.

## Prerequisites

### System Requirements

**Minimum (1K agents):**
- 4 CPU cores
- 8 GB RAM
- 10 GB disk space
- Linux, macOS, or Windows

**Recommended (100K agents):**
- 16+ CPU cores
- 64 GB RAM
- 100 GB SSD
- Linux (for best async I/O performance)

**Cluster (1M+ agents):**
- Multiple nodes with above specs
- Low-latency network (< 1ms between nodes)
- Shared storage or distributed filesystem (optional)

### Software Dependencies

- Rust 1.90+ (for building)
- OpenSSL development libraries
- LLM API access (OpenAI, Anthropic, or local)

```bash
# Ubuntu/Debian
sudo apt install build-essential pkg-config libssl-dev

# macOS
brew install openssl

# Fedora/RHEL
sudo dnf install gcc openssl-devel
```

## Building

### From Source

```bash
git clone https://github.com/darg-labs/popgen
cd popgen
cargo build --release
```

The binary will be at `target/release/popgen`.

### Docker

```dockerfile
FROM rust:1.75 as builder
WORKDIR /app
COPY . .
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/popgen /usr/local/bin/
ENTRYPOINT ["popgen"]
```

```bash
docker build -t popgen .
docker run -v $(pwd)/config:/config popgen run /config/scenario.toml
```

## Single-Node Deployment

### Configuration

Create `popgen.toml`:

```toml
[simulation]
agents = 10000
tick_rate_ms = 100
time_scale = 1.0
max_duration = "30d"

[llm]
provider = "openai"
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"
max_requests_per_minute = 500
max_tokens_per_minute = 100000
batch_size = 10
cache_enabled = true

[memory]
working_memory_size = 20
max_memories = 1000
retrieval_k = 10
recency_decay = 0.995

[persistence]
data_dir = "./data"
wal_buffer_size = "64MB"
snapshot_interval_secs = 300

[systems.demographics]
enabled = true

[systems.economy]
enabled = true

[systems.mental_health]
enabled = true

[systems.crime]
enabled = true
```

### Running

```bash
# Set API key
export OPENAI_API_KEY="sk-..."

# Run simulation
popgen --config popgen.toml run scenario.toml

# With verbose logging
popgen --config popgen.toml --verbose run scenario.toml
```

### Monitoring

View logs:

```bash
# Follow logs
popgen --config popgen.toml run scenario.toml 2>&1 | tee simulation.log

# Log levels via RUST_LOG
RUST_LOG=popgen=debug popgen run scenario.toml
```

Metrics endpoint (when enabled):

```toml
[metrics]
enabled = true
bind = "0.0.0.0:9090"
```

```bash
curl http://localhost:9090/metrics
```

## Cluster Deployment

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Load Balancer (optional)                  │
└─────────────────────────────────┬───────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
              ┌─────▼─────┐               ┌─────▼─────┐
              │Coordinator│               │Coordinator│
              │  (Primary)│               │ (Standby) │
              └─────┬─────┘               └───────────┘
                    │
       ┌────────────┼────────────┐
       │            │            │
  ┌────▼────┐  ┌────▼────┐  ┌────▼────┐
  │ Worker  │  │ Worker  │  │ Worker  │
  │ Node 1  │  │ Node 2  │  │ Node 3  │
  └─────────┘  └─────────┘  └─────────┘
```

### Coordinator Setup

On the coordinator node:

```toml
# coordinator.toml
[cluster]
role = "coordinator"
bind = "tcp://0.0.0.0:5555"
workers = [
    "tcp://worker1:5556",
    "tcp://worker2:5556",
    "tcp://worker3:5556",
]

[cluster.partitioning]
strategy = "spatial"  # spatial, community, load_balanced
regions_per_worker = 4
rebalance_interval_secs = 300

[cluster.health]
heartbeat_interval_ms = 1000
timeout_ms = 5000
```

```bash
popgen --config coordinator.toml coordinator
```

### Worker Setup

On each worker node:

```toml
# worker.toml
[cluster]
role = "worker"
bind = "tcp://0.0.0.0:5556"
coordinator = "tcp://coordinator:5555"

[persistence]
data_dir = "/data/popgen"

# Worker-specific resource limits
[resources]
max_agents = 50000
max_memory_gb = 32
```

```bash
popgen --config worker.toml worker --coordinator tcp://coordinator:5555
```

### Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  coordinator:
    image: popgen
    command: coordinator
    volumes:
      - ./config/coordinator.toml:/config/popgen.toml
      - coordinator-data:/data
    ports:
      - "5555:5555"
      - "9090:9090"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    networks:
      - popgen

  worker1:
    image: popgen
    command: worker --coordinator tcp://coordinator:5555
    volumes:
      - ./config/worker.toml:/config/popgen.toml
      - worker1-data:/data
    depends_on:
      - coordinator
    networks:
      - popgen

  worker2:
    image: popgen
    command: worker --coordinator tcp://coordinator:5555
    volumes:
      - ./config/worker.toml:/config/popgen.toml
      - worker2-data:/data
    depends_on:
      - coordinator
    networks:
      - popgen

  worker3:
    image: popgen
    command: worker --coordinator tcp://coordinator:5555
    volumes:
      - ./config/worker.toml:/config/popgen.toml
      - worker3-data:/data
    depends_on:
      - coordinator
    networks:
      - popgen

volumes:
  coordinator-data:
  worker1-data:
  worker2-data:
  worker3-data:

networks:
  popgen:
    driver: bridge
```

```bash
docker-compose up -d
```

### Kubernetes

```yaml
# popgen-coordinator.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: popgen-coordinator
spec:
  replicas: 1
  selector:
    matchLabels:
      app: popgen-coordinator
  template:
    metadata:
      labels:
        app: popgen-coordinator
    spec:
      containers:
      - name: coordinator
        image: popgen:latest
        command: ["popgen", "coordinator"]
        ports:
        - containerPort: 5555
        - containerPort: 9090
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: popgen-secrets
              key: openai-api-key
        volumeMounts:
        - name: config
          mountPath: /config
        - name: data
          mountPath: /data
      volumes:
      - name: config
        configMap:
          name: popgen-config
      - name: data
        persistentVolumeClaim:
          claimName: popgen-coordinator-pvc

---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: popgen-worker
spec:
  serviceName: popgen-worker
  replicas: 3
  selector:
    matchLabels:
      app: popgen-worker
  template:
    metadata:
      labels:
        app: popgen-worker
    spec:
      containers:
      - name: worker
        image: popgen:latest
        command: ["popgen", "worker", "--coordinator", "tcp://popgen-coordinator:5555"]
        ports:
        - containerPort: 5556
        volumeMounts:
        - name: data
          mountPath: /data
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 50Gi
```

## Performance Tuning

### LLM Optimization

```toml
[llm]
# Increase batch size for throughput
batch_size = 20
batch_timeout_ms = 200

# Aggressive caching
cache_enabled = true
cache_size = "1GB"
cache_ttl_secs = 7200

# Use archetypes for large scale
[llm.archetypes]
enabled = true
min_agents_per_archetype = 100
max_archetypes = 500
```

### Memory Optimization

```toml
[memory]
# Reduce working memory for large agent counts
working_memory_size = 10

# More aggressive memory limits
max_memories = 500

# Compress older memories
compression_enabled = true
compression_age_hours = 24
```

### Persistence Optimization

```toml
[persistence]
# Larger WAL buffer for write throughput
wal_buffer_size = "256MB"
wal_flush_interval_ms = 500

# Less frequent snapshots
snapshot_interval_secs = 900

# Embedded database tuning
db_cache_size = "4GB"
db_flush_interval_ms = 1000
```

### Cluster Optimization

```toml
[cluster]
# More regions for better load distribution
regions_per_worker = 8

# Faster rebalancing
rebalance_interval_secs = 60

# Message batching
message_batch_size = 100
message_batch_timeout_ms = 10
```

## Backup and Recovery

### Manual Backup

```bash
# Stop simulation
popgen stop

# Backup data directory
tar -czf backup-$(date +%Y%m%d).tar.gz ./data

# Resume
popgen --config popgen.toml run scenario.toml --resume
```

### Automatic Snapshots

```toml
[persistence]
snapshot_interval_secs = 300
keep_snapshots = 10

[persistence.backup]
enabled = true
destination = "s3://my-bucket/popgen-backups/"
interval_hours = 6
```

### Recovery

```bash
# From latest snapshot
popgen --config popgen.toml run scenario.toml --resume

# From specific snapshot
popgen --config popgen.toml run scenario.toml --resume-from ./data/snapshots/1234567890

# From backup
tar -xzf backup-20240101.tar.gz
popgen --config popgen.toml run scenario.toml --resume
```

## Observability

### Logging

```toml
[logging]
level = "info"  # trace, debug, info, warn, error
format = "json"  # json, pretty
file = "./logs/popgen.log"
rotate_size = "100MB"
keep_files = 10
```

### Metrics

Prometheus-compatible metrics:

```toml
[metrics]
enabled = true
bind = "0.0.0.0:9090"
```

Available metrics:
- `popgen_agents_total` - Total agent count
- `popgen_agents_active` - Currently active agents
- `popgen_llm_requests_total` - LLM API requests
- `popgen_llm_cache_hits` - LLM cache hit rate
- `popgen_tick_duration_seconds` - Tick processing time
- `popgen_memory_bytes` - Memory usage
- `popgen_events_total` - Events processed

### Grafana Dashboard

Import the provided dashboard:

```bash
curl -X POST http://grafana:3000/api/dashboards/db \
  -H "Content-Type: application/json" \
  -d @grafana-dashboard.json
```

## Troubleshooting

### High Memory Usage

1. Reduce `max_memories` per agent
2. Enable memory compression
3. Decrease `working_memory_size`
4. Add more worker nodes

### Slow LLM Responses

1. Increase `batch_size`
2. Enable caching
3. Use archetypes
4. Consider local LLM (Ollama/vLLM)

### Network Timeouts

1. Increase `timeout_ms` in cluster config
2. Check network latency between nodes
3. Reduce `message_batch_size`

### WAL Growing Too Large

1. Increase `snapshot_interval_secs`
2. Reduce `wal_flush_interval_ms`
3. Check disk I/O performance

### Agents Not Processing

1. Check `tick_rate_ms` is reasonable
2. Verify LLM API connectivity
3. Check for deadlocks in logs
4. Verify cluster health

## Security

### API Key Management

Never hardcode API keys. Use environment variables or secrets management:

```bash
# Environment variable
export OPENAI_API_KEY="sk-..."

# Or secrets file
echo "sk-..." > /run/secrets/openai-api-key
chmod 600 /run/secrets/openai-api-key
```

```toml
[llm]
api_key_file = "/run/secrets/openai-api-key"
```

### Network Security

For production clusters:

```toml
[cluster.security]
# Enable TLS
tls_enabled = true
cert_file = "/certs/server.crt"
key_file = "/certs/server.key"
ca_file = "/certs/ca.crt"

# Require mutual TLS
require_client_cert = true
```

### Access Control

```toml
[api]
enabled = true
bind = "0.0.0.0:8080"

[api.auth]
type = "bearer"
tokens_file = "/etc/popgen/tokens.json"
```
