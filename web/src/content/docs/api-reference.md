---
title: "API Reference"
description: "Complete reference for the PopGen REST API and WebSocket protocol"
order: 3
---

## REST Endpoints

### Health

```
GET /health
```

Returns server health status.

**Response:**
```json
{
  "status": "ok",
  "simulation": "running",
  "tick": 1234,
  "agent_count": 100,
  "speed": 1.0
}
```

### Simulation Control

```
GET /api/simulation/status
POST /api/simulation/start
POST /api/simulation/pause
POST /api/simulation/resume
POST /api/simulation/step
PUT /api/simulation/speed
```

### Agents

```
GET /api/agents
POST /api/agents
GET /api/agents/:id
PUT /api/agents/:id
DELETE /api/agents/:id
GET /api/agents/:id/memories
GET /api/agents/:id/relationships
```

### World

```
GET /api/world/graph
GET /api/world/nodes/:id
GET /api/world/viewport
```

### Events

```
GET /api/events
POST /api/events/inject
```

### Metrics

```
GET /api/metrics
GET /api/metrics/performance
```

## WebSocket Protocol

Connect to `wss://popgen-api.skelfresearch.com/ws`

### Client → Server Messages

| Type | Description |
|------|-------------|
| `subscribe` | Subscribe to channels |
| `unsubscribe` | Unsubscribe from channels |
| `viewport` | Update viewport bounds |
| `track_agent` | Track an agent for detailed updates |
| `untrack_agent` | Stop tracking an agent |
| `command` | Send simulation command |
| `inject_event` | Inject a custom event |
| `ping` | Ping for latency measurement |

### Server → Client Messages

| Type | Description |
|------|-------------|
| `welcome` | Connection confirmation |
| `agent_updates` | Full or partial agent updates |
| `agent_deltas` | Delta updates for agents |
| `agent_detail` | Detailed agent information |
| `event` | Simulation event |
| `metrics` | Performance metrics |
| `status` | Simulation status change |
| `pong` | Ping response |
| `error` | Error message |
