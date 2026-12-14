---
title: "Getting Started"
description: "Run your first PopGen simulation in minutes"
order: 1
---

This guide will help you run your first PopGen simulation.

## Prerequisites

- Rust 1.75+
- Node.js 20+ (for the web frontend)
- A running LLM provider (Ollama recommended)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/skelf-labs/popgen.git
cd popgen
```

2. Build the project:
```bash
cargo build --release
```

3. Configure your LLM provider:
```bash
export LLM_PROVIDER=ollama
export OLLAMA_HOST=https://api.ollama.com
export OLLAMA_MODEL=minimax-text-01-v2
```

## Running the API Server

Start the simulation API:
```bash
cargo run --release -- serve --bind 0.0.0.0:8080
```

The server will automatically:
- Check for existing snapshots and resume if found
- Spawn a default simulation (100 agents) if no snapshot exists
- Start the tick loop immediately

## Running the Web Frontend

In a separate terminal:
```bash
cd web
npm install
npm run dev
```

Open `http://localhost:4321` in your browser.

## API Endpoints

- `GET /health` - Health check
- `GET /api/simulation/status` - Simulation status
- `POST /api/simulation/start` - Start simulation
- `POST /api/simulation/pause` - Pause simulation
- `POST /api/simulation/resume` - Resume simulation
- `GET /api/agents` - List all agents
- `GET /ws` - WebSocket for real-time updates
