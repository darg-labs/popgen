import type { AgentBrief, AgentFull, SimEvent, SimStatus, Metrics } from './types';

export interface AppState {
  // Connection
  connected: boolean;

  // Simulation status
  status: SimStatus;

  // Agents in viewport
  agents: Map<string, AgentBrief>;

  // Selected agent
  selectedAgentId: string | null;
  selectedAgent: AgentFull | null;

  // Recent events
  events: SimEvent[];

  // Metrics
  metrics: Metrics | null;

  // Viewport
  viewport: {
    x: number;
    y: number;
    width: number;
    height: number;
    zoom: number;
  };
}

export function createInitialState(): AppState {
  return {
    connected: false,
    status: {
      status: 'stopped',
      tick: 0,
      time: new Date().toISOString(),
      speed: 1.0,
      agent_count: 0,
    },
    agents: new Map(),
    selectedAgentId: null,
    selectedAgent: null,
    events: [],
    metrics: null,
    viewport: {
      x: 0,
      y: 0,
      width: 800,
      height: 600,
      zoom: 1.0,
    },
  };
}

export type StateListener = (state: AppState) => void;

export class StateManager {
  private state: AppState;
  private listeners: Set<StateListener> = new Set();

  constructor() {
    this.state = createInitialState();
  }

  get current(): AppState {
    return this.state;
  }

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }

  setConnected(connected: boolean): void {
    this.state = { ...this.state, connected };
    this.notify();
  }

  setStatus(status: SimStatus): void {
    this.state = { ...this.state, status };
    this.notify();
  }

  updateAgents(agents: AgentBrief[], full: boolean): void {
    if (full) {
      // Replace all agents
      this.state.agents.clear();
    }
    for (const agent of agents) {
      this.state.agents.set(agent.id, agent);
    }
    this.notify();
  }

  applyAgentDeltas(deltas: Array<{ id: string; x?: number; y?: number; state?: number; direction?: number }>): void {
    for (const delta of deltas) {
      const agent = this.state.agents.get(delta.id);
      if (agent) {
        if (delta.x !== undefined) agent.x = delta.x;
        if (delta.y !== undefined) agent.y = delta.y;
        if (delta.state !== undefined) agent.state = delta.state;
        if (delta.direction !== undefined) agent.direction = delta.direction;
      }
    }
    this.notify();
  }

  setSelectedAgent(agentId: string | null, details: AgentFull | null = null): void {
    this.state = {
      ...this.state,
      selectedAgentId: agentId,
      selectedAgent: details,
    };
    this.notify();
  }

  addEvent(event: SimEvent): void {
    // Keep last 100 events
    const events = [event, ...this.state.events].slice(0, 100);
    this.state = { ...this.state, events };
    this.notify();
  }

  setMetrics(metrics: Metrics): void {
    this.state = { ...this.state, metrics };
    this.notify();
  }

  setViewport(viewport: AppState['viewport']): void {
    this.state = { ...this.state, viewport };
    this.notify();
  }
}
