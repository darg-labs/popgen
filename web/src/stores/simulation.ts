import { reactive, computed } from 'vue';
import type {
  AgentBrief,
  AgentDelta,
  AgentFull,
  SimEvent,
  Metrics,
  SimStatus,
  ViewportBounds,
  SimCommand,
  ServerMessage,
  Channel,
  InjectEventPayload,
} from '../types/simulation';

interface SimulationState {
  isConnected: boolean;
  clientId: string | null;
  serverVersion: string | null;
  status: SimStatus;
  agents: Map<string, AgentBrief>;
  selectedAgentId: string | null;
  selectedAgent: AgentFull | null;
  events: SimEvent[];
  metrics: Metrics | null;
  viewport: ViewportBounds;
}

const state = reactive<SimulationState>({
  isConnected: false,
  clientId: null,
  serverVersion: null,
  status: {
    status: 'stopped',
    tick: 0,
    time: new Date().toISOString(),
    speed: 1,
    agent_count: 0,
  },
  agents: new Map(),
  selectedAgentId: null,
  selectedAgent: null,
  events: [],
  metrics: null,
  viewport: { x: 0, y: 0, width: 1000, height: 1000, zoom: 1 },
});

let ws: WebSocket | null = null;
let reconnectTimeout: number | null = null;

const agentList = computed(() => Array.from(state.agents.values()));

function handleMessage(msg: ServerMessage) {
  switch (msg.type) {
    case 'welcome':
      state.clientId = msg.client_id;
      state.serverVersion = msg.server_version;
      subscribe(['agents', 'events', 'metrics']);
      break;

    case 'agent_updates':
      for (const agent of msg.agents) {
        state.agents.set(agent.id, agent);
      }
      break;

    case 'agent_deltas':
      for (const delta of msg.deltas) {
        const existing = state.agents.get(delta.id);
        if (existing) {
          state.agents.set(delta.id, {
            ...existing,
            ...delta,
          });
        }
      }
      break;

    case 'agent_detail':
      if (msg.agent.id === state.selectedAgentId) {
        state.selectedAgent = msg.agent;
      }
      break;

    case 'event':
      state.events.unshift(msg.event);
      if (state.events.length > 100) {
        state.events.splice(100);
      }
      break;

    case 'metrics':
      state.metrics = msg.metrics;
      break;

    case 'status':
      state.status = msg.status;
      break;

    case 'error':
      console.error('Server error:', msg.code, msg.message);
      break;
  }
}

function scheduleReconnect(url: string) {
  if (reconnectTimeout !== null) return;
  reconnectTimeout = window.setTimeout(() => {
    reconnectTimeout = null;
    connect(url).catch(() => scheduleReconnect(url));
  }, 2000);
}

function send(msg: { type: string; [key: string]: unknown }) {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(msg));
  }
}

export function connect(url: string): Promise<void> {
  return new Promise((resolve, reject) => {
    try {
      ws = new WebSocket(url);

      ws.onopen = () => {
        state.isConnected = true;
        if (reconnectTimeout !== null) {
          clearTimeout(reconnectTimeout);
          reconnectTimeout = null;
        }
        resolve();
      };

      ws.onclose = () => {
        state.isConnected = false;
        scheduleReconnect(url);
      };

      ws.onerror = (err) => {
        reject(err);
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data) as ServerMessage;
          handleMessage(msg);
        } catch (e) {
          console.error('Failed to parse message:', e);
        }
      };
    } catch (e) {
      reject(e);
    }
  });
}

export function subscribe(channels: Channel[]) {
  send({ type: 'subscribe', channels });
}

export function unsubscribe(channels: Channel[]) {
  send({ type: 'unsubscribe', channels });
}

export function updateViewport(bounds: ViewportBounds) {
  state.viewport = bounds;
  send({ type: 'viewport', bounds });
}

export function trackAgent(agentId: string) {
  send({ type: 'track_agent', agent_id: agentId });
}

export function untrackAgent(agentId: string) {
  send({ type: 'untrack_agent', agent_id: agentId });
}

export function command(cmd: SimCommand) {
  send({ type: 'command', cmd });
}

export function injectEvent(event: InjectEventPayload) {
  send({ type: 'inject_event', event });
}

export function ping() {
  send({ type: 'ping', timestamp: Date.now() });
}

export function disconnect() {
  if (reconnectTimeout !== null) {
    clearTimeout(reconnectTimeout);
    reconnectTimeout = null;
  }
  ws?.close();
  ws = null;
  state.isConnected = false;
}

export function selectAgent(agentId: string | null) {
  const previousId = state.selectedAgentId;
  if (previousId && previousId !== agentId) {
    untrackAgent(previousId);
  }

  state.selectedAgentId = agentId;
  state.selectedAgent = null;

  if (agentId) {
    trackAgent(agentId);
  }
}

export { state, agentList };
