export type Channel = 'agents' | 'events' | 'metrics' | 'world';

export interface ViewportBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  zoom: number;
}

export type SimCommand =
  | { cmd: 'pause' }
  | { cmd: 'resume' }
  | { cmd: 'step' }
  | { cmd: 'set_speed'; speed: number };

export interface InjectEventPayload {
  kind: string;
  description: string;
  name?: string;
  data?: unknown;
  agents?: string[];
  location?: number;
}

export type ClientMessage =
  | { type: 'subscribe'; channels: Channel[] }
  | { type: 'unsubscribe'; channels: Channel[] }
  | { type: 'viewport'; bounds: ViewportBounds }
  | { type: 'track_agent'; agent_id: string }
  | { type: 'untrack_agent'; agent_id: string }
  | { type: 'inject_event'; event: InjectEventPayload }
  | { type: 'command'; cmd: SimCommand }
  | { type: 'ping'; timestamp: number };

export type ServerMessage =
  | { type: 'agent_updates'; agents: AgentBrief[]; full: boolean }
  | { type: 'agent_deltas'; deltas: AgentDelta[] }
  | { type: 'agent_detail'; agent: AgentFull }
  | { type: 'event'; event: SimEvent }
  | { type: 'metrics'; metrics: Metrics }
  | { type: 'world_update'; changes: WorldChange[] }
  | { type: 'status'; status: SimStatus }
  | { type: 'error'; code: string; message: string }
  | { type: 'pong'; timestamp: number; server_time: number }
  | { type: 'welcome'; client_id: string; server_version: string };

export interface AgentBrief {
  id: string;
  x: number;
  y: number;
  state: number;
  direction: number;
}

export interface AgentDelta {
  id: string;
  x?: number;
  y?: number;
  state?: number;
  direction?: number;
}

export interface AgentFull {
  id: string;
  name: string;
  x: number;
  y: number;
  state: string;
  traits: Traits;
  needs: Needs;
  emotion: Emotion;
  current_activity?: string;
  relationships_count: number;
  memories_count: number;
}

export interface Traits {
  openness: number;
  conscientiousness: number;
  extraversion: number;
  agreeableness: number;
  neuroticism: number;
}

export interface Needs {
  physiological: number;
  safety: number;
  social: number;
  esteem: number;
  financial: number;
}

export interface Emotion {
  pleasure: number;
  arousal: number;
  dominance: number;
  description: string;
}

export interface SimEvent {
  id: string;
  timestamp: string;
  kind: string;
  description: string;
  agents: string[];
  location?: number;
}

export interface Metrics {
  total_agents: number;
  active_agents: number;
  events_per_second: number;
  llm_calls_per_second: number;
  cache_hit_rate: number;
  tick: number;
  sim_time: string;
}

export interface SimStatus {
  status: 'running' | 'paused' | 'stopped';
  tick: number;
  time: string;
  speed: number;
  agent_count: number;
}

export type WorldChange =
  | { change_type: 'node_added'; id: number; x: number; y: number; kind: string }
  | { change_type: 'node_removed'; id: number }
  | { change_type: 'edge_added'; from: number; to: number }
  | { change_type: 'edge_removed'; from: number; to: number };

export const AGENT_STATES: Record<number, string> = {
  0: 'idle',
  1: 'walking',
  2: 'working',
  3: 'talking',
  4: 'sleeping',
  5: 'eating',
  6: 'stressed',
  7: 'happy',
};

export const AGENT_STATE_COLORS: Record<number, number> = {
  0: 0xcccccc,
  1: 0x3498db,
  2: 0xf39c12,
  3: 0x2ecc71,
  4: 0x9b59b6,
  5: 0xe74c3c,
  6: 0xe91e63,
  7: 0xffeb3b,
};
