// Channel subscriptions
export type Channel = 'agents' | 'events' | 'metrics' | 'world';

// Viewport bounds
export interface ViewportBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  zoom: number;
}

// Simulation commands
export type SimCommand =
  | { cmd: 'pause' }
  | { cmd: 'resume' }
  | { cmd: 'step' }
  | { cmd: 'set_speed'; speed: number };

// Client -> Server messages
export type ClientMessage =
  | { type: 'subscribe'; channels: Channel[] }
  | { type: 'unsubscribe'; channels: Channel[] }
  | { type: 'viewport'; bounds: ViewportBounds }
  | { type: 'track_agent'; agent_id: string }
  | { type: 'untrack_agent'; agent_id: string }
  | { type: 'inject_event'; event: InjectEventPayload }
  | { type: 'command'; cmd: SimCommand }
  | { type: 'ping'; timestamp: number };

// Event injection payload
export interface InjectEventPayload {
  kind: string;
  description: string;
  name?: string;
  data?: unknown;
  agents?: string[];
  location?: number;
}

// Server -> Client messages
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

// Compact agent for viewport streaming
export interface AgentBrief {
  id: string;
  x: number;
  y: number;
  state: number; // 0=idle, 1=moving, 2=talking, 3=working, 4=sleeping
  direction: number; // 0-7 for 8 directions
}

// Delta update for agent
export interface AgentDelta {
  id: string;
  x?: number;
  y?: number;
  state?: number;
  direction?: number;
}

// Full agent details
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

// Big Five personality traits
export interface Traits {
  openness: number;
  conscientiousness: number;
  extraversion: number;
  agreeableness: number;
  neuroticism: number;
}

// Maslow needs
export interface Needs {
  physiological: number;
  safety: number;
  social: number;
  esteem: number;
  financial: number;
}

// PAD emotional model
export interface Emotion {
  pleasure: number;
  arousal: number;
  dominance: number;
  description: string;
}

// Simulation event
export interface SimEvent {
  id: string;
  timestamp: string;
  kind: string;
  description: string;
  agents: string[];
  location?: number;
}

// Metrics
export interface Metrics {
  total_agents: number;
  active_agents: number;
  events_per_second: number;
  llm_calls_per_second: number;
  cache_hit_rate: number;
  tick: number;
  sim_time: string;
}

// World changes
export type WorldChange =
  | { change_type: 'node_added'; id: number; x: number; y: number; kind: string }
  | { change_type: 'node_removed'; id: number }
  | { change_type: 'edge_added'; from: number; to: number }
  | { change_type: 'edge_removed'; from: number; to: number };

// Simulation status
export interface SimStatus {
  status: 'running' | 'paused' | 'stopped';
  tick: number;
  time: string;
  speed: number;
  agent_count: number;
}

// Agent state icon mapping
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

// Agent state colors for rendering
export const AGENT_STATE_COLORS: Record<number, number> = {
  0: 0xcccccc, // idle - gray
  1: 0x3498db, // walking - blue
  2: 0xf39c12, // working - orange
  3: 0x2ecc71, // talking - green
  4: 0x9b59b6, // sleeping - purple
  5: 0xe74c3c, // eating - red
  6: 0xe91e63, // stressed - pink
  7: 0xffeb3b, // happy - yellow
};
