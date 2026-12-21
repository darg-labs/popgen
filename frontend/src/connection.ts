import type {
  ClientMessage,
  ServerMessage,
  Channel,
  ViewportBounds,
  SimCommand,
  InjectEventPayload,
} from './types';

export type MessageHandler = (msg: ServerMessage) => void;

export class SimulationConnection {
  private ws: WebSocket | null = null;
  private handlers: Set<MessageHandler> = new Set();
  private reconnectTimeout: number | null = null;
  private clientId: string | null = null;
  private serverVersion: string | null = null;

  constructor(private readonly url: string) {}

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(this.url);

        this.ws.onopen = () => {
          console.log('WebSocket connected');
          if (this.reconnectTimeout !== null) {
            clearTimeout(this.reconnectTimeout);
            this.reconnectTimeout = null;
          }
          resolve();
        };

        this.ws.onclose = () => {
          console.log('WebSocket disconnected');
          this.scheduleReconnect();
        };

        this.ws.onerror = (err) => {
          console.error('WebSocket error:', err);
          reject(err);
        };

        this.ws.onmessage = (event) => {
          try {
            const msg = JSON.parse(event.data) as ServerMessage;
            this.handleMessage(msg);
          } catch (e) {
            console.error('Failed to parse message:', e);
          }
        };
      } catch (e) {
        reject(e);
      }
    });
  }

  private handleMessage(msg: ServerMessage): void {
    if (msg.type === 'welcome') {
      this.clientId = msg.client_id;
      this.serverVersion = msg.server_version;
      console.log(`Connected as ${this.clientId}, server v${this.serverVersion}`);
    }

    for (const handler of this.handlers) {
      try {
        handler(msg);
      } catch (e) {
        console.error('Handler error:', e);
      }
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimeout === null) {
      this.reconnectTimeout = window.setTimeout(() => {
        this.reconnectTimeout = null;
        this.connect().catch(() => {
          this.scheduleReconnect();
        });
      }, 2000);
    }
  }

  onMessage(handler: MessageHandler): () => void {
    this.handlers.add(handler);
    return () => this.handlers.delete(handler);
  }

  private send(msg: ClientMessage): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(msg));
    }
  }

  subscribe(channels: Channel[]): void {
    this.send({ type: 'subscribe', channels });
  }

  unsubscribe(channels: Channel[]): void {
    this.send({ type: 'unsubscribe', channels });
  }

  updateViewport(bounds: ViewportBounds): void {
    this.send({ type: 'viewport', bounds });
  }

  trackAgent(agentId: string): void {
    this.send({ type: 'track_agent', agent_id: agentId });
  }

  untrackAgent(agentId: string): void {
    this.send({ type: 'untrack_agent', agent_id: agentId });
  }

  injectEvent(event: InjectEventPayload): void {
    this.send({ type: 'inject_event', event });
  }

  command(cmd: SimCommand): void {
    this.send({ type: 'command', cmd });
  }

  ping(): void {
    this.send({ type: 'ping', timestamp: Date.now() });
  }

  disconnect(): void {
    if (this.reconnectTimeout !== null) {
      clearTimeout(this.reconnectTimeout);
      this.reconnectTimeout = null;
    }
    this.ws?.close();
    this.ws = null;
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}
