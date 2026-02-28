import { SimulationConnection } from './connection';
import { StateManager } from './state';
import { Renderer } from './renderer';
import {
  setupControls,
  updateControlsUI,
  updateMetricsUI,
  addEventToUI,
  updateInspectorUI,
} from './ui';
import type { ServerMessage } from './types';

export class App {
  private connection: SimulationConnection;
  private state: StateManager;
  private renderer: Renderer | null = null;
  private viewportUpdateScheduled = false;

  constructor() {
    // Determine WebSocket URL
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;

    this.connection = new SimulationConnection(wsUrl);
    this.state = new StateManager();
  }

  async init(): Promise<void> {
    // Initialize renderer
    const canvasContainer = document.getElementById('canvas-container');
    if (!canvasContainer) {
      throw new Error('Canvas container not found');
    }

    this.renderer = await Renderer.create({
      container: canvasContainer,
      onViewportChange: (bounds) => this.scheduleViewportUpdate(bounds),
      onAgentClick: (agentId) => this.handleAgentClick(agentId),
    });

    // Set up UI controls
    setupControls(this.connection);

    // Connect to server
    await this.connection.connect();
    this.state.setConnected(true);

    // Subscribe to channels
    this.connection.subscribe(['agents', 'events', 'metrics']);

    // Send initial viewport
    const bounds = this.renderer.getViewportBounds();
    this.connection.updateViewport(bounds);

    // Handle messages
    this.connection.onMessage((msg) => this.handleMessage(msg));

    // Subscribe to state changes for rendering
    this.state.subscribe((state) => {
      if (this.renderer) {
        this.renderer.updateAgents(state.agents);
      }
      updateControlsUI(state.status);
      if (state.metrics) {
        updateMetricsUI(state.metrics);
      }
    });

    // Hide loading screen
    const loading = document.getElementById('loading');
    if (loading) {
      loading.classList.add('hidden');
    }

    // Handle window resize
    window.addEventListener('resize', () => {
      this.renderer?.resize();
    });
  }

  private handleMessage(msg: ServerMessage): void {
    switch (msg.type) {
      case 'agent_updates':
        this.state.updateAgents(msg.agents, msg.full);
        break;

      case 'agent_deltas':
        this.state.applyAgentDeltas(msg.deltas);
        break;

      case 'agent_detail':
        if (msg.agent.id === this.state.current.selectedAgentId) {
          this.state.setSelectedAgent(msg.agent.id, msg.agent);
          const brief = this.state.current.agents.get(msg.agent.id) ?? null;
          updateInspectorUI(msg.agent, brief);
        }
        break;

      case 'event':
        this.state.addEvent(msg.event);
        addEventToUI(msg.event);
        break;

      case 'metrics':
        this.state.setMetrics(msg.metrics);
        break;

      case 'status':
        this.state.setStatus(msg.status);
        break;

      case 'error':
        console.error('Server error:', msg.code, msg.message);
        break;

      case 'welcome':
        console.log('Connected:', msg.client_id, 'Server:', msg.server_version);
        break;

      case 'pong':
        // Could calculate latency here
        break;
    }
  }

  private scheduleViewportUpdate(bounds: { x: number; y: number; width: number; height: number; zoom: number }): void {
    if (this.viewportUpdateScheduled) return;

    this.viewportUpdateScheduled = true;
    requestAnimationFrame(() => {
      this.viewportUpdateScheduled = false;
      this.connection.updateViewport(bounds);
      this.state.setViewport(bounds);
    });
  }

  private handleAgentClick(agentId: string | null): void {
    const previousId = this.state.current.selectedAgentId;

    if (previousId && previousId !== agentId) {
      this.connection.untrackAgent(previousId);
    }

    this.state.setSelectedAgent(agentId, null);
    this.renderer?.setSelectedAgent(agentId);

    if (agentId) {
      this.connection.trackAgent(agentId);
      const brief = this.state.current.agents.get(agentId) ?? null;
      updateInspectorUI(null, brief);
    } else {
      updateInspectorUI(null, null);
    }
  }
}
