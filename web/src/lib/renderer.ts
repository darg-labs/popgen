import { Application, Container, Graphics } from 'pixi.js';
import type { AgentBrief, ViewportBounds } from '../types/simulation';
import { AGENT_STATE_COLORS } from '../types/simulation';

export interface RendererOptions {
  container: HTMLElement;
  onViewportChange?: (bounds: ViewportBounds) => void;
  onAgentClick?: (agentId: string) => void;
}

const WORLD_SIZE = 1200;
const GRID_SPACING = 100;
const AGENT_RADIUS = 4;
const SELECTION_RADIUS = 7;

export class Renderer {
  private app: Application;
  private world: Container;
  private grid: Graphics;
  private agentsLayer: Container;
  private selectionLayer: Graphics;
  private agentSprites = new Map<string, Graphics>();
  private selectedId: string | null = null;

  private onViewportChange?: (bounds: ViewportBounds) => void;
  private onAgentClick?: (agentId: string) => void;

  private isDragging = false;
  private lastPointer = { x: 0, y: 0 };
  private pendingViewportUpdate = false;

  private constructor(app: Application, options: RendererOptions) {
    this.app = app;
    this.onViewportChange = options.onViewportChange;
    this.onAgentClick = options.onAgentClick;

    this.world = new Container();
    this.app.stage.addChild(this.world);

    this.grid = new Graphics();
    this.drawGrid();
    this.world.addChild(this.grid);

    this.agentsLayer = new Container();
    this.world.addChild(this.agentsLayer);

    this.selectionLayer = new Graphics();
    this.world.addChild(this.selectionLayer);

    this.setupInteraction();
  }

  static async create(options: RendererOptions): Promise<Renderer> {
    const app = new Application();
    await app.init({
      background: '#0f172a',
      resizeTo: options.container,
      antialias: true,
      resolution: window.devicePixelRatio || 1,
      autoDensity: true,
    });
    options.container.appendChild(app.canvas);

    // Center the world initially so (0,0) is roughly in view
    const renderer = new Renderer(app, options);
    renderer.world.x = app.screen.width / 2 - WORLD_SIZE / 2;
    renderer.world.y = app.screen.height / 2 - WORLD_SIZE / 2;
    renderer.emitViewportChange();

    return renderer;
  }

  private drawGrid() {
    const g = this.grid;
    const max = WORLD_SIZE;
    const color = 0x1e293b;

    for (let i = 0; i <= max; i += GRID_SPACING) {
      g.moveTo(i, 0);
      g.lineTo(i, max);
      g.stroke({ color, width: 1 });

      g.moveTo(0, i);
      g.lineTo(max, i);
      g.stroke({ color, width: 1 });
    }
  }

  private setupInteraction() {
    const canvas = this.app.canvas;

    canvas.addEventListener('pointerdown', (e) => {
      this.isDragging = true;
      this.lastPointer = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastPointer.x;
      const dy = e.clientY - this.lastPointer.y;
      this.lastPointer = { x: e.clientX, y: e.clientY };

      this.world.x += dx;
      this.world.y += dy;
      this.scheduleViewportUpdate();
    });

    canvas.addEventListener('pointerup', () => {
      this.isDragging = false;
      this.emitViewportChange();
    });

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      const scale = this.world.scale.x;
      const worldX = (mouseX - this.world.x) / scale;
      const worldY = (mouseY - this.world.y) / scale;

      const delta = -e.deltaY * 0.001;
      const newScale = Math.max(0.1, Math.min(10, scale * (1 + delta)));

      this.world.scale.set(newScale);
      this.world.x = mouseX - worldX * newScale;
      this.world.y = mouseY - worldY * newScale;

      this.scheduleViewportUpdate();
    }, { passive: false });

    // Stage-level click to clear selection when clicking empty space
    this.app.stage.eventMode = 'static';
    this.app.stage.hitArea = this.app.screen;
    this.app.stage.on('pointerdown', (e) => {
      // If the event target is the stage itself (not an agent), clear selection
      if (e.target === this.app.stage) {
        this.onAgentClick?.('');
      }
    });
  }

  private scheduleViewportUpdate() {
    if (this.pendingViewportUpdate) return;
    this.pendingViewportUpdate = true;
    requestAnimationFrame(() => {
      this.pendingViewportUpdate = false;
      this.emitViewportChange();
    });
  }

  private emitViewportChange() {
    if (!this.onViewportChange) return;
    const scale = this.world.scale.x;
    const x = -this.world.x / scale;
    const y = -this.world.y / scale;
    const width = this.app.screen.width / scale;
    const height = this.app.screen.height / scale;

    this.onViewportChange({ x, y, width, height, zoom: scale });
  }

  updateAgents(agents: Map<string, AgentBrief>) {
    const seen = new Set<string>();

    for (const [id, agent] of agents) {
      seen.add(id);
      let sprite = this.agentSprites.get(id);

      if (!sprite) {
        sprite = new Graphics();
        sprite.eventMode = 'static';
        sprite.cursor = 'pointer';
        sprite.on('pointerdown', (e) => {
          e.stopPropagation();
          this.onAgentClick?.(id);
        });
        this.agentSprites.set(id, sprite);
        this.agentsLayer.addChild(sprite);
      }

      // Redraw if position or state changed
      const color = AGENT_STATE_COLORS[agent.state] ?? 0xcccccc;
      sprite.clear();
      sprite.circle(0, 0, AGENT_RADIUS);
      sprite.fill(color);
      sprite.x = agent.x;
      sprite.y = agent.y;
    }

    // Remove agents no longer present
    for (const [id, sprite] of this.agentSprites) {
      if (!seen.has(id)) {
        this.agentsLayer.removeChild(sprite);
        sprite.destroy();
        this.agentSprites.delete(id);
      }
    }

    this.drawSelection();
  }

  setSelectedAgent(id: string | null) {
    this.selectedId = id;
    this.drawSelection();
  }

  private drawSelection() {
    const g = this.selectionLayer;
    g.clear();

    if (!this.selectedId) return;
    const sprite = this.agentSprites.get(this.selectedId);
    if (!sprite) return;

    g.circle(sprite.x, sprite.y, SELECTION_RADIUS);
    g.stroke({ color: 0x60a5fa, width: 2 });
  }

  resize() {
    // resizeTo in init handles canvas resizing automatically;
    // just re-emit viewport in case screen dimensions changed
    this.emitViewportChange();
  }

  destroy() {
    this.app.destroy(true, { children: true, texture: true });
  }
}
