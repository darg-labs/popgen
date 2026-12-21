import { Application, Container, Graphics } from 'pixi.js';
import type { AgentBrief } from '../types';
import { Camera } from './camera';
import { AgentRenderer } from './agents';
import { worldToScreen, screenToWorld } from './isometric';

export interface RendererOptions {
  container: HTMLElement;
  onViewportChange?: (bounds: { x: number; y: number; width: number; height: number; zoom: number }) => void;
  onAgentClick?: (agentId: string | null) => void;
}

export class Renderer {
  private app: Application;
  private worldContainer: Container;
  private camera: Camera;
  private agentRenderer: AgentRenderer;
  private gridGraphics: Graphics;
  private onAgentClick: ((agentId: string | null) => void) | null = null;

  private constructor(
    app: Application,
    worldContainer: Container,
    camera: Camera,
    agentRenderer: AgentRenderer,
    gridGraphics: Graphics
  ) {
    this.app = app;
    this.worldContainer = worldContainer;
    this.camera = camera;
    this.agentRenderer = agentRenderer;
    this.gridGraphics = gridGraphics;
  }

  static async create(options: RendererOptions): Promise<Renderer> {
    const app = new Application();
    await app.init({
      resizeTo: options.container,
      backgroundColor: 0x1a1a2e,
      antialias: true,
    });

    options.container.appendChild(app.canvas);

    // Create world container for camera transforms
    const worldContainer = new Container();
    app.stage.addChild(worldContainer);

    // Create grid
    const gridGraphics = new Graphics();
    worldContainer.addChild(gridGraphics);

    // Create agent layer
    const agentLayer = new Container();
    worldContainer.addChild(agentLayer);

    // Create camera
    const camera = new Camera(worldContainer, app.canvas);
    if (options.onViewportChange) {
      camera.setViewportChangeHandler(() => {
        options.onViewportChange?.(camera.getViewportBounds());
      });
    }

    // Create agent renderer
    const agentRenderer = new AgentRenderer(agentLayer);

    const renderer = new Renderer(app, worldContainer, camera, agentRenderer, gridGraphics);

    // Set up click handling
    renderer.onAgentClick = options.onAgentClick ?? null;
    app.canvas.addEventListener('click', (e) => renderer.handleClick(e));

    // Draw initial grid
    renderer.drawGrid();

    // Center camera
    camera.centerOn(0, 0);

    return renderer;
  }

  private drawGrid(): void {
    this.gridGraphics.clear();

    const gridSize = 50;
    const gridCount = 20;

    this.gridGraphics.setStrokeStyle({ color: 0x2a2a4e, width: 1 });

    for (let i = -gridCount; i <= gridCount; i++) {
      // Vertical lines in world space
      const [x1, y1] = worldToScreen(i * gridSize, -gridCount * gridSize);
      const [x2, y2] = worldToScreen(i * gridSize, gridCount * gridSize);
      this.gridGraphics.moveTo(x1, y1);
      this.gridGraphics.lineTo(x2, y2);

      // Horizontal lines in world space
      const [x3, y3] = worldToScreen(-gridCount * gridSize, i * gridSize);
      const [x4, y4] = worldToScreen(gridCount * gridSize, i * gridSize);
      this.gridGraphics.moveTo(x3, y3);
      this.gridGraphics.lineTo(x4, y4);
    }

    this.gridGraphics.stroke();
  }

  private handleClick(e: MouseEvent): void {
    const rect = this.app.canvas.getBoundingClientRect();
    const canvasX = e.clientX - rect.left;
    const canvasY = e.clientY - rect.top;

    // Transform to world container coordinates
    const worldPoint = this.worldContainer.toLocal({ x: canvasX, y: canvasY });

    // Check for agent click
    const agentId = this.agentRenderer.getAgentAt(worldPoint.x, worldPoint.y);
    if (this.onAgentClick) {
      this.onAgentClick(agentId);
    }
  }

  updateAgents(agents: Map<string, AgentBrief>): void {
    this.agentRenderer.updateAgents(agents);
  }

  setSelectedAgent(agentId: string | null): void {
    this.agentRenderer.setSelected(agentId);
  }

  getViewportBounds(): { x: number; y: number; width: number; height: number; zoom: number } {
    return this.camera.getViewportBounds();
  }

  centerOn(worldX: number, worldY: number): void {
    const [screenX, screenY] = worldToScreen(worldX, worldY);
    this.camera.centerOn(screenX, screenY);
  }

  resize(): void {
    this.app.resize();
  }

  destroy(): void {
    this.agentRenderer.clear();
    this.app.destroy(true);
  }
}

export { worldToScreen, screenToWorld };
