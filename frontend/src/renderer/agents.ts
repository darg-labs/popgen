import { Container, Graphics, Text, TextStyle } from 'pixi.js';
import type { AgentBrief } from '../types';
import { AGENT_STATE_COLORS } from '../types';
import { worldToScreen } from './isometric';

interface AgentSprite {
  container: Container;
  body: Graphics;
  direction: Graphics;
  label: Text | null;
  lastState: number;
  lastDirection: number;
}

export class AgentRenderer {
  private sprites: Map<string, AgentSprite> = new Map();
  private selectedId: string | null = null;

  constructor(private readonly container: Container) {}

  updateAgents(agents: Map<string, AgentBrief>): void {
    // Remove sprites for agents no longer present
    for (const [id, sprite] of this.sprites) {
      if (!agents.has(id)) {
        this.container.removeChild(sprite.container);
        sprite.body.destroy();
        sprite.direction.destroy();
        sprite.label?.destroy();
        sprite.container.destroy();
        this.sprites.delete(id);
      }
    }

    // Update or create sprites
    for (const [id, agent] of agents) {
      let sprite = this.sprites.get(id);

      if (!sprite) {
        sprite = this.createSprite(id);
        this.sprites.set(id, sprite);
        this.container.addChild(sprite.container);
      }

      this.updateSprite(sprite, agent);
    }

    // Sort by y-position for correct depth ordering
    this.container.children.sort((a, b) => a.y - b.y);
  }

  private createSprite(id: string): AgentSprite {
    const container = new Container();

    // Agent body (circle)
    const body = new Graphics();
    body.circle(0, 0, 8);
    body.fill({ color: 0xcccccc });
    body.stroke({ color: 0x333333, width: 1 });

    // Direction indicator
    const direction = new Graphics();
    direction.moveTo(0, 0);
    direction.lineTo(10, 0);
    direction.stroke({ color: 0x333333, width: 2 });

    container.addChild(body);
    container.addChild(direction);

    return {
      container,
      body,
      direction,
      label: null,
      lastState: -1,
      lastDirection: -1,
    };
  }

  private updateSprite(sprite: AgentSprite, agent: AgentBrief): void {
    // Convert world position to isometric screen position
    const [screenX, screenY] = worldToScreen(agent.x, agent.y);
    sprite.container.x = screenX;
    sprite.container.y = screenY;

    // Update state color if changed
    if (sprite.lastState !== agent.state) {
      sprite.lastState = agent.state;
      const color = AGENT_STATE_COLORS[agent.state] ?? 0xcccccc;
      sprite.body.clear();
      sprite.body.circle(0, 0, 8);
      sprite.body.fill({ color });
      sprite.body.stroke({ color: 0x333333, width: 1 });
    }

    // Update direction if changed
    if (sprite.lastDirection !== agent.direction) {
      sprite.lastDirection = agent.direction;
      const angle = (agent.direction * Math.PI) / 4;
      sprite.direction.rotation = angle;
    }

    // Highlight selected agent
    const isSelected = agent.id === this.selectedId;
    sprite.container.alpha = isSelected ? 1.0 : 0.8;
    if (isSelected) {
      sprite.body.clear();
      sprite.body.circle(0, 0, 10);
      sprite.body.fill({ color: AGENT_STATE_COLORS[agent.state] ?? 0xcccccc });
      sprite.body.stroke({ color: 0xe94560, width: 3 });
    }
  }

  setSelected(agentId: string | null): void {
    this.selectedId = agentId;
  }

  getAgentAt(screenX: number, screenY: number): string | null {
    // Check each agent sprite
    for (const [id, sprite] of this.sprites) {
      const dx = sprite.container.x - screenX;
      const dy = sprite.container.y - screenY;
      const distance = Math.sqrt(dx * dx + dy * dy);
      if (distance < 12) { // Hit radius
        return id;
      }
    }
    return null;
  }

  clear(): void {
    for (const sprite of this.sprites.values()) {
      sprite.body.destroy();
      sprite.direction.destroy();
      sprite.label?.destroy();
      sprite.container.destroy();
    }
    this.sprites.clear();
    this.container.removeChildren();
  }
}
