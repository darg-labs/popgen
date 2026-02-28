import type { AgentFull, AgentBrief } from '../types';
import { AGENT_STATES } from '../types';

export function updateInspectorUI(agent: AgentFull | null, brief: AgentBrief | null): void {
  const panel = document.getElementById('agent-panel');
  if (!panel) return;

  const content = panel.querySelector('.panel-content');
  if (!content) return;

  if (!agent && !brief) {
    content.innerHTML = '<div class="no-selection">Click on an agent to select</div>';
    return;
  }

  if (agent) {
    content.innerHTML = `
      <div class="agent-detail">
        <div class="agent-name">${escapeHtml(agent.name)}</div>
        <div class="agent-id">${agent.id}</div>
        <div class="agent-state">State: ${escapeHtml(agent.state)}</div>
        ${agent.current_activity ? `<div class="agent-activity">Activity: ${escapeHtml(agent.current_activity)}</div>` : ''}

        <div class="section-header">Personality</div>
        ${renderBar('Openness', agent.traits.openness)}
        ${renderBar('Conscientiousness', agent.traits.conscientiousness)}
        ${renderBar('Extraversion', agent.traits.extraversion)}
        ${renderBar('Agreeableness', agent.traits.agreeableness)}
        ${renderBar('Neuroticism', agent.traits.neuroticism)}

        <div class="section-header">Needs</div>
        ${renderBar('Physiological', agent.needs.physiological)}
        ${renderBar('Safety', agent.needs.safety)}
        ${renderBar('Social', agent.needs.social)}
        ${renderBar('Esteem', agent.needs.esteem)}
        ${renderBar('Financial', agent.needs.financial)}

        <div class="section-header">Emotion</div>
        <div class="emotion-desc">${escapeHtml(agent.emotion.description)}</div>
        ${renderBar('Pleasure', (agent.emotion.pleasure + 1) / 2)}
        ${renderBar('Arousal', (agent.emotion.arousal + 1) / 2)}
        ${renderBar('Dominance', (agent.emotion.dominance + 1) / 2)}

        <div class="section-header">Stats</div>
        <div class="stat">Relationships: ${agent.relationships_count}</div>
        <div class="stat">Memories: ${agent.memories_count}</div>
      </div>
    `;
  } else if (brief) {
    const stateName = AGENT_STATES[brief.state] ?? 'unknown';
    content.innerHTML = `
      <div class="agent-brief">
        <div class="agent-id">${brief.id}</div>
        <div class="agent-state">State: ${stateName}</div>
        <div class="agent-pos">Position: (${brief.x.toFixed(1)}, ${brief.y.toFixed(1)})</div>
        <div class="loading">Loading details...</div>
      </div>
    `;
  }
}

function renderBar(label: string, value: number): string {
  const percent = Math.max(0, Math.min(100, value * 100));
  return `
    <div class="bar-container">
      <div class="bar-label">${label}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width: ${percent}%"></div>
      </div>
      <div class="bar-value">${percent.toFixed(0)}%</div>
    </div>
  `;
}

function escapeHtml(text: string): string {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

// Add styles for inspector
const style = document.createElement('style');
style.textContent = `
  .agent-detail, .agent-brief {
    font-size: 12px;
  }

  .agent-name {
    font-size: 16px;
    font-weight: bold;
    color: #e94560;
    margin-bottom: 4px;
  }

  .agent-id {
    font-size: 10px;
    color: #666;
    margin-bottom: 8px;
    word-break: break-all;
  }

  .agent-state, .agent-activity, .agent-pos {
    color: #fff;
    margin-bottom: 4px;
  }

  .section-header {
    color: #e94560;
    font-weight: bold;
    margin: 12px 0 6px 0;
    font-size: 11px;
    text-transform: uppercase;
  }

  .bar-container {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
  }

  .bar-label {
    width: 100px;
    color: #888;
    font-size: 11px;
  }

  .bar-track {
    flex: 1;
    height: 8px;
    background: #0f3460;
    border-radius: 4px;
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    background: #e94560;
    border-radius: 4px;
    transition: width 0.3s ease;
  }

  .bar-value {
    width: 32px;
    text-align: right;
    color: #fff;
    font-size: 11px;
  }

  .emotion-desc {
    color: #fff;
    margin-bottom: 8px;
    font-style: italic;
  }

  .stat {
    color: #fff;
    margin-bottom: 4px;
  }

  .loading {
    color: #888;
    font-style: italic;
  }
`;
document.head.appendChild(style);
