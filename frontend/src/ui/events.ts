import type { SimEvent } from '../types';

const MAX_EVENTS = 50;
let events: SimEvent[] = [];

export function addEventToUI(event: SimEvent): void {
  events = [event, ...events].slice(0, MAX_EVENTS);
  renderEvents();
}

function renderEvents(): void {
  const container = document.getElementById('events-list');
  if (!container) return;

  container.innerHTML = events
    .map((event) => {
      const time = new Date(event.timestamp).toLocaleTimeString();
      return `
        <div class="event-item">
          <span class="event-time">${time}</span>
          <span class="event-desc">${escapeHtml(event.description)}</span>
        </div>
      `;
    })
    .join('');
}

function escapeHtml(text: string): string {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}
