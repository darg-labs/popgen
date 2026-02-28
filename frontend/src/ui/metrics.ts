import type { Metrics } from '../types';

export function updateMetricsUI(metrics: Metrics): void {
  const eventsSec = document.getElementById('events-sec');
  const llmSec = document.getElementById('llm-sec');
  const cacheHit = document.getElementById('cache-hit');

  if (eventsSec) {
    eventsSec.textContent = metrics.events_per_second.toFixed(1);
  }

  if (llmSec) {
    llmSec.textContent = metrics.llm_calls_per_second.toFixed(1);
  }

  if (cacheHit) {
    cacheHit.textContent = `${(metrics.cache_hit_rate * 100).toFixed(0)}%`;
  }
}
