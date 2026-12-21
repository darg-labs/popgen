<script setup lang="ts">
import { state } from '../../stores/simulation';

function fmt(n: number) {
  return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
}
</script>

<template>
  <div class="bg-popgen-panel border border-slate-700/50 rounded-lg p-4 flex flex-col gap-3">
    <h3 class="text-sm font-semibold text-white">Metrics</h3>

    <div v-if="state.metrics" class="grid grid-cols-2 gap-2">
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">Agents</div>
        <div class="text-sm font-semibold text-popgen-text">{{ state.metrics.total_agents }}</div>
      </div>
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">Active</div>
        <div class="text-sm font-semibold text-popgen-text">{{ state.metrics.active_agents }}</div>
      </div>
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">Events/s</div>
        <div class="text-sm font-semibold text-popgen-text">{{ fmt(state.metrics.events_per_second) }}</div>
      </div>
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">LLM/s</div>
        <div class="text-sm font-semibold text-popgen-text">{{ fmt(state.metrics.llm_calls_per_second) }}</div>
      </div>
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">Cache</div>
        <div class="text-sm font-semibold text-popgen-text">{{ (state.metrics.cache_hit_rate * 100).toFixed(0) }}%</div>
      </div>
      <div class="bg-slate-800/50 rounded p-2">
        <div class="text-xs text-popgen-muted">Tick</div>
        <div class="text-sm font-semibold text-popgen-text">{{ state.metrics.tick }}</div>
      </div>
    </div>

    <p v-else class="text-xs text-popgen-muted">Waiting for metrics...</p>

    <div v-if="state.metrics?.sim_time" class="text-xs text-popgen-muted border-t border-slate-700/50 pt-2">
      Sim Time: {{ new Date(state.metrics.sim_time).toLocaleString() }}
    </div>
  </div>
</template>
