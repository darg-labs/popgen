<script setup lang="ts">
import { computed } from 'vue';
import { state, command } from '../../stores/simulation';

const statusText = computed(() => {
  if (!state.isConnected) return 'Disconnected';
  return state.status.status.charAt(0).toUpperCase() + state.status.status.slice(1);
});

const statusColor = computed(() => {
  switch (state.status.status) {
    case 'running': return 'text-green-400';
    case 'paused': return 'text-yellow-400';
    case 'stopped': return 'text-red-400';
    default: return 'text-popgen-muted';
  }
});

function pause() {
  command({ cmd: 'pause' });
}

function resume() {
  command({ cmd: 'resume' });
}

function step() {
  command({ cmd: 'step' });
}

function setSpeed(speed: number) {
  command({ cmd: 'set_speed', speed });
}
</script>

<template>
  <div class="bg-popgen-panel border border-slate-700/50 rounded-lg p-4 flex flex-col gap-3">
    <div class="flex items-center justify-between">
      <div class="flex items-center gap-2">
        <div :class="['w-2 h-2 rounded-full', state.isConnected ? 'bg-green-500' : 'bg-red-500']" />
        <span class="text-sm font-medium" :class="statusColor">{{ statusText }}</span>
      </div>
      <span class="text-xs text-popgen-muted">Tick: {{ state.status.tick }}</span>
    </div>

    <div class="flex items-center gap-2">
      <button
        v-if="state.status.status === 'running'"
        @click="pause"
        class="px-3 py-1.5 bg-yellow-500/20 text-yellow-400 rounded text-sm font-medium hover:bg-yellow-500/30 transition-colors"
      >
        Pause
      </button>
      <button
        v-else-if="state.status.status === 'paused' || state.status.status === 'stopped'"
        @click="resume"
        class="px-3 py-1.5 bg-green-500/20 text-green-400 rounded text-sm font-medium hover:bg-green-500/30 transition-colors"
      >
        Play
      </button>
      <button
        @click="step"
        :disabled="state.status.status !== 'paused'"
        class="px-3 py-1.5 bg-popgen-panel border border-slate-600 text-popgen-text rounded text-sm font-medium hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      >
        Step
      </button>
    </div>

    <div class="flex items-center gap-2">
      <span class="text-xs text-popgen-muted">Speed:</span>
      <input
        type="range"
        min="0.1"
        max="5"
        step="0.1"
        :value="state.status.speed"
        @input="(e) => setSpeed(parseFloat((e.target as HTMLInputElement).value))"
        class="flex-1 accent-popgen-accent"
      />
      <span class="text-xs text-popgen-muted w-10 text-right">{{ state.status.speed.toFixed(1) }}x</span>
    </div>

    <div class="text-xs text-popgen-muted border-t border-slate-700/50 pt-2">
      Agents: {{ state.status.agent_count }}
    </div>
  </div>
</template>
