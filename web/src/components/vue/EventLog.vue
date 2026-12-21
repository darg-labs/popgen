<script setup lang="ts">
import { ref, watch, nextTick } from 'vue';
import { state } from '../../stores/simulation';

const logRef = ref<HTMLDivElement | null>(null);

watch(
  () => state.events.length,
  () => {
    nextTick(() => {
      if (logRef.value) {
        logRef.value.scrollTop = 0;
      }
    });
  }
);

function formatTime(ts: string) {
  const d = new Date(ts);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function kindColor(kind: string) {
  if (kind.includes('Death')) return 'text-red-400';
  if (kind.includes('Birth')) return 'text-green-400';
  if (kind.includes('Conversation')) return 'text-blue-400';
  if (kind.includes('Movement')) return 'text-yellow-400';
  return 'text-popgen-muted';
}
</script>

<template>
  <div class="bg-popgen-panel border border-slate-700/50 rounded-lg p-4 flex flex-col gap-3 h-64">
    <h3 class="text-sm font-semibold text-white">Event Log</h3>

    <div
      ref="logRef"
      class="flex-1 overflow-y-auto flex flex-col gap-2 pr-1"
    >
      <div
        v-for="event in state.events"
        :key="event.id"
        class="text-xs border-l-2 border-slate-700 pl-2 py-1"
      >
        <div class="flex items-center gap-2 mb-0.5">
          <span class="text-popgen-muted">{{ formatTime(event.timestamp) }}</span>
          <span :class="['font-medium', kindColor(event.kind)]">{{ event.kind }}</span>
        </div>
        <div class="text-popgen-text">{{ event.description }}</div>
        <div v-if="event.agents.length" class="text-popgen-muted mt-0.5">
          Agents: {{ event.agents.join(', ') }}
        </div>
      </div>

      <p v-if="!state.events.length" class="text-xs text-popgen-muted">
        Events will appear here.
      </p>
    </div>
  </div>
</template>
