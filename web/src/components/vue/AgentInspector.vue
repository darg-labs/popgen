<script setup lang="ts">
import { computed } from 'vue';
import { state } from '../../stores/simulation';
import { AGENT_STATES } from '../../types/simulation';

const agent = computed(() => state.selectedAgent);
</script>

<template>
  <div class="bg-popgen-panel border border-slate-700/50 rounded-lg p-4 flex flex-col gap-3">
    <h3 class="text-sm font-semibold text-white">Agent Inspector</h3>

    <div v-if="agent" class="flex flex-col gap-3 text-sm">
      <div class="flex items-center justify-between">
        <span class="font-medium text-popgen-text">{{ agent.name }}</span>
        <span class="text-xs px-2 py-0.5 rounded bg-slate-700 text-popgen-muted capitalize">
          {{ agent.state }}
        </span>
      </div>

      <div class="text-xs text-popgen-muted">
        Position: ({{ agent.x.toFixed(1) }}, {{ agent.y.toFixed(1) }})
      </div>

      <div v-if="agent.current_activity" class="text-xs text-popgen-highlight">
        {{ agent.current_activity }}
      </div>

      <div class="border-t border-slate-700/50 pt-2">
        <h4 class="text-xs font-semibold text-popgen-muted mb-1">Traits</h4>
        <div class="grid grid-cols-2 gap-x-3 gap-y-1">
          <div v-for="(value, key) in agent.traits" :key="key" class="flex items-center justify-between text-xs">
            <span class="text-popgen-muted capitalize">{{ key }}:</span>
            <span class="text-popgen-text">{{ (value * 100).toFixed(0) }}%</span>
          </div>
        </div>
      </div>

      <div class="border-t border-slate-700/50 pt-2">
        <h4 class="text-xs font-semibold text-popgen-muted mb-1">Needs</h4>
        <div class="flex flex-col gap-1">
          <div v-for="(value, key) in agent.needs" :key="key" class="flex items-center gap-2">
            <span class="text-xs text-popgen-muted w-20 capitalize">{{ key }}</span>
            <div class="flex-1 h-2 bg-slate-700 rounded-full overflow-hidden">
              <div
                class="h-full bg-popgen-accent rounded-full transition-all"
                :style="{ width: `${value * 100}%` }"
              />
            </div>
            <span class="text-xs text-popgen-text w-8 text-right">{{ (value * 100).toFixed(0) }}%</span>
          </div>
        </div>
      </div>

      <div class="border-t border-slate-700/50 pt-2">
        <h4 class="text-xs font-semibold text-popgen-muted mb-1">Emotion</h4>
        <div class="text-xs text-popgen-text">
          <div>Pleasure: {{ agent.emotion.pleasure.toFixed(2) }}</div>
          <div>Arousal: {{ agent.emotion.arousal.toFixed(2) }}</div>
          <div>Dominance: {{ agent.emotion.dominance.toFixed(2) }}</div>
          <div v-if="agent.emotion.description" class="text-popgen-highlight mt-1">
            {{ agent.emotion.description }}
          </div>
        </div>
      </div>

      <div class="border-t border-slate-700/50 pt-2 text-xs text-popgen-muted">
        <div>Relationships: {{ agent.relationships_count }}</div>
        <div>Memories: {{ agent.memories_count }}</div>
      </div>
    </div>

    <p v-else class="text-xs text-popgen-muted">Select an agent on the canvas to inspect.</p>
  </div>
</template>
