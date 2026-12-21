<script setup lang="ts">
import { ref, onMounted, onUnmounted, watch } from 'vue';
import { Renderer } from '../../lib/renderer';
import { state, connect, updateViewport, selectAgent } from '../../stores/simulation';

const props = defineProps<{
  apiUrl: string;
}>();

const canvasContainer = ref<HTMLDivElement | null>(null);
let renderer: Renderer | null = null;
let animationFrameId: number | null = null;

function getWsUrl(): string {
  const url = new URL(props.apiUrl);
  const protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${url.host}/ws`;
}

onMounted(async () => {
  if (!canvasContainer.value) return;

  renderer = await Renderer.create({
    container: canvasContainer.value,
    onViewportChange: (bounds) => {
      if (animationFrameId !== null) return;
      animationFrameId = requestAnimationFrame(() => {
        animationFrameId = null;
        updateViewport(bounds);
      });
    },
    onAgentClick: (agentId) => {
      selectAgent(agentId);
    },
  });

  // Update renderer when agents change
  watch(
    () => state.agents,
    (agents) => {
      renderer?.updateAgents(agents);
    },
    { deep: true }
  );

  // Update selected agent highlight
  watch(
    () => state.selectedAgentId,
    (id) => {
      renderer?.setSelectedAgent(id);
    }
  );

  // Connect to WebSocket
  try {
    await connect(getWsUrl());
  } catch (err) {
    console.error('Failed to connect to simulation server:', err);
  }

  // Handle resize
  window.addEventListener('resize', onResize);
});

onUnmounted(() => {
  window.removeEventListener('resize', onResize);
  if (animationFrameId !== null) {
    cancelAnimationFrame(animationFrameId);
  }
  renderer?.destroy();
  renderer = null;
});

function onResize() {
  renderer?.resize();
}
</script>

<template>
  <div ref="canvasContainer" class="w-full h-full relative" />
</template>
