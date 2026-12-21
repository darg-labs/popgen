import { SimulationConnection } from '../connection';
import type { SimStatus } from '../types';

export function setupControls(connection: SimulationConnection): void {
  const playBtn = document.getElementById('btn-play') as HTMLButtonElement;
  const pauseBtn = document.getElementById('btn-pause') as HTMLButtonElement;
  const stepBtn = document.getElementById('btn-step') as HTMLButtonElement;
  const speedSlider = document.getElementById('speed-slider') as HTMLInputElement;
  const speedValue = document.getElementById('speed-value') as HTMLSpanElement;

  playBtn.addEventListener('click', () => {
    connection.command({ cmd: 'resume' });
  });

  pauseBtn.addEventListener('click', () => {
    connection.command({ cmd: 'pause' });
  });

  stepBtn.addEventListener('click', () => {
    connection.command({ cmd: 'step' });
  });

  speedSlider.addEventListener('input', () => {
    const speed = parseFloat(speedSlider.value);
    speedValue.textContent = `${speed.toFixed(1)}x`;
  });

  speedSlider.addEventListener('change', () => {
    const speed = parseFloat(speedSlider.value);
    connection.command({ cmd: 'set_speed', speed });
  });
}

export function updateControlsUI(status: SimStatus): void {
  const playBtn = document.getElementById('btn-play') as HTMLButtonElement;
  const pauseBtn = document.getElementById('btn-pause') as HTMLButtonElement;
  const stepBtn = document.getElementById('btn-step') as HTMLButtonElement;

  const isRunning = status.status === 'running';
  const isPaused = status.status === 'paused';

  playBtn.classList.toggle('active', isRunning);
  pauseBtn.classList.toggle('active', isPaused);
  stepBtn.disabled = !isPaused;

  // Update status display
  const tickValue = document.getElementById('tick-value');
  const agentCount = document.getElementById('agent-count');
  const simStatus = document.getElementById('sim-status');

  if (tickValue) tickValue.textContent = status.tick.toString();
  if (agentCount) agentCount.textContent = status.agent_count.toString();
  if (simStatus) simStatus.textContent = status.status;
}
