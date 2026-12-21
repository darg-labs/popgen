import { App } from './app';

async function main() {
  try {
    const app = new App();
    await app.init();
    console.log('PopGen UI initialized');
  } catch (error) {
    console.error('Failed to initialize app:', error);

    const loading = document.getElementById('loading');
    if (loading) {
      loading.innerHTML = `
        <div style="text-align: center;">
          <div style="color: #e94560; margin-bottom: 16px;">Connection Failed</div>
          <div style="color: #888; font-size: 14px;">
            Could not connect to simulation server.<br>
            Make sure the server is running on port 8080.
          </div>
          <button onclick="location.reload()" style="margin-top: 16px; padding: 8px 16px; background: #e94560; color: white; border: none; border-radius: 4px; cursor: pointer;">
            Retry
          </button>
        </div>
      `;
    }
  }
}

main();
