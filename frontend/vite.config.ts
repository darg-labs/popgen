import { defineConfig } from 'vite';

export default defineConfig({
  base: '/',
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    sourcemap: false,
    minify: true,
    rollupOptions: {
      output: {
        // Keep pixi.js in its own chunk (the function form is required by
        // Vite 8's bundler).
        manualChunks(id: string) {
          if (id.includes('/node_modules/pixi.js/')) return 'pixi';
        },
      },
    },
  },
  server: {
    proxy: {
      '/api': 'http://localhost:8080',
      '/ws': {
        target: 'ws://localhost:8080',
        ws: true,
      },
    },
  },
});
