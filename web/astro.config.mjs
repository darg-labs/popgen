import { defineConfig } from 'astro/config';
import vue from '@astrojs/vue';

// https://astro.build/config
// Tailwind CSS 3 runs through PostCSS (postcss.config.mjs); src/styles/global.css
// holds the @tailwind directives and is imported by the base layout.
export default defineConfig({
  integrations: [
    vue(),
  ],
  output: 'static',
});
