/**
 * @fileoverview Vite 8 build configuration for the legacy Remixatron V3 Tauri
 * frontend.
 */

import {defineConfig} from 'vite';

export default defineConfig({
  root: 'src',
  // Prevent Vite from clearing Rust compiler diagnostics in the terminal.
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
  },
  envPrefix: ['VITE_', 'TAURI_'],
  build: {
    target: process.env.TAURI_PLATFORM === 'windows' ? 'chrome105' : 'safari13',
    // Use Vite 8's built-in Oxc minifier in release builds (esbuild is no
    // longer bundled with Vite 8).
    minify: !process.env.TAURI_DEBUG,
    sourcemap: Boolean(process.env.TAURI_DEBUG),
  },
});
