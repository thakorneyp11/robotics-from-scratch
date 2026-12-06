import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// web/ -> 01-duck-brain/ -> projects/ -> repo root (common/web/tokens.css, common/assets/fonts)
const repoRoot = fileURLToPath(new URL('../../../', import.meta.url))

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  // Bound to 127.0.0.1 only. `tailscale serve` proxies it to the owner's tailnet for remote review,
  // so the tailnet's *.ts.net name is an allowed Host header.
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    allowedHosts: ['.ts.net'],
    fs: { allow: [repoRoot] },
  },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, allowedHosts: ['.ts.net'] },
  // the lazy Spike chunk carries three.js + the emscripten glue (~680 kB); mujoco.wasm is a separate asset
  build: { chunkSizeWarningLimit: 800 },
  // the emscripten glue resolves mujoco.wasm via new URL(..., import.meta.url); pre-bundling breaks that
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    testTimeout: 60_000,
  },
})
