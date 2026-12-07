import { spawn } from 'node:child_process'
import { defineConfig } from 'vite'

// Dev-обёртка: Vite отдаёт интерфейс и проксирует API/WebSocket на Python-бэкенд,
// который поднимается вместе с dev-сервером. В продакшене бэкенд отдаёт index.html сам.
const BACKEND_PORT = process.env.COACH_BACKEND_PORT || '8765'

function pythonBackend() {
  let child = null
  return {
    name: 'meeting-coach-backend',
    configureServer(server) {
      child = spawn('python3', ['run.py', '--port', BACKEND_PORT, '--host', '127.0.0.1'], {
        stdio: 'inherit',
        env: process.env,
      })
      child.on('exit', (code) => {
        if (code && code !== 0) server.config.logger.error(`backend exited with ${code}`)
      })
      const stop = () => {
        if (child && !child.killed) child.kill('SIGTERM')
      }
      process.on('exit', stop)
      process.on('SIGINT', () => { stop(); process.exit(0) })
      process.on('SIGTERM', () => { stop(); process.exit(0) })
    },
  }
}

export default defineConfig({
  server: {
    host: true,
    port: 3000,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      '/api': { target: `http://127.0.0.1:${BACKEND_PORT}`, changeOrigin: true },
      '/healthz': { target: `http://127.0.0.1:${BACKEND_PORT}`, changeOrigin: true },
      '/ws': { target: `ws://127.0.0.1:${BACKEND_PORT}`, ws: true },
    },
  },
  plugins: [pythonBackend()],
})
