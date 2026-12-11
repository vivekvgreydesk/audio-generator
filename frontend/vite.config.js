import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 1212,
    strictPort: true,
    open: true,
    allowedHosts: ['vinic-mildred-unsociologically.ngrok-free.dev'],
    proxy: {
      '/api': 'http://127.0.0.1:2121',
    },
  },
  preview: {
    port: 1212,
    strictPort: true,
    open: true,
    allowedHosts: ['vinic-mildred-unsociologically.ngrok-free.dev'],
    proxy: {
      '/api': 'http://127.0.0.1:2121',
    },
  },
})
