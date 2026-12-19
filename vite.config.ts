import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
      // Serves @mediapipe/tasks-vision WASM assets outside /public so Vite never
      // rejects dynamic ES imports of vision_wasm_internal.js during dev.
      {
        name: 'serve-mediapipe-wasm',
        configureServer(server) {
          const wasmDir = path.resolve(
            __dirname,
            'node_modules/@mediapipe/tasks-vision/wasm'
          );
          server.middlewares.use('/mp-wasm', (req, res, next) => {
            const rawUrl = (req.url || '').split('?')[0];
            const fileName = path.basename(rawUrl);
            if (!fileName || !fileName.startsWith('vision_wasm_')) {
              next();
              return;
            }
            const fullPath = path.join(wasmDir, fileName);
            if (!fs.existsSync(fullPath)) {
              next();
              return;
            }
            if (fileName.endsWith('.wasm')) {
              res.setHeader('Content-Type', 'application/wasm');
            } else if (fileName.endsWith('.js')) {
              res.setHeader('Content-Type', 'text/javascript; charset=utf-8');
            }
            res.setHeader('Cache-Control', 'public, max-age=3600');
            fs.createReadStream(fullPath).pipe(res);
          });
        },
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const wasmSrc = path.resolve(
            __dirname,
            'node_modules/@mediapipe/tasks-vision/wasm'
          );
          const wasmDest = path.resolve(__dirname, 'dist/mp-wasm');
          if (!fs.existsSync(wasmSrc)) {
            return;
          }
          fs.mkdirSync(wasmDest, {recursive: true});
          for (const entry of fs.readdirSync(wasmSrc)) {
            if (entry.startsWith('vision_wasm_')) {
              fs.copyFileSync(
                path.join(wasmSrc, entry),
                path.join(wasmDest, entry)
              );
            }
          }
        },
      },
    ],
    // Pre-bundle pre-installed React hook libraries at boot so lazy discovery
    // with HMR disabled cannot split React across mismatched .vite/deps hashes.
    optimizeDeps: {
      include: ['react', 'react-dom', 'react-dom/client', 'lucide-react'],
    },
    resolve: {
      dedupe: ['react', 'react-dom'],
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
