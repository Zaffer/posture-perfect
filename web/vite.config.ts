import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  resolve: {
    conditions: ["onnxruntime-web-use-extern-wasm"],
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  build: {
    outDir: "../dist",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
          mediapipe: ["@mediapipe/tasks-vision"],
          ort: ["onnxruntime-web/webgpu"],
        },
      },
    },
  },
  server: {
    port: 5173,
    host: true,
  },
});
