/// <reference types="vitest" />
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "/",
  plugins: [react()],
  build: {
    outDir: "dist",
    assetsDir: "assets",
    emptyOutDir: true,
  },
  server: {
    // The canonical registry lives in the backend package; allow the dev
    // server to read the repository root that contains it.
    fs: { allow: [".."] },
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/transcribe": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/formats": "http://127.0.0.1:8000",
    },
  },
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
  },
});
