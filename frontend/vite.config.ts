import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API has no /api prefix; the dev proxy strips it so the browser stays on one origin.
const proxy = {
  "/api": { target: process.env.API_URL ?? "http://localhost:8000", rewrite: (p: string) => p.replace(/^\/api/, "") },
};

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
  test: { environment: "node" },
});
