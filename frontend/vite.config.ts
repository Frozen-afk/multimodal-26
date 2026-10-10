import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API has no /api prefix; the dev proxy strips it so the browser stays on one origin. The backend scopes the
// refresh cookie to Path=/auth, which the browser only sees as /api/auth: the proxy rewrites the cookie path to match.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        target: process.env.API_URL ?? "http://localhost:8000",
        rewrite: (p) => p.replace(/^\/api/, ""),
        cookiePathRewrite: { "/auth": "/api/auth" },
      },
    },
  },
  test: { environment: "node" },
});
