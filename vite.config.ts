import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  // GitHub Pages serves this repo under /JudolGuard/; local dev stays at /.
  base: process.env.GITHUB_PAGES ? "/JudolGuard/" : "/",
  plugins: [react()],
  test: {
    environment: "node",
    include: ["tests/**/*.test.{ts,tsx}"],
  },
});
