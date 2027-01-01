---
type: workload-overview
title: "{{name}}"
description: "Static Vite single-page application deployed from dist/."
tags:
  - spa
  - frontend
  - vite
---

# {{name}}

## Inputs

- Build-time environment variable `VITE_API_URL`: base URL of the backing HTTP API (read via `import.meta.env.VITE_API_URL || ""`).

## Outputs

- Static assets compiled by `npm run build` into `dist/`, with `dist/index.html` as the entrypoint.

## Domain Assumptions

- Deployed as static files (e.g., Cloudflare R2); do not hardcode local loopback URLs in source or build output.
- Runtime API configuration must be injected via `VITE_API_URL` rather than checked into code.
