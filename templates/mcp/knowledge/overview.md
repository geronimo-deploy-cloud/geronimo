---
type: workload-overview
title: "{{name}}"
description: "FastMCP Streamable HTTP server exposing /healthz and /mcp."
tags:
  - mcp
  - tools
  - streamable-http
---

# {{name}}

## Inputs

- `POST /mcp`: MCP Streamable HTTP JSON-RPC requests (`initialize`, `tools/list`, `tools/call`).
- Tool `echo(message: str)`: accepts a string message to verify tool connectivity.

## Outputs

- `GET /healthz`: `200 {"status": "ok"}`.
- Tool `echo`: `{"server": "{{name}}", "message": "<message>"}`.

## Domain Assumptions

- Server runs as non-root UID/GID `1000` and listens on `$PORT` (default `8080`).
- Every tool must define typed arguments and a clear, non-empty docstring so MCP clients receive valid descriptions and schemas.
- Keep all credentials in environment variables declared under `secrets` in `geronimo.yaml`.
