---
name: deploy-mcp-server
description: Scaffold, validate, deploy preview, and promote a containerized FastMCP Streamable HTTP server on Geronimo Cloud.
---

# Deploy MCP Server

Use this skill to build and ship an `mcp` workload speaking Streamable HTTP on `port: 8080`.

## Checklist

1. **Scaffold the workload:**
   ```bash
   geronimo init mcp <name>
   ```

2. **Configure `geronimo.yaml` (v2):**
   - Set `schema_version: "2"`, `type: mcp`, `port: 8080`, `health_path: /healthz`, `mcp_path: /mcp`, `transport: streamable-http`, and `dockerfile: Dockerfile`.
   - Keep `resources` within limits (`cpu` `100m`–`4000m`, `memory` `128Mi`–`8192Mi`, `min_replicas`/`max_replicas` `1`–`3`).
   - Declare credentials as uppercase env var names under `secrets:` — never plaintext in `env:`.

3. **Implement the FastMCP server (`src/server.py`):**
   - Expose `GET /healthz` returning HTTP `200` (`{"status": "ok"}`) via `@mcp.custom_route("/healthz", methods=["GET"])`.
   - Serve Streamable HTTP with `app = mcp.http_app(path="/mcp", transport="streamable-http")` listening on `0.0.0.0:${PORT:-8080}`.
   - Give every `@mcp.tool()` typed parameters (so `inputSchema` is a valid JSON Schema object) and a clear, non-empty docstring (used as `description`).
   - Verify locally with `geronimo dev -p <dir>` and `uv run pytest`.

4. **Verify container hygiene (`Dockerfile` and `.dockerignore`):**
   - Pin every `FROM` base image to an explicit version tag or `@sha256:` digest (never `:latest` or untagged).
   - Run the final stage as non-root `USER 1000:1000`.
   - Include `.venv`, `.git`, and `.env` in `.dockerignore`.
   - Keep the built image size at or below `2048 MB`.

5. **Document the workload in OKF (`knowledge/overview.md`):**
   - Keep valid `---` YAML frontmatter with `type: workload-overview`.
   - Document exposed tools, inputs/outputs, transport, and domain assumptions; ensure all relative links resolve.
   - After deployment, query docs with `cloud.list_knowledge` and `cloud.read_knowledge`.

6. **Run static + runtime validation:**
   ```bash
   geronimo validate --runtime --format json -p <dir>
   ```
   The runtime probe starts the container as UID `1000:1000` on `$PORT` (`8080`), checks `GET /healthz`, performs JSON-RPC `initialize` -> `tools/list` on `POST /mcp`, and verifies every tool has a non-empty `description` and object `inputSchema`. Fix violations until `status` is `"passed"` and copy the emitted `validation_hash`.

7. **Ensure cloud auth:**
   Authenticate with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`.

8. **Deploy preview and verify:**
   - Call `cloud.deploy_preview(validation_hash=<hash>, path=<dir>, workload_id=<id>)`.
   - Check readiness and logs via `cloud.get_status(workload_id=<id>)` and `cloud.tail_logs(workload_id=<id>, level="ERROR")`.

9. **Promote to production (HITL):**
   - Call `cloud.deploy_prod(workload_id=<id>)`.
   - If the response returns HTTP `202` (`approval_required: true`), pause for human approval and re-invoke `cloud.deploy_prod(workload_id=<id>, approval_id=<approval_id>)`.

## Inference Authentication (Opt-In)

GDC's `DeployerService` injects `GERONIMO_AUTH_ENABLED=true` and mounts `/app/.geronimo/keys.json` (company inference key hashes created via `POST /v1/inference-keys`) into every `mcp` pod, while leaving `/healthz` public.

The starter template (`templates/mcp/src/server.py`) does **not** mount `geronimo.serving.auth.middleware.AuthMiddleware` by default, so `/mcp` accepts unauthenticated traffic unless you wire it up. Add both `geronimo` and `fastapi` to your workload dependencies (`geronimo.serving.auth.middleware` imports `fastapi`), then opt in on the Starlette ASGI app returned by `mcp.http_app(...)` in `src/server.py`:

```python
import os

from geronimo.serving.auth.config import AuthConfig
from geronimo.serving.auth.middleware import AuthMiddleware

app = mcp.http_app(path="/mcp", transport="streamable-http")

if os.getenv("GERONIMO_AUTH_ENABLED", "").lower() == "true":
    app.add_middleware(
        AuthMiddleware,
        config=AuthConfig(
            enabled=True,
            method="api_key",
            keys_file="/app/.geronimo/keys.json",
        ),
    )
```

`AuthMiddleware` exempts `/healthz` (plus `/health`, `/ready`, `/docs`, `/openapi.json`, and `/metrics`) and validates `X-API-Key` or `Authorization: Bearer <key>` on `/mcp`. When `GERONIMO_AUTH_ENABLED` is unset (such as local `geronimo validate --runtime`), the MCP handshake probe runs without a keys file.
