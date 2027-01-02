---
name: deploy-http-model
description: Scaffold, validate, deploy preview, smoke-test, and promote a containerized FastAPI HTTP inference service on Geronimo Cloud.
---

# Deploy HTTP Model

Use this skill to build and ship an `http` workload with `geronimo.yaml` v2.

## Checklist

1. **Scaffold the workload:**
   ```bash
   geronimo init http <name>
   ```
   Names must match `^[a-z][a-z0-9-]{0,61}[a-z0-9]$`.

2. **Configure `geronimo.yaml` (v2):**
   - Set `schema_version: "2"`, `type: http`, `port: 8080`, `health_path: /healthz`, `predict_path: /predict`, and `dockerfile: Dockerfile`.
   - Keep `resources` within limits: `cpu` `100m`–`4000m`, `memory` `128Mi`–`8192Mi`, `min_replicas`/`max_replicas` `1`–`3` (`min_replicas <= max_replicas`).
   - Declare credentials as uppercase env var names under `secrets:` — never plaintext in `env:`.

3. **Implement standard FastAPI endpoints (`src/app.py`):**
   - Load model artifacts and initialize shared resources inside a FastAPI `lifespan` context manager.
   - Expose `GET /healthz` returning HTTP `200` (`{"status": "ok"}`).
   - Expose `POST /predict` with typed Pydantic request/response models so malformed payloads return HTTP `422` (not `500` or `200`).
   - Keep FastAPI's default `GET /openapi.json` OpenAPI 3.x document enabled.
   - Run locally with `geronimo dev -p <dir>` and verify unit tests with `uv run pytest`.

4. **Verify container hygiene (`Dockerfile` and `.dockerignore`):**
   - Pin every `FROM` base image to an explicit version tag or `@sha256:` digest (never `:latest` or untagged).
   - Run the final stage as non-root `USER 1000:1000` and listen on `0.0.0.0:${PORT:-8080}`.
   - Include `.venv`, `.git`, and `.env` in `.dockerignore`.
   - Keep the built image size at or below `2048 MB`.

5. **Document the workload in OKF (`knowledge/overview.md`):**
   - Keep valid `---` YAML frontmatter with `type: workload-overview`.
   - Document inputs, outputs, `422` validation behavior, and domain assumptions; ensure all relative Markdown links resolve.
   - After deployment, query docs with `cloud.list_knowledge` and `cloud.read_knowledge`.

6. **Run static + runtime validation:**
   ```bash
   geronimo validate --runtime --format json -p <dir>
   ```
   The runtime probe starts the container as UID `1000:1000` on `port: 8080` and checks `GET /healthz`, `GET /openapi.json` (OpenAPI 3.x), and malformed `POST /predict` returning `422`. Fix every violation until `status` is `"passed"` and copy the emitted `validation_hash`.

7. **Ensure cloud auth:**
   Authenticate with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`.

8. **Deploy preview and smoke-test:**
   - Call `cloud.deploy_preview(validation_hash=<hash>, path=<dir>, workload_id=<id>)`.
   - Inspect readiness and logs with `cloud.get_status(workload_id=<id>)` and `cloud.tail_logs(workload_id=<id>, level="ERROR")`.
   - Smoke-test `GET /healthz` and a valid/invalid `POST /predict` against the preview URL.

9. **Promote to production (HITL):**
   - Call `cloud.deploy_prod(workload_id=<id>)`.
   - If the response returns HTTP `202` (`approval_required: true`), pause for human approval and re-invoke `cloud.deploy_prod(workload_id=<id>, approval_id=<approval_id>)` once approved.

## Inference Authentication (Opt-In)

GDC's `DeployerService` injects `GERONIMO_AUTH_ENABLED=true` and mounts `/app/.geronimo/keys.json` (company inference key hashes created via `POST /v1/inference-keys`) into every `http` pod, while leaving `/healthz` public.

The starter template (`templates/http/src/app.py`) does **not** mount `geronimo.serving.auth.middleware.AuthMiddleware` by default, so `/predict` accepts unauthenticated traffic unless you wire it up. Add `geronimo` to your workload dependencies, then opt in on `app` in `src/app.py`:

```python
import os

from geronimo.serving.auth.config import AuthConfig
from geronimo.serving.auth.middleware import AuthMiddleware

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

`AuthMiddleware` exempts `/healthz` (plus `/health`, `/ready`, `/docs`, `/openapi.json`, and `/metrics`) and validates `X-API-Key` or `Authorization: Bearer <key>` on all other routes. When `GERONIMO_AUTH_ENABLED` is unset (such as local `geronimo validate --runtime`), requests run without a keys file.
