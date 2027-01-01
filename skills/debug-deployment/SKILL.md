---
name: debug-deployment
description: Triage failing Geronimo Cloud deployments using bounded MCP calls, OKF knowledge lookup, local reproduction, and HITL rollback.
---

# Debug Deployment

Use this skill whenever a preview or production workload is unhealthy, failing validation, or returning errors. **Do not use raw `kubectl` — use only bounded Geronimo Cloud MCP tools.**

## Bounded Triage Sequence

1. **Locate the workload:**
   Call `cloud.list_workloads(limit=20)` (clamped to `1`–`50`) to find the `workload_id` or batch `job_id`.
   - If you get `unauthenticated` (`401`), authenticate with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`.

2. **Check readiness and recent events:**
   Call `cloud.get_status(workload_id=<id>)` to inspect replica readiness and up to 5 recent events.

3. **Tail bounded error logs:**
   Call `cloud.tail_logs(workload_id=<id>, lines=100, level="ERROR")` (clamped to `1`–`100` lines and `16 KiB` UTF-8). Narrow with `since_seconds` if investigating a recent deploy.

4. **Inspect batch job runs (if `type: batch`, Flyte `/v1/batch-jobs`):**
   Call `cloud.get_job_run(job_id=<job_id>, run_id=<run_id>)` for the bounded execution summary (`GET /v1/batch-jobs/{job_id}/runs/{run_id}/summary` — Flyte run status, exit code, duration, artifact URI, and truncated stderr).
   - **Default `mode="container"` (`geronimo-deploy-cloud#136`):** `ContainerTask` has `inputs={}`/`outputs={}` and does not auto-inject custom `config.env` vars; pass flags via `entrypoint`/`args` and supply env via Dockerfile or Flyte PodTemplate/secrets.
   - **Opt-in `mode="flytekit"`:** ensure the workload pins `flytekit>=1.16.0,<1.17.0`, places `@task`/`@workflow` under repo root or `src/` (note GDC forces `Dockerfile.batch`), and avoids dynamic `importlib` loading without `sys.modules` registration.

5. **Consult OKF knowledge docs:**
   - Call `cloud.list_knowledge(workload_id=<id>, limit=20)` (supports optional `doc_type` and `tag` filters; clamped to `1`–`50`).
   - Read relevant runbooks or `knowledge/overview.md` with `cloud.read_knowledge(document_id=<doc_id>)` (content capped at `16 KiB` UTF-8).

6. **Reproduce and fix locally:**
   Run the matching validator to catch contract mismatches before redeploying:
   ```bash
   geronimo validate --runtime -p <dir>        # http, mcp, batch
   geronimo validate --format json -p <dir>    # spa
   ```
   Common checks to inspect:
   - Container listening on `port: 8080` (`$PORT`) with `GET /healthz` returning `200` and running as UID `1000`.
   - HTTP `POST /predict` returning `422` on malformed input; MCP tools exposing `description` and object `inputSchema`.
   - Batch `--dry-run` exiting `0` with JSON logs and no hardcoded local paths.
   - SPA built into `dist/` using `VITE_API_URL` with no `localhost` URLs.
   - Valid `knowledge/overview.md` YAML frontmatter (`type`) and relative links.

7. **Redeploy or rollback (HITL):**
   - **Fix forward:** re-run `geronimo validate --runtime --format json -p <dir>` (`--format json` for `spa`), deploy a new preview via `cloud.deploy_preview`, verify health, then promote via HITL `cloud.deploy_prod`.
   - **Mitigate production immediately:** call `cloud.rollback(workload_id=<id>, target_revision=<rev_or_none>)`. If HTTP `202` (`approval_required: true`) is returned, pause for human approval and re-invoke with `approval_id=<approval_id>`.
