---
name: deploy-batch-job
description: Scaffold, validate, deploy, trigger, and inspect a scheduled containerized Python batch job on Geronimo Cloud (Flyte /v1/batch-jobs).
---

# Deploy Batch Job

Use this skill to build and operate a `batch` workload executed via Flyte `/v1/batch-jobs`.

## Default vs. Opt-In `flytekit`

GDC `/v1/batch-jobs` supports two modes (`geronimo-deploy-cloud#136`, PR `#137`):

- **Default: `mode="container"` (plain containerized Python CLI)** — auto-inferred when `command` or `config["entrypoint"]` is provided (`string`, `list[str]`, or `{command, args}`). GDC wraps your container in a Flyte `ContainerTask` (`workflow_name` auto-derived as `geronimo.container.<slug>`), preserves your `Dockerfile` (non-root UID `1000:1000`, immutable base image), or generates a `uv`-based fallback — zero `flytekit` required.
- **Opt-in: `mode="flytekit"` (native `@task`/`@workflow`)** — uses `pyflyte register --copy none` and renders `Dockerfile.batch` (`flytekit>=1.16.0,<1.17.0`).

**Why not default to `flytekit`:**
- **Dependency & image bloat:** `flytekit==1.16.32` pulls **102 packages** (`adlfs`, `s3fs`, `gcsfs`, `aiobotocore`, `azure-*`, `docker`, gRPC, `protobuf==7.37.1`), risking dependency conflicts and pushing images toward the `2048 MB` cap.
- **DSL coupling & sharp edges:** Requires Flyte-specific abstractions (`@task`/`@workflow`, `StructuredDataset`, `FlyteFile`, `NamedTuple`, `LaunchPlan`) and can fail under dynamic `importlib` loading without `sys.modules` registration (`extract_task_module`).
- **Portability & validation speed:** A plain CLI runs identically under `docker run`, `geronimo validate --runtime`, and any orchestrator.

**Container mode caveats:**
- `ContainerTask` registers with `inputs={}` and `outputs={}` — `POST /v1/batch-jobs/{id}/runs` does not accept typed Flyte workflow inputs in `"container"` mode.
- Custom `config.env` vars are **not** automatically injected into `ContainerTask` pods today; provide non-secret defaults in the `Dockerfile` or mount secrets/config via Flyte PodTemplate.
- `resources` (`cpu`, `memory`, `gpu`, `ephemeral_storage`) are applied identically to `requests` and `limits` (Guaranteed QoS).

**When to opt in to `flytekit`:**
Pass `mode: "flytekit"`, `workflow_name`, and `workflow_module` when the job genuinely benefits from:
- Parameterized multi-stage fan-out/fan-in DAGs with independent per-task compute/GPU sizing
- Task-level caching/memoization across reruns
- Typed `StructuredDataset` (Parquet) / `FlyteFile` artifact lineage or `launch_backfill`

**Opt-in `flytekit` requirements (must match GDC):**
- Pin `flytekit>=1.16.0,<1.17.0` (verified `1.16.32` against `flyteorg/flyte-binary` `v1.16.8`) in the workload dependencies (GDC renders `Dockerfile.batch` automatically for `mode="flytekit"`).
- Place `@task`/`@workflow` definitions in a `.py` file or package under repo root or `src/` referenced by `workflow_module` (registered with `--copy none`, 120s timeout).
- Use immutable version/image tags (never `:latest`) and 5-field UTC cron schedules.
- Keep a `--dry-run` CLI entrypoint so `geronimo validate --runtime` still passes locally.

## Checklist

1. **Scaffold the workload:**
   ```bash
   geronimo init batch <name>
   ```

2. **Configure `geronimo.yaml` (v2):**
   - Set `schema_version: "2"`, `type: batch`, non-empty `entrypoint` (e.g., `python -m src.job`), 5-field cron `schedule` (e.g., `"0 2 * * *"`), `timeout_seconds` (`60`–`86400`), and `dockerfile: Dockerfile`.
   - Keep `resources` within limits (`cpu` `100m`–`4000m`, `memory` `128Mi`–`8192Mi`, `min_replicas`/`max_replicas` `1`–`3`).
   - Declare credentials as uppercase env var names under `secrets:` — never plaintext in `env:`.

3. **Implement the job entrypoint (`src/job.py`):**
   - Support `--dry-run` so it performs no external side effects and exits `0`.
   - Emit structured JSON log lines (via `json.dumps`) to `stdout` with fields such as `timestamp`, `level`, `event`, `job`, `dry_run`, and `status`.
   - Zero hardcoded local paths (`/Users/`, `/home/`, `C:\`) anywhere in workload Python files outside `tests/`; read paths and URIs from env vars or CLI arguments.
   - Verify locally with `geronimo dev -p <dir>` and `uv run pytest`.

4. **Verify container hygiene (`Dockerfile` and `.dockerignore`):**
   - Pin every `FROM` base image to an explicit version tag or `@sha256:` digest (never `:latest` or untagged).
   - Run the final stage as non-root `USER 1000:1000`.
   - Include `.venv`, `.git`, and `.env` in `.dockerignore`.
   - Keep the built image size at or below `2048 MB`.

5. **Document the workload in OKF (`knowledge/overview.md`):**
   - Keep valid `---` YAML frontmatter with `type: workload-overview`.
   - Document inputs, `--dry-run` behavior, JSON log outputs, schedule, and domain assumptions; ensure all relative links resolve.
   - After deployment, query docs with `cloud.list_knowledge` and `cloud.read_knowledge`.

6. **Run static + runtime validation:**
   ```bash
   geronimo validate --runtime --format json -p <dir>
   ```
   The runtime probe scans for hardcoded local paths, runs the container as UID `1000:1000` with `--dry-run` expecting exit code `0`, and warns if no structured JSON object log line is emitted. Fix every error until `status` is `"passed"` and copy the emitted `validation_hash`.

7. **Ensure cloud auth:**
   Authenticate with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`.

8. **Deploy preview:**
   - Call `cloud.deploy_preview(validation_hash=<hash>, path=<dir>, workload_id=<id>)`.
   - Confirm readiness with `cloud.get_status(workload_id=<id>)`.

9. **Trigger and monitor a run (Flyte `/v1/batch-jobs`):**
   - For default `mode="container"` jobs, GDC wraps `entrypoint` (`command`/`args`), `schedule`, `timeout_seconds`, and `resources` in a Flyte `ContainerTask` (`inputs={}`, `outputs={}`). For opt-in `mode="flytekit"` DAGs, GDC runs `pyflyte register --copy none` and registers a Flyte `LaunchPlan`.
   - Call `cloud.trigger_batch(job_id=<job_id>, parameters=<dict_or_none>)` (`POST /v1/batch-jobs/{job_id}/runs`). Note: omit `parameters` in `mode="container"`.
   - If the response returns HTTP `202` (`approval_required: true`), pause for human approval and re-invoke with `approval_id=<approval_id>`.
   - Inspect execution results with `cloud.get_job_run(job_id=<job_id>, run_id=<run_id>)` (`GET /v1/batch-jobs/{job_id}/runs/{run_id}/summary`) and bounded errors via `cloud.tail_logs(workload_id=<id>, level="ERROR")`.
   - When ready for scheduled production runs, promote via HITL `cloud.deploy_prod(workload_id=<id>)`.

## Live GDC Batch API Contracts

- **Artifact upload URLs:** `POST /v1/artifacts/upload-url` takes `project_name`, `version`, and `name` as **query parameters** (not a JSON request body).
- **Run summary schema:** `GET /v1/batch-jobs/{id}/runs/{run_id}/summary` returns `phase` (e.g., `SUCCEEDED`, `FAILED`) and `stderr_tail` — not `status`.
- **Local `k3d` dev:** Leave `FLYTE_RAW_DATA_BUCKET` unset (`""`) when running against local `k3d`.
