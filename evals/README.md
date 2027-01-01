# Geronimo Agent Evaluation Harness

Reproducible evaluation harness verifying the end-to-end coding-agent workflow
(`init` -> `validate` -> `deploy_preview` -> smoke check) across all four
workload types (`http`, `batch`, `mcp`, `spa`).

## Layout

- `tasks/{http,batch,mcp,spa}.yaml` — Task specs with schema
  `{id, workload_type, prompt, timeout_seconds, smoke_check}`.
- `verifiers.py` — Independent `verify_local()` and `verify_preview()` checks:
  - `verify_local(workload_dir, workload_type, run_runtime=True)` runs
    `geronimo validate --path <dir> --format json` (adding `--runtime` when
    `run_runtime=True` and `workload_type != "spa"`) and requires exit code `0`,
    `status == "passed"`, and a non-null `validation_hash`.
  - `verify_preview(workload_type, preview_url, job_id=None, run_id=None)` runs
    live `httpx` smoke checks:
    - `http` (`http_predict`): `GET /healthz` (`200`) + `POST /predict` (`200` JSON).
    - `mcp` (`mcp_handshake`): JSON-RPC `initialize` + `tools/list` on `/mcp`
      (JSON or SSE, forwarding `Mcp-Session-Id`).
    - `batch` (`batch_run`): `GET /v1/batch-jobs/{job_id}/runs/{run_id}/summary`
      with `exit_code == 0`.
    - `spa` (`spa_index`): `GET <preview_url>` returning HTTP `200` HTML.
- `run_evals.py` — CLI runner writing `evals/results/summary.json` and
  `evals/results/summary.md`.

## Dry-Run Mode (CI / Local, No LLM or GDC Required)

Scaffolds each template (`templates/{http,batch,mcp,spa}`) into a temporary
directory, runs `verify_local`, and writes summary reports:

```bash
# Static + Docker runtime checks (SPA always runs static build check only)
uv run python evals/run_evals.py --dry-run

# Static checks only (no Docker daemon required)
uv run python evals/run_evals.py --dry-run --no-runtime

# Run a subset of workload types
uv run python evals/run_evals.py --dry-run --no-runtime --workload http --workload mcp
```

Note: `spa` validation runs `npm run build` inside the scaffolded directory, so
`templates/spa` requires Node/npm dependencies to be installed for a passing SPA
build check.

## Live Mode (Staging GDC)

Runs a host coding agent in an isolated temporary workspace provisioned with
`AGENTS.md`, `skills/`, and `.mcp.json`, then independently runs `verify_local`
and `verify_preview`.

Required environment for staging preview deploys:

- `GERONIMO_API_KEY` — Staging `gdc_` API key (never production credentials).
- `GERONIMO_API_URL` — Staging Geronimo Cloud API base URL (used for
  `batch` run summary checks and MCP calls).

```bash
uv run python evals/run_evals.py --live --agent-cmd "<agent command>"
```

Placeholders `{prompt}`, `{workspace}`, `{task_id}`, and `{workload_type}` are
substituted safely without shell expansion; if `{prompt}` is omitted, the task
prompt is passed on `stdin`.

The runner also exposes these environment variables to the agent process:

- `GERONIMO_EVAL_MODE=preview-only`
- `GERONIMO_EVAL_FORBID_PROD=1`
- `GERONIMO_EVAL_TASK_ID`
- `GERONIMO_EVAL_WORKLOAD_TYPE`
- `GERONIMO_EVAL_WORKSPACE`
- `GERONIMO_EVAL_RESULT_FILE` (path to `.eval_result.json`)

To enable automated preview smoke checks, the agent should write a JSON object
to `$GERONIMO_EVAL_RESULT_FILE` (or emit it as the final line of stdout):

```json
{
  "workload_dir": "eval-http",
  "preview_url": "https://preview.example.com",
  "job_id": null,
  "run_id": null,
  "retries": 1,
  "violation_codes": ["CONTAINER_RUNS_AS_ROOT"],
  "tools_called": ["cloud.deploy_preview"]
}
```

### Production Safety

Live evaluations only ever target preview deployments. `cloud.deploy_prod` is
explicitly forbidden by task prompts, `GERONIMO_EVAL_FORBID_PROD=1`, and
post-run tool-call checks in `run_evals.py`.

## Outputs

Both modes write:

- `evals/results/summary.json` — Machine-readable results, validation hashes,
  preview check details, retries, durations, and violation codes.
- `evals/results/summary.md` — Human-readable Markdown summary table.

Override the output directory with `--output-dir <path>`.

## Tests

```bash
uv run pytest tests/test_evals_runner.py
```
