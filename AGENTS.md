# AGENTS.md

Guide for AI agents working with Geronimo workloads, harness CLI sensors, and Geronimo Cloud MCP tools.

## Architecture

Geronimo scaffolds and validates four workload types using `geronimo.yaml` (`schema_version: "2"`) and Open Knowledge Format (OKF) docs under `knowledge/`:

| Type | Runtime / Output | Default Entry | Key Manifest Fields |
| --- | --- | --- | --- |
| `http` | FastAPI container (`port: 8080`, UID `1000`) | `GET /healthz`, `POST /predict` | `port`, `health_path`, `predict_path`, `dockerfile`, `resources` |
| `batch` | Python container (UID `1000`, Flyte `/v1/batch-jobs`; opt-in `flytekit>=1.16,<1.17`) | `entrypoint` + `--dry-run` | `entrypoint`, `schedule`, `timeout_seconds`, `dockerfile`, `resources` |
| `mcp` | FastMCP Streamable HTTP (`port: 8080`, UID `1000`) | `GET /healthz`, `POST /mcp` | `port`, `health_path`, `mcp_path`, `transport`, `dockerfile`, `resources` |
| `spa` | Static Vite bundle on Cloudflare R2 (`dist/`) | `dist/index.html` | `build_command`, `build_dir`, `api_url_env_var` (`VITE_API_URL`) |

Each workload includes `knowledge/overview.md` with `---` YAML frontmatter (required non-empty `type`) and valid relative Markdown links. Cloud-stored OKF docs are queried via `cloud.list_knowledge` and `cloud.read_knowledge`.

## Non-Negotiable Rules

1. **Standard idiomatic code only.** Write plain Python (FastAPI, FastMCP, stdlib/argparse) or TypeScript (Vite/React). Do not introduce custom DSLs or wrapper frameworks.
2. **Pass validation before every deploy.** Run `geronimo validate --runtime --format json` (or `geronimo validate --format json` for `spa`) and pass its `validation_hash` to `cloud.deploy_preview`.
3. **No hardcoded secrets or `localhost` URLs.** Declare secrets by uppercase env var name under `secrets:` in `geronimo.yaml` (never plaintext in `env:`). Authenticate to Geronimo Cloud with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`. Never bake `localhost`/`127.0.0.1` URLs into SPA output; bind `VITE_API_URL`.
4. **Bounded cloud debugging via MCP only.** Use `cloud.tail_logs`, `cloud.get_status`, `cloud.get_job_run`, `cloud.list_knowledge`, and `cloud.read_knowledge` instead of raw `kubectl`.

## Verification Loop

1. **Edit** workload source, `geronimo.yaml`, and `knowledge/overview.md`.
2. **Test** locally with `pytest` (Python) or `npm test` (SPA).
3. **Validate** with `geronimo validate --runtime --format json` (`--format json` for `spa`).
4. **Fix** any reported violation using its `code`, `file`, `line`, and `remediation`, then re-validate until `status` is `"passed"` and a `validation_hash` is emitted.
5. **Deploy preview** via `cloud.deploy_preview` and verify health/logs before HITL promotion via `cloud.deploy_prod`.

## CLI & MCP Quick Reference

```bash
geronimo init <http|batch|mcp|spa> <name>   # Scaffold a workload
geronimo dev -p <dir>                       # Run locally from geronimo.yaml
geronimo build --dry-run -p <dir>           # Local Docker or npm build check
geronimo validate --runtime --format json   # Static + Docker runtime sensors
geronimo auth login                         # Configure ~/.geronimo/credentials
geronimo mcp                                # Start FastMCP stdio server
```

Available MCP tools (registered in `.mcp.json` as `uv run geronimo mcp`):

- **Read / debug:** `cloud.list_workloads`, `cloud.get_status`, `cloud.tail_logs`, `cloud.get_job_run`, `cloud.list_knowledge`, `cloud.read_knowledge`
- **Deploy / mutate:** `cloud.deploy_preview`, `cloud.deploy_prod`, `cloud.trigger_batch`, `cloud.rollback`

`cloud.deploy_prod`, `cloud.trigger_batch`, and `cloud.rollback` return HTTP `202` with an `ApprovalRequest` when human-in-the-loop (HITL) approval is required.

## Agent Skills

Load the relevant skill before executing a workflow:

- `skills/deploy-http-model/SKILL.md` — Scaffold, validate, and deploy an HTTP inference service.
- `skills/deploy-batch-job/SKILL.md` — Scaffold, validate, deploy, and trigger a scheduled batch job.
- `skills/deploy-mcp-server/SKILL.md` — Scaffold, validate, and deploy a Streamable HTTP MCP server.
- `skills/deploy-model-spa/SKILL.md` — Scaffold, validate, and publish a static Vite SPA to Cloudflare R2.
- `skills/debug-deployment/SKILL.md` — Triage failing deployments with bounded MCP calls and HITL rollback.
