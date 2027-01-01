---
type: workload-overview
title: "{{name}}"
description: "Scheduled batch job supporting --dry-run with structured JSON logs."
tags:
  - batch
  - pipeline
  - scheduled
---

# {{name}}

## Inputs

- CLI flag `--dry-run`: runs without external side effects for local verification.
- Runtime configuration and credentials should be supplied via environment variables declared in `geronimo.yaml` (`env` / `secrets`).

## Outputs

- Structured JSON log lines written to `stdout` containing `timestamp`, `level`, `event`, `job`, `dry_run`, and `status`.
- Process exits `0` on success and non-zero on failure.

## Domain Assumptions

- Executed and scheduled by Geronimo Deploy Cloud on Flyte (`/v1/batch-jobs`) using `mode="container"` (`ContainerTask`, `inputs={}`/`outputs={}`, supported via `geronimo-deploy-cloud#136`), keeping this workload as a plain containerized Python CLI without `flytekit` dependency bloat.
- Opt in to `mode="flytekit"` (`flytekit>=1.16.0,<1.17.0`, `workflow_name`, `workflow_module`) when you need parameterized multi-stage DAGs, task-level caching, `StructuredDataset`/`FlyteFile` lineage, or `launch_backfill`.
- Custom `config.env` vars are not auto-injected into `ContainerTask` pods today; configure non-secret defaults in the `Dockerfile` or mount secrets via Flyte PodTemplate.
- Container runs as non-root UID/GID `1000`.
- Do not hardcode machine-local filesystem paths; use environment variables or object storage URIs.
- Default schedule is daily at 02:00 UTC (`0 2 * * *`).
