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

- Container runs as non-root UID/GID `1000`.
- Do not hardcode machine-local filesystem paths; use environment variables or object storage URIs.
- Default schedule is daily at 02:00 UTC (`0 2 * * *`).
