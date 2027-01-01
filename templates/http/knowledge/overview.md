---
type: workload-overview
title: "{{name}}"
description: "HTTP inference service exposing /healthz and /predict."
tags:
  - http
  - inference
  - api
---

# {{name}}

## Inputs

- `POST /predict`: JSON object matching `PredictRequest`:
  - `features`: non-empty list of floats (`list[float]`).
- Malformed or missing fields return HTTP `422`.

## Outputs

- `GET /healthz`: `200 {"status": "ok"}`.
- `POST /predict`: `200 {"prediction": <float>, "model": "{{name}}"}`.

## Domain Assumptions

- Service runs as non-root UID/GID `1000` and listens on `$PORT` (default `8080`).
- Replace the placeholder mean-pooling calculation in `src/app.py` with model loading inside `lifespan` and inference inside `predict`.
- Keep all credentials in environment variables declared under `secrets` in `geronimo.yaml`.
