"""Runtime contract probe for HTTP service workloads."""

from __future__ import annotations

import time

import httpx

from geronimo.contracts import HttpManifest
from geronimo.sensors.base import Violation

DEFAULT_HEALTH_TIMEOUT_SECONDS = 10.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_RUNTIME_TIMEOUT_SECONDS = 20.0
_MALFORMED_PAYLOAD = {"__geronimo_invalid__": True}


def _remaining(deadline: float) -> float:
    return max(0.1, deadline - time.monotonic())


def _poll_health(
    client: httpx.Client,
    base_url: str,
    health_path: str,
    deadline: float,
    health_timeout: float,
    poll_interval: float,
) -> Violation | None:
    """Poll ``GET <base_url><health_path>`` until HTTP 200, 404, or timeout."""
    url = f"{base_url}{health_path}"
    health_deadline = min(deadline, time.monotonic() + health_timeout)
    last_error: str | None = None

    while True:
        try:
            response = client.get(url, timeout=_remaining(health_deadline))
            if response.status_code == 200:
                return None
            if response.status_code == 404:
                return Violation(
                    code="HTTP_MISSING_HEALTHZ",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=(
                        f"Health endpoint GET {health_path} returned HTTP 404."
                    ),
                    remediation=(
                        f"Expose a GET {health_path} route that returns HTTP 200 "
                        "or update health_path in geronimo.yaml."
                    ),
                    example=(
                        f'@app.get("{health_path}")\n'
                        "async def healthz() -> dict[str, str]:\n"
                        '    return {"status": "ok"}'
                    ),
                )
            last_error = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)

        now = time.monotonic()
        if now >= health_deadline:
            detail = f" (last response: {last_error})" if last_error else ""
            return Violation(
                code="HTTP_HEALTHZ_TIMEOUT",
                severity="error",
                file="geronimo.yaml",
                line=None,
                message=(
                    f"Health endpoint GET {health_path} did not return HTTP 200 "
                    f"within {health_timeout:.0f}s{detail}."
                ),
                remediation=(
                    f"Ensure the container binds 0.0.0.0:$PORT and responds with "
                    f"HTTP 200 on GET {health_path} quickly after startup."
                ),
                example='CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8080"]',
            )
        time.sleep(min(poll_interval, max(0.0, health_deadline - now)))


def probe_http(
    base_url: str,
    manifest: HttpManifest,
    *,
    timeout_seconds: float = DEFAULT_RUNTIME_TIMEOUT_SECONDS,
    health_timeout: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> tuple[list[Violation], int]:
    """Probe a running HTTP container for health, OpenAPI 3.x, and 422 validation."""
    root_url = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_seconds
    violations: list[Violation] = []
    passed = 0

    with httpx.Client(timeout=_remaining(deadline)) as client:
        health_violation = _poll_health(
            client,
            root_url,
            manifest.health_path,
            deadline,
            health_timeout,
            poll_interval,
        )
        if health_violation is not None:
            return [health_violation], passed
        passed += 1

        # OpenAPI 3.x contract check
        openapi_url = f"{root_url}/openapi.json"
        try:
            openapi_resp = client.get(openapi_url, timeout=_remaining(deadline))
            data = openapi_resp.json()
            is_valid = (
                openapi_resp.status_code == 200
                and isinstance(data, dict)
                and isinstance(data.get("openapi"), str)
                and data["openapi"].startswith("3.")
            )
            if not is_valid:
                violations.append(
                    Violation(
                        code="HTTP_INVALID_OPENAPI",
                        severity="error",
                        file="geronimo.yaml",
                        line=None,
                        message=(
                            "GET /openapi.json did not return a valid OpenAPI 3.x "
                            f"document (HTTP {openapi_resp.status_code})."
                        ),
                        remediation=(
                            "Serve a valid OpenAPI 3.x JSON schema at GET /openapi.json "
                            "(enabled by default in FastAPI)."
                        ),
                        example='app = FastAPI(title="my-service")',
                    )
                )
            else:
                passed += 1
        except (httpx.HTTPError, ValueError) as exc:
            violations.append(
                Violation(
                    code="HTTP_INVALID_OPENAPI",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=f"Failed to fetch valid OpenAPI 3.x schema at /openapi.json: {exc}",
                    remediation=(
                        "Serve a valid OpenAPI 3.x JSON schema at GET /openapi.json "
                        "(enabled by default in FastAPI)."
                    ),
                    example='app = FastAPI(title="my-service")',
                )
            )

        # Malformed payload validation check (expect HTTP 422)
        predict_url = f"{root_url}{manifest.predict_path}"
        try:
            predict_resp = client.post(
                predict_url,
                json=_MALFORMED_PAYLOAD,
                timeout=_remaining(deadline),
            )
            if predict_resp.status_code == 422:
                passed += 1
            elif predict_resp.status_code == 404:
                violations.append(
                    Violation(
                        code="HTTP_PREDICT_NOT_FOUND",
                        severity="error",
                        file="geronimo.yaml",
                        line=None,
                        message=(
                            f"Predict endpoint POST {manifest.predict_path} "
                            "returned HTTP 404."
                        ),
                        remediation=(
                            f"Expose a POST {manifest.predict_path} route or update "
                            "predict_path in geronimo.yaml."
                        ),
                        example=(
                            f'@app.post("{manifest.predict_path}")\n'
                            "async def predict(payload: PredictRequest) -> PredictResponse:\n"
                            "    ..."
                        ),
                    )
                )
            else:
                violations.append(
                    Violation(
                        code="HTTP_MALFORMED_PAYLOAD_500",
                        severity="error",
                        file="geronimo.yaml",
                        line=None,
                        message=(
                            f"POST {manifest.predict_path} with malformed payload "
                            f"returned HTTP {predict_resp.status_code} instead of 422."
                        ),
                        remediation=(
                            "Validate request bodies with Pydantic (or equivalent) so "
                            "malformed payloads return HTTP 422 instead of crashing or succeeding."
                        ),
                        example=(
                            "class PredictRequest(BaseModel):\n"
                            "    features: list[float]"
                        ),
                    )
                )
        except httpx.HTTPError as exc:
            violations.append(
                Violation(
                    code="HTTP_MALFORMED_PAYLOAD_500",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=(
                        f"POST {manifest.predict_path} with malformed payload failed: {exc}"
                    ),
                    remediation=(
                        "Ensure POST requests with invalid payloads return HTTP 422 "
                        "without closing the connection or timing out."
                    ),
                    example=(
                        "class PredictRequest(BaseModel):\n"
                        "    features: list[float]"
                    ),
                )
            )

    return violations, passed
