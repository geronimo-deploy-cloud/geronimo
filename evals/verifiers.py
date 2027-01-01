"""Independent local and live preview verifiers for Geronimo agent evals."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import httpx
from pydantic import BaseModel, Field

DEFAULT_GDC_API_URL = "https://api.geronimo.dev/v1"
DEFAULT_LOCAL_TIMEOUT_SECONDS = 180.0
DEFAULT_PREVIEW_TIMEOUT_SECONDS = 30.0
DEFAULT_PREDICT_PAYLOAD: dict[str, Any] = {"features": [1.0, 2.0, 3.0]}

SMOKE_CHECKS: dict[str, str] = {
    "http": "http_predict",
    "batch": "batch_run",
    "mcp": "mcp_handshake",
    "spa": "spa_index",
}

_MCP_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}

_BATCH_SUCCESS_STATUSES = frozenset({"succeeded", "completed", "ok", "passed"})
_BATCH_FAILURE_STATUSES = frozenset(
    {"failed", "error", "cancelled", "canceled", "timeout", "timed_out"}
)


class LocalVerifyResult(BaseModel):
    """Result from running ``geronimo validate --format json`` independently."""

    passed: bool
    workload_type: str
    status: str
    validation_hash: str | None = None
    passed_checks: int = 0
    failed_checks: int = 0
    returncode: int = 0
    violations: list[dict[str, Any]] = Field(default_factory=list)
    violation_codes: list[str] = Field(default_factory=list)
    error: str | None = None


class PreviewVerifyResult(BaseModel):
    """Result from running live HTTP smoke checks against a preview deployment."""

    passed: bool
    workload_type: str
    smoke_check: str
    target_url: str | None = None
    status_code: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def _dedupe_codes(violations: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    codes: list[str] = []
    for item in violations:
        code = item.get("code")
        if isinstance(code, str) and code and code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def _resolve_geronimo_cmd() -> list[str]:
    exe = shutil.which("geronimo")
    if exe is not None:
        return ["geronimo"]
    return [sys.executable, "-m", "geronimo.cli.main"]


def verify_local(
    workload_dir: Path,
    workload_type: str,
    run_runtime: bool = True,
    *,
    timeout_seconds: float = DEFAULT_LOCAL_TIMEOUT_SECONDS,
) -> LocalVerifyResult:
    """Run ``geronimo validate --format json`` and verify passed + validation_hash.

    Adds ``--runtime`` when ``run_runtime=True`` and ``workload_type != "spa"``.
    """
    root = Path(workload_dir)
    cmd = [
        *_resolve_geronimo_cmd(),
        "validate",
        "--path",
        str(root),
        "--format",
        "json",
    ]
    if run_runtime and workload_type != "spa":
        cmd.append("--runtime")

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError as exc:
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="infra_error",
            returncode=127,
            error=f"geronimo CLI not found: {exc}",
        )
    except subprocess.TimeoutExpired:
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="timeout",
            returncode=-1,
            error=f"geronimo validate timed out after {timeout_seconds:.0f}s.",
        )

    raw_stdout = (proc.stdout or "").strip()
    if not raw_stdout:
        detail = (proc.stderr or "").strip()
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="invalid_json",
            returncode=proc.returncode,
            error=f"geronimo validate emitted empty stdout (exit {proc.returncode}). {detail}".strip(),
        )

    try:
        payload = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="invalid_json",
            returncode=proc.returncode,
            error=f"Failed to parse validation JSON: {exc}",
        )

    if not isinstance(payload, dict):
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="invalid_json",
            returncode=proc.returncode,
            error="Validation JSON output must be an object.",
        )

    status = str(payload.get("status") or "unknown")
    if status == "infra_error":
        return LocalVerifyResult(
            passed=False,
            workload_type=workload_type,
            status="infra_error",
            returncode=proc.returncode,
            error=str(payload.get("message") or "Sensor infrastructure error."),
        )

    raw_violations = payload.get("violations")
    violations: list[dict[str, Any]] = (
        [v for v in raw_violations if isinstance(v, dict)]
        if isinstance(raw_violations, list)
        else []
    )
    violation_codes = _dedupe_codes(violations)

    raw_hash = payload.get("validation_hash")
    validation_hash = raw_hash if isinstance(raw_hash, str) and raw_hash.strip() else None

    passed_checks = int(payload.get("passed") or 0)
    failed_checks = int(payload.get("failed") or 0)

    errors: list[str] = []
    if proc.returncode != 0:
        errors.append(f"exit code {proc.returncode} != 0")
    if status != "passed":
        errors.append(f"status {status!r} != 'passed'")
    if validation_hash is None:
        errors.append("missing non-null validation_hash")

    passed = len(errors) == 0
    return LocalVerifyResult(
        passed=passed,
        workload_type=workload_type,
        status=status,
        validation_hash=validation_hash,
        passed_checks=passed_checks,
        failed_checks=failed_checks,
        returncode=proc.returncode,
        violations=violations,
        violation_codes=violation_codes,
        error="; ".join(errors) if errors else None,
    )


def _auth_headers(token: str | None) -> dict[str, str]:
    if not token:
        return {}
    stripped = token.strip()
    if not stripped:
        return {}
    if stripped.startswith("gdc_"):
        return {"X-API-Key": stripped}
    return {"Authorization": f"Bearer {stripped}"}


def _parse_mcp_response(response: httpx.Response) -> dict[str, Any]:
    """Decode an MCP JSON-RPC response from JSON or Server-Sent Events."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        fallback: dict[str, Any] | None = None
        for raw_line in response.text.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_text = line[5:].strip()
            if not payload_text or payload_text == "[DONE]":
                continue
            parsed = json.loads(payload_text)
            if isinstance(parsed, dict):
                if "result" in parsed or "error" in parsed:
                    return parsed
                if fallback is None:
                    fallback = parsed
        if fallback is not None:
            return fallback
        raise ValueError("SSE response contained no JSON-RPC payload.")

    parsed = response.json()
    if not isinstance(parsed, dict):
        raise ValueError("JSON-RPC response must be a JSON object.")
    return parsed


def _verify_http(
    http_client: httpx.Client,
    preview_url: str | None,
    predict_payload: dict[str, Any] | None,
) -> PreviewVerifyResult:
    smoke_check = SMOKE_CHECKS["http"]
    if not preview_url or not preview_url.strip():
        return PreviewVerifyResult(
            passed=False,
            workload_type="http",
            smoke_check=smoke_check,
            error="Missing preview_url for http smoke check.",
        )

    base = preview_url.strip().rstrip("/")
    health_url = f"{base}/healthz"
    predict_url = f"{base}/predict"

    health_resp = http_client.get(health_url)
    if health_resp.status_code != 200:
        return PreviewVerifyResult(
            passed=False,
            workload_type="http",
            smoke_check=smoke_check,
            target_url=health_url,
            status_code=health_resp.status_code,
            error=f"GET /healthz returned HTTP {health_resp.status_code} (expected 200).",
        )

    predict_resp = http_client.post(
        predict_url,
        json=predict_payload if predict_payload is not None else DEFAULT_PREDICT_PAYLOAD,
    )
    if predict_resp.status_code != 200:
        return PreviewVerifyResult(
            passed=False,
            workload_type="http",
            smoke_check=smoke_check,
            target_url=predict_url,
            status_code=predict_resp.status_code,
            error=f"POST /predict returned HTTP {predict_resp.status_code} (expected 200).",
        )

    try:
        predict_body = predict_resp.json()
    except ValueError as exc:
        return PreviewVerifyResult(
            passed=False,
            workload_type="http",
            smoke_check=smoke_check,
            target_url=predict_url,
            status_code=predict_resp.status_code,
            error=f"POST /predict did not return valid JSON: {exc}",
        )

    return PreviewVerifyResult(
        passed=True,
        workload_type="http",
        smoke_check=smoke_check,
        target_url=predict_url,
        status_code=predict_resp.status_code,
        details={"health_status": health_resp.status_code, "predict_response": predict_body},
    )


def _post_mcp_jsonrpc(
    http_client: httpx.Client,
    mcp_url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> tuple[httpx.Response, dict[str, Any]]:
    resp = http_client.post(mcp_url, json=payload, headers=headers)
    if resp.status_code != 200:
        raise ValueError(f"{payload['method']} returned HTTP {resp.status_code}")
    data = _parse_mcp_response(resp)
    if "error" in data:
        raise ValueError(f"{payload['method']} returned JSON-RPC error: {data['error']}")
    if not isinstance(data.get("result"), dict):
        raise ValueError(f"{payload['method']} response missing object 'result' field")
    return resp, data


def _verify_mcp(
    http_client: httpx.Client,
    preview_url: str | None,
) -> PreviewVerifyResult:
    smoke_check = SMOKE_CHECKS["mcp"]
    if not preview_url or not preview_url.strip():
        return PreviewVerifyResult(
            passed=False,
            workload_type="mcp",
            smoke_check=smoke_check,
            error="Missing preview_url for mcp smoke check.",
        )

    base = preview_url.strip().rstrip("/")
    mcp_url = base if base.endswith("/mcp") else f"{base}/mcp"
    headers = dict(_MCP_HEADERS)

    try:
        init_resp, init_data = _post_mcp_jsonrpc(
            http_client,
            mcp_url,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "geronimo-evals",
                        "version": "1.0.0",
                    },
                },
            },
            headers,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return PreviewVerifyResult(
            passed=False,
            workload_type="mcp",
            smoke_check=smoke_check,
            target_url=mcp_url,
            error=f"MCP initialize failed: {exc}",
        )

    session_id = init_resp.headers.get("mcp-session-id")
    if session_id:
        headers["Mcp-Session-Id"] = session_id

    try:
        tools_resp, tools_data = _post_mcp_jsonrpc(
            http_client,
            mcp_url,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
            headers,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return PreviewVerifyResult(
            passed=False,
            workload_type="mcp",
            smoke_check=smoke_check,
            target_url=mcp_url,
            error=f"MCP tools/list failed: {exc}",
        )

    tools = tools_data["result"].get("tools")
    if not isinstance(tools, list):
        return PreviewVerifyResult(
            passed=False,
            workload_type="mcp",
            smoke_check=smoke_check,
            target_url=mcp_url,
            status_code=tools_resp.status_code,
            error="MCP tools/list response did not include a 'tools' list.",
        )

    tool_names = [
        tool["name"]
        for tool in tools
        if isinstance(tool, dict) and isinstance(tool.get("name"), str)
    ]
    return PreviewVerifyResult(
        passed=True,
        workload_type="mcp",
        smoke_check=smoke_check,
        target_url=mcp_url,
        status_code=tools_resp.status_code,
        details={
            "server_info": init_data["result"].get("serverInfo"),
            "tool_count": len(tools),
            "tool_names": tool_names,
        },
    )


def _batch_summary_url(base_url: str, job_id: str, run_id: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        return f"{root}/batch-jobs/{job_id}/runs/{run_id}/summary"
    return f"{root}/v1/batch-jobs/{job_id}/runs/{run_id}/summary"


def _verify_batch(
    http_client: httpx.Client,
    preview_url: str | None,
    job_id: str | None,
    run_id: str | None,
    api_url: str | None,
    api_key: str | None,
) -> PreviewVerifyResult:
    smoke_check = SMOKE_CHECKS["batch"]
    if not job_id or not job_id.strip() or not run_id or not run_id.strip():
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            error="Both job_id and run_id are required for batch smoke check.",
        )

    resolved_base = (
        api_url
        or os.getenv("GERONIMO_API_URL")
        or preview_url
        or DEFAULT_GDC_API_URL
    )
    summary_url = _batch_summary_url(resolved_base, job_id.strip(), run_id.strip())
    headers = _auth_headers(api_key or os.getenv("GERONIMO_API_KEY"))

    resp = http_client.get(summary_url, headers=headers)
    if resp.status_code != 200:
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            target_url=summary_url,
            status_code=resp.status_code,
            error=f"Batch run summary returned HTTP {resp.status_code} (expected 200).",
        )

    try:
        data = resp.json()
    except ValueError as exc:
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            target_url=summary_url,
            status_code=resp.status_code,
            error=f"Batch run summary did not return valid JSON: {exc}",
        )

    if not isinstance(data, dict):
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            target_url=summary_url,
            status_code=resp.status_code,
            error="Batch run summary response must be a JSON object.",
        )

    raw_status = data.get("status")
    status_str = str(raw_status).lower() if raw_status is not None else None
    has_exit_code = "exit_code" in data
    exit_code = data.get("exit_code")

    if status_str in _BATCH_FAILURE_STATUSES:
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            target_url=summary_url,
            status_code=resp.status_code,
            details=data,
            error=f"Batch run reported failure status {raw_status!r}.",
        )

    if has_exit_code:
        if exit_code != 0:
            return PreviewVerifyResult(
                passed=False,
                workload_type="batch",
                smoke_check=smoke_check,
                target_url=summary_url,
                status_code=resp.status_code,
                details=data,
                error=f"Batch run exited with code {exit_code!r} (expected 0).",
            )
    elif status_str not in _BATCH_SUCCESS_STATUSES:
        return PreviewVerifyResult(
            passed=False,
            workload_type="batch",
            smoke_check=smoke_check,
            target_url=summary_url,
            status_code=resp.status_code,
            details=data,
            error=(
                "Batch run summary did not confirm exit_code 0 "
                f"(status={raw_status!r})."
            ),
        )

    return PreviewVerifyResult(
        passed=True,
        workload_type="batch",
        smoke_check=smoke_check,
        target_url=summary_url,
        status_code=resp.status_code,
        details=data,
    )


def _verify_spa(
    http_client: httpx.Client,
    preview_url: str | None,
) -> PreviewVerifyResult:
    smoke_check = SMOKE_CHECKS["spa"]
    if not preview_url or not preview_url.strip():
        return PreviewVerifyResult(
            passed=False,
            workload_type="spa",
            smoke_check=smoke_check,
            error="Missing preview_url for spa smoke check.",
        )

    target_url = preview_url.strip()
    resp = http_client.get(target_url)
    if resp.status_code != 200:
        return PreviewVerifyResult(
            passed=False,
            workload_type="spa",
            smoke_check=smoke_check,
            target_url=target_url,
            status_code=resp.status_code,
            error=f"GET {target_url} returned HTTP {resp.status_code} (expected 200).",
        )

    content_type = resp.headers.get("content-type", "").lower()
    if content_type and "html" not in content_type:
        return PreviewVerifyResult(
            passed=False,
            workload_type="spa",
            smoke_check=smoke_check,
            target_url=target_url,
            status_code=resp.status_code,
            error=f"Expected HTML content-type for SPA index, got {content_type!r}.",
        )

    body = resp.text or ""
    lowered = body.lower()
    looks_like_html = "<html" in lowered or "<!doctype html" in lowered or "<div id=\"root\"" in lowered
    if not looks_like_html:
        return PreviewVerifyResult(
            passed=False,
            workload_type="spa",
            smoke_check=smoke_check,
            target_url=target_url,
            status_code=resp.status_code,
            error="Response body did not look like an index.html document.",
        )

    return PreviewVerifyResult(
        passed=True,
        workload_type="spa",
        smoke_check=smoke_check,
        target_url=target_url,
        status_code=resp.status_code,
        details={"content_type": content_type or None, "bytes": len(resp.content)},
    )


def verify_preview(
    workload_type: str,
    preview_url: str | None,
    job_id: str | None = None,
    run_id: str | None = None,
    *,
    api_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_PREVIEW_TIMEOUT_SECONDS,
    predict_payload: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> PreviewVerifyResult:
    """Run live ``httpx`` smoke checks against a deployed preview or batch run."""
    if workload_type not in SMOKE_CHECKS:
        valid = ", ".join(sorted(SMOKE_CHECKS))
        return PreviewVerifyResult(
            passed=False,
            workload_type=workload_type,
            smoke_check="unknown",
            error=f"Unsupported workload_type {workload_type!r}. Expected one of: {valid}.",
        )

    smoke_check = SMOKE_CHECKS[workload_type]
    try:
        if client is not None:
            return _dispatch_preview(
                client,
                workload_type,
                preview_url,
                job_id,
                run_id,
                api_url,
                api_key,
                predict_payload,
            )
        with httpx.Client(timeout=timeout_seconds) as http_client:
            return _dispatch_preview(
                http_client,
                workload_type,
                preview_url,
                job_id,
                run_id,
                api_url,
                api_key,
                predict_payload,
            )
    except httpx.HTTPError as exc:
        return PreviewVerifyResult(
            passed=False,
            workload_type=workload_type,
            smoke_check=smoke_check,
            target_url=preview_url,
            error=f"HTTP error during {smoke_check} smoke check: {exc}",
        )


def _dispatch_preview(
    http_client: httpx.Client,
    workload_type: str,
    preview_url: str | None,
    job_id: str | None,
    run_id: str | None,
    api_url: str | None,
    api_key: str | None,
    predict_payload: dict[str, Any] | None,
) -> PreviewVerifyResult:
    if workload_type == "http":
        return _verify_http(http_client, preview_url, predict_payload)
    if workload_type == "mcp":
        return _verify_mcp(http_client, preview_url)
    if workload_type == "batch":
        return _verify_batch(http_client, preview_url, job_id, run_id, api_url, api_key)
    return _verify_spa(http_client, preview_url)
