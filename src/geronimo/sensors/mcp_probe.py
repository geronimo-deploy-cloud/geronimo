"""Runtime contract probe for MCP server workloads."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from geronimo.contracts import McpManifest
from geronimo.sensors.base import Violation

DEFAULT_HEALTH_TIMEOUT_SECONDS = 10.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_RUNTIME_TIMEOUT_SECONDS = 20.0

_MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def _remaining(deadline: float) -> float:
    return max(0.1, deadline - time.monotonic())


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


def _handshake_violation(message: str, mcp_path: str) -> Violation:
    return Violation(
        code="MCP_HANDSHAKE_FAILED",
        severity="error",
        file="geronimo.yaml",
        line=None,
        message=message,
        remediation=(
            f"Ensure the MCP server responds with HTTP 200 on GET /healthz and "
            f"completes JSON-RPC initialize -> tools/list on POST {mcp_path}."
        ),
        example=f'app = mcp.http_app(path="{mcp_path}", transport="streamable-http")',
    )


def _poll_health(
    client: httpx.Client,
    base_url: str,
    health_path: str,
    mcp_path: str,
    deadline: float,
    health_timeout: float,
    poll_interval: float,
) -> Violation | None:
    """Poll ``GET <base_url><health_path>`` until HTTP 200 or timeout."""
    url = f"{base_url}{health_path}"
    health_deadline = min(deadline, time.monotonic() + health_timeout)
    last_error: str | None = None

    while True:
        try:
            response = client.get(url, timeout=_remaining(health_deadline))
            if response.status_code == 200:
                return None
            if response.status_code == 404:
                return _handshake_violation(
                    f"MCP health endpoint GET {health_path} returned HTTP 404.",
                    mcp_path,
                )
            last_error = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)

        now = time.monotonic()
        if now >= health_deadline:
            detail = f" (last response: {last_error})" if last_error else ""
            return _handshake_violation(
                f"MCP health endpoint GET {health_path} did not return HTTP 200 "
                f"within {health_timeout:.0f}s{detail}.",
                mcp_path,
            )
        time.sleep(min(poll_interval, max(0.0, health_deadline - now)))


def _post_jsonrpc(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    deadline: float,
) -> tuple[httpx.Response, dict[str, Any]]:
    response = client.post(
        url,
        json=payload,
        headers=headers,
        timeout=_remaining(deadline),
    )
    if response.status_code != 200:
        raise ValueError(f"returned HTTP {response.status_code}")
    data = _parse_mcp_response(response)
    if "error" in data:
        raise ValueError(f"returned JSON-RPC error: {data['error']}")
    if not isinstance(data.get("result"), dict):
        raise ValueError("response missing object 'result' field")
    return response, data


def probe_mcp(
    base_url: str,
    manifest: McpManifest,
    *,
    timeout_seconds: float = DEFAULT_RUNTIME_TIMEOUT_SECONDS,
    health_timeout: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> tuple[list[Violation], int]:
    """Probe a running MCP container for health, handshake, and tool metadata."""
    root_url = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_seconds
    violations: list[Violation] = []
    passed = 0

    with httpx.Client(timeout=_remaining(deadline)) as client:
        health_violation = _poll_health(
            client,
            root_url,
            manifest.health_path,
            manifest.mcp_path,
            deadline,
            health_timeout,
            poll_interval,
        )
        if health_violation is not None:
            return [health_violation], passed
        passed += 1

        mcp_url = f"{root_url}{manifest.mcp_path}"
        headers = dict(_MCP_HEADERS)
        try:
            init_resp, _ = _post_jsonrpc(
                client,
                mcp_url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {
                            "name": "geronimo-validate",
                            "version": "1.0.0",
                        },
                    },
                },
                headers,
                deadline,
            )
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            return (
                [
                    _handshake_violation(
                        f"MCP initialize on {manifest.mcp_path} failed: {exc}.",
                        manifest.mcp_path,
                    )
                ],
                passed,
            )

        session_id = init_resp.headers.get("mcp-session-id")
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        try:
            _, tools_data = _post_jsonrpc(
                client,
                mcp_url,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {},
                },
                headers,
                deadline,
            )
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            return (
                [
                    _handshake_violation(
                        f"MCP tools/list on {manifest.mcp_path} failed: {exc}.",
                        manifest.mcp_path,
                    )
                ],
                passed,
            )

        tools = tools_data["result"].get("tools")
        if not isinstance(tools, list):
            return (
                [
                    _handshake_violation(
                        f"MCP tools/list on {manifest.mcp_path} did not return a 'tools' list.",
                        manifest.mcp_path,
                    )
                ],
                passed,
            )
        passed += 1

    tool_violations: list[Violation] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            tool_violations.append(
                Violation(
                    code="MCP_TOOL_INVALID_SCHEMA",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=f"MCP tool entry at index {index} is not a JSON object.",
                    remediation="Ensure every tool returned by tools/list is an object with description and inputSchema.",
                    example='{"name": "echo", "description": "Echo input.", "inputSchema": {"type": "object"}}',
                )
            )
            continue

        tool_name = tool.get("name") or f"index {index}"
        description = tool.get("description")
        if not isinstance(description, str) or not description.strip():
            tool_violations.append(
                Violation(
                    code="MCP_TOOL_MISSING_DESCRIPTION",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=f"MCP tool '{tool_name}' is missing a non-empty description.",
                    remediation="Add a clear docstring or explicit description to every MCP tool.",
                    example='@mcp.tool()\ndef echo(message: str) -> str:\n    """Echo the supplied message."""\n    return message',
                )
            )

        input_schema = tool.get("inputSchema")
        if not isinstance(input_schema, dict):
            tool_violations.append(
                Violation(
                    code="MCP_TOOL_INVALID_SCHEMA",
                    severity="error",
                    file="geronimo.yaml",
                    line=None,
                    message=f"MCP tool '{tool_name}' has a missing or non-object inputSchema.",
                    remediation="Ensure every MCP tool declares typed parameters so inputSchema is a JSON Schema object.",
                    example='@mcp.tool()\ndef echo(message: str) -> str:\n    """Echo the supplied message."""\n    return message',
                )
            )

    if tool_violations:
        violations.extend(tool_violations)
    else:
        passed += 1

    return violations, passed
