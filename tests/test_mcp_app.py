"""Integration tests for FastMCP mounting and lifespan in realtime FastAPI apps."""

from __future__ import annotations

import importlib
import json
import pickle
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("fastmcp")

from fastapi.testclient import TestClient

from geronimo.generators.project import ProjectGenerator
from geronimo.serving.auth.keys import APIKeyManager

MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def _parse_mcp_payload(response) -> dict:
    """Parse JSON or SSE data payload returned by Streamable HTTP MCP."""
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        for line in response.text.splitlines():
            if line.startswith("data: "):
                return json.loads(line[len("data: ") :])
        raise AssertionError(f"No SSE data line in response: {response.text!r}")
    return response.json()


def _unload_package(pkg_name: str) -> None:
    """Remove a dynamically imported package and its submodules from sys.modules."""
    for mod_name in list(sys.modules):
        if mod_name == pkg_name or mod_name.startswith(f"{pkg_name}."):
            del sys.modules[mod_name]


def _assert_mcp_flow(
    client: TestClient,
    extra_headers: dict[str, str] | None = None,
    expected_model_info: str = "",
    predict_features: dict[str, float] | None = None,
    expected_predict_substring: str = "",
) -> None:
    """Exercise initialize -> tools/list -> tools/call (predict, get_model_info) at POST /mcp."""
    headers = {**MCP_HEADERS, **(extra_headers or {})}

    init_resp = client.post(
        "/mcp",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0.0"},
            },
        },
    )
    assert init_resp.status_code == 200, (
        f"Expected 200 OK on POST /mcp initialize, got {init_resp.status_code}: {init_resp.text}"
    )
    init_payload = _parse_mcp_payload(init_resp)
    assert "result" in init_payload
    assert "serverInfo" in init_payload["result"]

    session_id = init_resp.headers.get("mcp-session-id")
    session_headers = dict(headers)
    if session_id:
        session_headers["mcp-session-id"] = session_id

    notif_resp = client.post(
        "/mcp",
        headers=session_headers,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif_resp.status_code in (200, 202, 204)

    list_resp = client.post(
        "/mcp",
        headers=session_headers,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert list_resp.status_code == 200
    list_payload = _parse_mcp_payload(list_resp)
    tool_names = {tool["name"] for tool in list_payload["result"]["tools"]}
    assert {"predict", "get_model_info"}.issubset(tool_names)

    info_resp = client.post(
        "/mcp",
        headers=session_headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_model_info", "arguments": {}},
        },
    )
    assert info_resp.status_code == 200
    info_payload = _parse_mcp_payload(info_resp)
    assert info_payload["result"]["isError"] is False
    info_text = info_payload["result"]["content"][0]["text"]
    assert expected_model_info in info_text

    pred_resp = client.post(
        "/mcp",
        headers=session_headers,
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "predict",
                "arguments": {"features": predict_features or {"sepal_length": 5.1}},
            },
        },
    )
    assert pred_resp.status_code == 200
    pred_payload = _parse_mcp_payload(pred_resp)
    assert pred_payload["result"]["isError"] is False
    pred_text = pred_payload["result"]["content"][0]["text"]
    assert expected_predict_substring in pred_text

    # Trailing-slash mount path should also work without errors
    slash_resp = client.post(
        "/mcp/",
        headers=session_headers,
        json={"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}},
    )
    assert slash_resp.status_code == 200


class TestMountedMCPApp:
    """Verify /mcp Streamable HTTP handling on iris-realtime and generated projects."""

    def test_iris_realtime_mcp_endpoint(self, tmp_path: Path, monkeypatch):
        """POST /mcp handles initialize, tools/list, and tools/call directly on iris-realtime."""
        example_dir = Path(__file__).resolve().parents[1] / "examples" / "iris-realtime"
        example_src = example_dir / "src"

        _unload_package("iris_realtime")
        monkeypatch.syspath_prepend(str(example_src))
        monkeypatch.chdir(example_dir)

        from iris_realtime.sdk.model import IrisRealtimeModel

        model = IrisRealtimeModel()
        model.train()

        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()
        with open(artifact_dir / "estimator", "wb") as f:
            pickle.dump(model.estimator, f)
        with open(artifact_dir / "features", "wb") as f:
            pickle.dump(model.features, f)

        monkeypatch.setenv("ARTIFACT_BACKEND", "local")
        monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(artifact_dir))
        monkeypatch.delenv("GERONIMO_AUTH_ENABLED", raising=False)
        monkeypatch.setattr(
            "geronimo.config.user_config.USER_CONFIG_FILE",
            tmp_path / "nonexistent_user_config.yaml",
        )

        try:
            importlib.invalidate_caches()
            app_module = importlib.import_module("iris_realtime.app")

            with TestClient(app_module.app, follow_redirects=False) as client:
                health_resp = client.get("/health")
                assert health_resp.status_code == 200
                assert health_resp.json()["mcp_enabled"] is True

                _assert_mcp_flow(
                    client,
                    expected_model_info="Model: iris-realtime v1.0.0",
                    predict_features={
                        "sepal_length": 5.1,
                        "sepal_width": 3.5,
                        "petal_length": 1.4,
                        "petal_width": 0.2,
                    },
                    expected_predict_substring="'result': 0",
                )
        finally:
            _unload_package("iris_realtime")

    def test_generated_project_mcp_endpoint_with_auth(self, temp_dir: Path, monkeypatch):
        """POST /mcp on generated realtime app handles MCP calls and enforces auth without 307."""
        generator = ProjectGenerator(
            project_name="demo-mcp",
            framework="sklearn",
            output_dir=str(temp_dir),
            template="realtime",
        )
        project_dir = generator.generate()

        manager = APIKeyManager(str(project_dir / ".geronimo" / "keys.json"))
        raw_key, _ = manager.create_key("mcp-test-key", scopes=["predict"])

        _unload_package("demo_mcp")
        monkeypatch.syspath_prepend(str(project_dir / "src"))
        monkeypatch.chdir(project_dir)
        monkeypatch.setenv("GERONIMO_AUTH_ENABLED", "true")

        try:
            importlib.invalidate_caches()
            app_module = importlib.import_module("demo_mcp.app")

            with TestClient(app_module.app, follow_redirects=False) as client:
                # Unauthenticated POST /mcp must return 401, never 307
                unauth_resp = client.post(
                    "/mcp",
                    headers=MCP_HEADERS,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                )
                assert unauth_resp.status_code == 401

                _assert_mcp_flow(
                    client,
                    extra_headers={"X-API-Key": raw_key},
                    expected_model_info="Model not loaded (demo mode)",
                    predict_features={"x": 2.5},
                    expected_predict_substring="demo_mode",
                )
        finally:
            _unload_package("demo_mcp")
