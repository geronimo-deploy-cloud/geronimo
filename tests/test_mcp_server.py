"""Tests for the Geronimo Cloud FastMCP server and GDC client extensions."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import httpx
import pytest
from typer.testing import CliRunner

from geronimo.cli.main import app
from geronimo.gdc.client import MAX_CONTEXT_BYTES, GeronimoCloudClient
from geronimo.mcp_server import create_server

EXPECTED_TOOLS = {
    "cloud.list_workloads",
    "cloud.get_status",
    "cloud.tail_logs",
    "cloud.get_job_run",
    "cloud.list_knowledge",
    "cloud.read_knowledge",
    "cloud.deploy_preview",
    "cloud.deploy_prod",
    "cloud.trigger_batch",
    "cloud.rollback",
}


def _call_tool(server, name: str, arguments: dict | None = None) -> dict:
    result = asyncio.run(server.call_tool(name, arguments or {}))
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def _make_server(handler, *, api_key: str = "gdc_test_key"):
    transport = httpx.MockTransport(handler)
    return create_server(
        client_factory=lambda: GeronimoCloudClient(
            api_url="https://api.geronimo.test/v1",
            token=api_key,
            transport=transport,
        )
    )


def _parse_multipart_part_filename_and_bytes(body: bytes) -> tuple[dict[str, str], bytes]:
    """Extract form fields and the uploaded 'bundle' zip bytes from a multipart request."""
    # Parse via stdlib email parser? Simpler: match boundary from first line.
    first_line, _, _ = body.partition(b"\r\n")
    boundary = first_line
    fields: dict[str, str] = {}
    bundle_bytes = b""
    for part in body.split(boundary):
        if b"Content-Disposition:" not in part:
            continue
        header_blob, sep, payload = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        payload = payload.rstrip(b"\r\n")
        header_text = header_blob.decode("utf-8", errors="ignore")
        if 'name="bundle"' in header_text:
            bundle_bytes = payload
        else:
            for token in ("name", "version", "validation_hash"):
                if f'name="{token}"' in header_text:
                    fields[token] = payload.decode("utf-8")
    return fields, bundle_bytes


class TestServerRegistrationAndConfig:
    def test_exposes_exact_ten_tools(self) -> None:
        server = create_server()
        tools = asyncio.run(server.list_tools())
        assert {tool.name for tool in tools} == EXPECTED_TOOLS

    def test_mcp_json_registers_stdio_command(self) -> None:
        mcp_json_path = Path(__file__).resolve().parents[1] / ".mcp.json"
        assert mcp_json_path.is_file()
        config = json.loads(mcp_json_path.read_text(encoding="utf-8"))
        geronimo = config["mcpServers"]["geronimo"]
        assert geronimo["command"] == "uv"
        assert geronimo["args"] == ["run", "geronimo", "mcp"]

    def test_cli_mcp_runs_stdio_transport(self) -> None:
        runner = CliRunner()
        with patch("geronimo.mcp_server.server.mcp.run") as mock_run:
            result = runner.invoke(app, ["mcp"])
        assert result.exit_code == 0, result.output
        mock_run.assert_called_once_with(transport="stdio")


class TestAuthResolution:
    def test_unauthenticated_returns_structured_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("GERONIMO_API_KEY", raising=False)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        server = create_server()
        res = _call_tool(server, "cloud.list_workloads")
        assert res["error"] == "unauthenticated"
        assert res["status_code"] == 401
        assert "remediation" in res and res["remediation"]

    def test_env_api_key_precedes_credentials_file_and_uses_x_api_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        creds_dir = tmp_path / ".geronimo"
        creds_dir.mkdir()
        (creds_dir / "credentials").write_text(
            json.dumps({"token": "gdc_file_key"}), encoding="utf-8"
        )
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("GERONIMO_API_KEY", "gdc_env_key")

        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"workloads": [], "total": 0})

        client = GeronimoCloudClient(
            api_url="https://api.geronimo.test/v1",
            transport=httpx.MockTransport(handler),
        )
        client.list_workloads()

        assert len(seen) == 1
        assert seen[0].headers["X-API-Key"] == "gdc_env_key"
        assert "Authorization" not in seen[0].headers

    def test_credentials_file_jwt_uses_bearer_auth(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        creds_dir = tmp_path / ".geronimo"
        creds_dir.mkdir()
        (creds_dir / "credentials").write_text(
            json.dumps({"token": "eyJhbGciOiJIUzI1NiJ9.payload.sig"}),
            encoding="utf-8",
        )
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.delenv("GERONIMO_API_KEY", raising=False)

        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"workloads": [], "total": 0})

        client = GeronimoCloudClient(
            api_url="https://api.geronimo.test/v1",
            transport=httpx.MockTransport(handler),
        )
        client.list_workloads()

        assert len(seen) == 1
        assert seen[0].headers["Authorization"] == "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
        assert "X-API-Key" not in seen[0].headers

    def test_credentials_file_gdc_key_uses_x_api_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        creds_dir = tmp_path / ".geronimo"
        creds_dir.mkdir()
        (creds_dir / "credentials").write_text(
            json.dumps({"token": "gdc_file_key"}), encoding="utf-8"
        )
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.delenv("GERONIMO_API_KEY", raising=False)

        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"workloads": [], "total": 0})

        client = GeronimoCloudClient(
            api_url="https://api.geronimo.test/v1",
            transport=httpx.MockTransport(handler),
        )
        client.list_workloads()

        assert seen[0].headers["X-API-Key"] == "gdc_file_key"
        assert "Authorization" not in seen[0].headers


class TestReadTools:
    def test_list_workloads_and_limit_clamping(self) -> None:
        seen_limits: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/workloads"
            assert request.headers["X-API-Key"] == "gdc_test_key"
            seen_limits.append(request.url.params["limit"])
            return httpx.Response(
                200,
                json={
                    "workloads": [
                        {
                            "id": "wl-1",
                            "name": "price-api",
                            "type": "http",
                            "status": "running",
                            "revision": 3,
                            "url": "https://price-api.geronimo.app",
                        }
                    ],
                    "total": 1,
                },
            )

        server = _make_server(handler)
        res = _call_tool(server, "cloud.list_workloads", {"limit": 999})
        assert res["total"] == 1
        assert res["workloads"][0]["id"] == "wl-1"

        _call_tool(server, "cloud.list_workloads", {"limit": 0})
        assert seen_limits == ["50", "1"]

    def test_get_status(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/workloads/wl-1/status"
            return httpx.Response(
                200,
                json={
                    "id": "wl-1",
                    "ready": True,
                    "ready_replicas": 1,
                    "desired_replicas": 1,
                    "status": "running",
                    "events": [{"reason": "Started", "message": "Container started"}],
                    "error_message": None,
                },
            )

        server = _make_server(handler)
        res = _call_tool(server, "cloud.get_status", {"workload_id": "wl-1"})
        assert res["ready"] is True
        assert len(res["events"]) == 1

    def test_tail_logs_clamping_filtering_and_16k_truncation(self) -> None:
        seen_params: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/workloads/wl-1/logs"
            seen_params.append(dict(request.url.params))
            big_lines = [f"ERROR line-{i:04d} " + ("é" * 200) for i in range(100)]
            return httpx.Response(
                200,
                json={
                    "workload_id": "wl-1",
                    "lines": big_lines,
                    "truncated": False,
                    "total_bytes": 100,
                },
            )

        server = _make_server(handler)
        res = _call_tool(
            server,
            "cloud.tail_logs",
            {"workload_id": "wl-1", "lines": 500, "level": "ERROR", "since_seconds": 300},
        )
        assert seen_params[0] == {
            "lines": "100",
            "level": "ERROR",
            "since_seconds": "300",
        }
        assert res["truncated"] is True
        joined_bytes = len("\n".join(res["lines"]).encode("utf-8"))
        assert joined_bytes <= MAX_CONTEXT_BYTES
        assert res["total_bytes"] > MAX_CONTEXT_BYTES
        # Tail preservation: most recent line is retained.
        assert res["lines"][-1].startswith("ERROR line-0099 ")

        _call_tool(server, "cloud.tail_logs", {"workload_id": "wl-1", "lines": -5})
        assert seen_params[1] == {"lines": "1"}

    def test_get_job_run(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/batch-jobs/job-7/runs/run-9/summary"
            return httpx.Response(
                200,
                json={
                    "run_id": "run-9",
                    "phase": "SUCCEEDED",
                    "exit_code": 0,
                    "duration_seconds": 42.5,
                    "artifact_uri": "gs://bucket/out.parquet",
                    "stderr_tail": "",
                    "truncated": False,
                },
            )

        server = _make_server(handler)
        res = _call_tool(server, "cloud.get_job_run", {"job_id": "job-7", "run_id": "run-9"})
        assert res["run_id"] == "run-9"
        assert res["phase"] == "SUCCEEDED"

    def test_list_knowledge_filters_and_limit_clamp(self) -> None:
        seen_params: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/knowledge"
            seen_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "documents": [
                        {
                            "id": "doc-1",
                            "workload_id": "wl-1",
                            "path": "knowledge/overview.md",
                            "doc_type": "model-card",
                            "title": "Price Model",
                            "description": "Valuation model",
                            "tags": ["pricing"],
                            "size_bytes": 512,
                        }
                    ],
                    "total": 1,
                },
            )

        server = _make_server(handler)
        res = _call_tool(
            server,
            "cloud.list_knowledge",
            {
                "workload_id": "wl-1",
                "doc_type": "model-card",
                "tag": "pricing",
                "limit": 200,
            },
        )
        assert res["total"] == 1
        assert seen_params[0] == {
            "limit": "50",
            "workload_id": "wl-1",
            "doc_type": "model-card",
            "tag": "pricing",
        }

    def test_read_knowledge_truncates_at_16k(self) -> None:
        huge_content = "🚀" * 6000  # 24,000 UTF-8 bytes

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/knowledge/doc-1"
            return httpx.Response(
                200,
                json={
                    "id": "doc-1",
                    "path": "knowledge/overview.md",
                    "doc_type": "model-card",
                    "title": "Big Doc",
                    "description": "Huge",
                    "tags": [],
                    "content": huge_content,
                    "truncated": False,
                    "total_bytes": 100,
                },
            )

        server = _make_server(handler)
        res = _call_tool(server, "cloud.read_knowledge", {"document_id": "doc-1"})
        assert res["truncated"] is True
        assert len(res["content"].encode("utf-8")) <= MAX_CONTEXT_BYTES
        assert res["total_bytes"] == len(huge_content.encode("utf-8"))


class TestDeployPreviewRouting:
    def test_rejects_blank_validation_hash(self, tmp_path: Path) -> None:
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={})

        server = _make_server(handler)
        res = _call_tool(
            server,
            "cloud.deploy_preview",
            {"path": str(tmp_path), "validation_hash": "   ", "workload_id": "wl-1"},
        )
        assert res["error"] == "invalid_validation_hash"
        assert res["status_code"] == 422
        assert called is False

    def test_spa_routes_to_multipart_workloads_spa(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: spa\n"
            "name: comp-ui\n"
            "build_dir: dist\n",
            encoding="utf-8",
        )
        dist = tmp_path / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        (dist / "app.js").write_text("console.log('ok')", encoding="utf-8")
        (tmp_path / "secret.txt").write_text("do-not-ship", encoding="utf-8")

        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["path"] = request.url.path
            captured["content_type"] = request.headers.get("content-type", "")
            captured["fields"], captured["zip"] = _parse_multipart_part_filename_and_bytes(
                request.content
            )
            return httpx.Response(
                201,
                json={"id": "spa-1", "endpoint_url": "https://comp-ui-0-2-0.app.geronimo.dev"},
            )

        server = _make_server(handler)
        res = _call_tool(
            server,
            "cloud.deploy_preview",
            {
                "path": str(tmp_path),
                "validation_hash": "sha256:abc123",
                "version": "0.2.0",
            },
        )
        assert res["id"] == "spa-1"
        assert captured["method"] == "POST"
        assert captured["path"] == "/v1/workloads/spa"
        assert "multipart/form-data" in captured["content_type"]
        assert captured["fields"] == {
            "name": "comp-ui",
            "version": "0.2.0",
            "validation_hash": "sha256:abc123",
        }
        with zipfile.ZipFile(io.BytesIO(captured["zip"])) as zf:
            assert set(zf.namelist()) == {"index.html", "app.js"}

    @pytest.mark.parametrize(
        "workload_type,extra_yaml",
        [
            ("http", ""),
            ("mcp", ""),
            ("batch", "entrypoint: python -m src.job\n"),
        ],
    )
    def test_container_workloads_route_to_deploy_preview(
        self, tmp_path: Path, workload_type: str, extra_yaml: str
    ) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            f'schema_version: "2"\ntype: {workload_type}\nname: my-svc\n{extra_yaml}',
            encoding="utf-8",
        )
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
        (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (tmp_path / ".venv").mkdir()
        (tmp_path / ".venv" / "ignored.py").write_text("x\n", encoding="utf-8")

        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["path"] = request.url.path
            captured["fields"], captured["zip"] = _parse_multipart_part_filename_and_bytes(
                request.content
            )
            return httpx.Response(200, json={"id": "wl-42", "revision": 2})

        server = _make_server(handler)
        res = _call_tool(
            server,
            "cloud.deploy_preview",
            {
                "path": str(tmp_path),
                "workload_id": "wl-42",
                "validation_hash": "sha256:def456",
            },
        )
        assert res["revision"] == 2
        assert captured["method"] == "POST"
        assert captured["path"] == "/v1/workloads/wl-42/deploy-preview"
        assert captured["fields"] == {"validation_hash": "sha256:def456"}
        with zipfile.ZipFile(io.BytesIO(captured["zip"])) as zf:
            names = set(zf.namelist())
        assert "geronimo.yaml" in names
        assert "src/main.py" in names
        assert ".env" not in names
        assert not any(n.startswith(".venv/") for n in names)

    def test_container_deploy_preview_requires_workload_id(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: http\nname: my-svc\n', encoding="utf-8"
        )
        server = _make_server(lambda r: httpx.Response(200, json={}))
        res = _call_tool(
            server,
            "cloud.deploy_preview",
            {"path": str(tmp_path), "validation_hash": "sha256:ok"},
        )
        assert res["error"] == "validation_error"
        assert res["status_code"] == 422
        assert "workload_id" in res["detail"]

    def test_spa_deploy_preview_missing_build_dir(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: spa\nname: my-spa\nbuild_dir: dist\n',
            encoding="utf-8",
        )
        server = _make_server(lambda r: httpx.Response(200, json={}))
        res = _call_tool(
            server,
            "cloud.deploy_preview",
            {"path": str(tmp_path), "validation_hash": "sha256:ok"},
        )
        assert res["error"] == "validation_error"
        assert res["status_code"] == 422
        assert "build_dir" in res["detail"]


class TestHitlGatedMutationsAndErrors:
    def test_deploy_prod_202_then_approved(self) -> None:
        seen_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v1/workloads/wl-1/deploy-prod"
            body = json.loads(request.content)
            seen_bodies.append(body)
            if "approval_id" not in body:
                return httpx.Response(
                    202,
                    json={
                        "id": "appr-1",
                        "status": "pending",
                        "diff_summary": {
                            "current_image": "img:v1",
                            "target_image": "img:v2",
                            "current_resources": {"cpu": "500m"},
                            "target_resources": {"cpu": "1000m"},
                            "env_keys_added": ["NEW_FLAG"],
                            "env_keys_removed": [],
                        },
                        "estimated_cost_usd": 12.5,
                        "expires_at": "2027-01-01T12:00:00Z",
                    },
                )
            return httpx.Response(200, json={"id": "wl-1", "status": "running", "revision": 4})

        server = _make_server(handler)
        pending = _call_tool(server, "cloud.deploy_prod", {"workload_id": "wl-1"})
        assert pending["status_code"] == 202
        assert pending["approval_required"] is True
        assert pending["id"] == "appr-1"
        assert pending["diff_summary"]["target_image"] == "img:v2"
        assert pending["estimated_cost_usd"] == 12.5
        assert pending["expires_at"] == "2027-01-01T12:00:00Z"

        executed = _call_tool(
            server,
            "cloud.deploy_prod",
            {"workload_id": "wl-1", "approval_id": "appr-1"},
        )
        assert executed == {"id": "wl-1", "status": "running", "revision": 4}
        assert seen_bodies == [{}, {"approval_id": "appr-1"}]

    def test_trigger_batch_202_then_approved(self) -> None:
        seen_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v1/batch-jobs/job-1/runs"
            body = json.loads(request.content)
            seen_bodies.append(body)
            if "approval_id" not in body:
                return httpx.Response(
                    202,
                    json={
                        "id": "appr-batch",
                        "status": "pending",
                        "diff_summary": {"gpu": "T4"},
                        "estimated_cost_usd": 18.0,
                        "expires_at": "2027-01-01T12:30:00Z",
                    },
                )
            return httpx.Response(201, json={"run_id": "run-5", "phase": "RUNNING"})

        server = _make_server(handler)
        pending = _call_tool(
            server,
            "cloud.trigger_batch",
            {"job_id": "job-1", "parameters": {"date": "2027-01-01"}},
        )
        assert pending["status_code"] == 202
        assert pending["id"] == "appr-batch"

        executed = _call_tool(
            server,
            "cloud.trigger_batch",
            {
                "job_id": "job-1",
                "parameters": {"date": "2027-01-01"},
                "approval_id": "appr-batch",
            },
        )
        assert executed == {"run_id": "run-5", "phase": "RUNNING"}
        assert seen_bodies == [
            {"parameters": {"date": "2027-01-01"}},
            {"parameters": {"date": "2027-01-01"}, "approval_id": "appr-batch"},
        ]

    def test_rollback_202_then_approved(self) -> None:
        seen_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v1/workloads/wl-1/rollback"
            body = json.loads(request.content)
            seen_bodies.append(body)
            if "approval_id" not in body:
                return httpx.Response(
                    202,
                    json={
                        "id": "appr-rb",
                        "status": "pending",
                        "diff_summary": {"current_image": "img:v3", "target_image": "img:v2"},
                        "estimated_cost_usd": None,
                        "expires_at": "2027-01-01T12:30:00Z",
                    },
                )
            return httpx.Response(200, json={"id": "wl-1", "revision": 5, "restored_from": 2})

        server = _make_server(handler)
        pending = _call_tool(
            server,
            "cloud.rollback",
            {"workload_id": "wl-1", "target_revision": 2},
        )
        assert pending["status_code"] == 202
        assert pending["id"] == "appr-rb"

        executed = _call_tool(
            server,
            "cloud.rollback",
            {"workload_id": "wl-1", "target_revision": 2, "approval_id": "appr-rb"},
        )
        assert executed == {"id": "wl-1", "revision": 5, "restored_from": 2}
        assert seen_bodies == [
            {"target_revision": 2},
            {"target_revision": 2, "approval_id": "appr-rb"},
        ]

    @pytest.mark.parametrize(
        "status_code,detail",
        [
            (404, "Workload not found"),
            (409, "Approval already consumed"),
            (422, "Invalid validation_hash"),
            (503, "R2 not configured"),
        ],
    )
    def test_http_status_errors_converted_to_json(
        self, status_code: int, detail: str
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, json={"detail": detail})

        server = _make_server(handler)
        res = _call_tool(server, "cloud.get_status", {"workload_id": "missing"})
        assert res["error"] == "http_error"
        assert res["status_code"] == status_code
        assert res["detail"] == detail
        assert isinstance(res["remediation"], str) and res["remediation"]
