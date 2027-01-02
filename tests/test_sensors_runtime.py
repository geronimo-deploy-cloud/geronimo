"""Tests for --runtime Docker container probes (http, mcp, batch) and CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from geronimo.cli.main import app
from geronimo.contracts import BatchManifest, HttpManifest, McpManifest
from geronimo.sensors import (
    MAX_IMAGE_SIZE_BYTES,
    SensorInfraError,
    build_ephemeral_image,
    check_image_size,
    compute_validation_hash,
    ensure_docker_available,
    probe_batch,
    probe_http,
    probe_mcp,
    run_container_context,
    run_validation,
)

from geronimo.sensors.docker_runtime import (
    DOCKER_UNAVAILABLE_MESSAGE,
    ensure_docker_available as runtime_ensure_docker_available,
    resolve_container_cli,
)

runner = CliRunner()


def _completed(
    args: list[str] | None = None,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=args or ["podman"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _write_http_workload(root: Path, dockerfile: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "geronimo.yaml").write_text(
        'schema_version: "2"\n'
        "type: http\n"
        "name: demo-http\n"
        "port: 8080\n"
        "health_path: /healthz\n"
        "predict_path: /predict\n",
        encoding="utf-8",
    )
    (root / "Dockerfile").write_text(
        dockerfile
        or (
            "FROM python:3.11.11-slim\n"
            "USER 1000:1000\n"
            'CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8080"]\n'
        ),
        encoding="utf-8",
    )
    (root / ".dockerignore").write_text(".venv\n.git\n.env\n", encoding="utf-8")
    return root


def _write_mcp_workload(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "geronimo.yaml").write_text(
        'schema_version: "2"\n'
        "type: mcp\n"
        "name: demo-mcp\n"
        "port: 8080\n"
        "health_path: /healthz\n"
        "mcp_path: /mcp\n",
        encoding="utf-8",
    )
    (root / "Dockerfile").write_text(
        "FROM python:3.11.11-slim\n"
        "USER 1000:1000\n"
        'CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8080"]\n',
        encoding="utf-8",
    )
    (root / ".dockerignore").write_text(".venv\n.git\n.env\n", encoding="utf-8")
    return root


def _write_batch_workload(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "geronimo.yaml").write_text(
        'schema_version: "2"\n'
        "type: batch\n"
        "name: demo-batch\n"
        'entrypoint: "python -m src.job"\n',
        encoding="utf-8",
    )
    (root / "Dockerfile").write_text(
        "FROM python:3.11.11-slim\n"
        "USER 1000:1000\n"
        'ENTRYPOINT ["python", "-m", "src.job"]\n',
        encoding="utf-8",
    )
    (root / ".dockerignore").write_text(".venv\n.git\n.env\n", encoding="utf-8")
    src = root / "src"
    src.mkdir(exist_ok=True)
    (src / "job.py").write_text('print("ok")\n', encoding="utf-8")
    return root


def _mock_httpx_client(handler):
    """Return a factory yielding an httpx.Client backed by MockTransport."""
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    return factory


class TestDockerRuntime:
    """Tests for src/geronimo/sensors/docker_runtime.py."""

    def test_backwards_compatible_exports(self) -> None:
        assert runtime_ensure_docker_available is ensure_docker_available
        assert "podman" in DOCKER_UNAVAILABLE_MESSAGE

    def test_resolve_container_cli_default_and_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        assert resolve_container_cli() == "podman"
        monkeypatch.setenv("CONTAINER_CLI", "   ")
        assert resolve_container_cli() == "podman"
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        assert resolve_container_cli() == "docker"

    def test_ensure_docker_available_ok(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/podman.sock")
        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run",
            return_value=_completed(returncode=0),
        ) as mock_run:
            ensure_docker_available()
        assert mock_run.call_args.args[0] == ["podman", "info"]
        assert mock_run.call_args.kwargs["timeout"] == 5
        assert mock_run.call_args.kwargs["env"]["DOCKER_HOST"] == "unix:///tmp/podman.sock"

    def test_container_cli_override_and_docker_host_passthrough(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/custom-docker.sock")
        calls: list[tuple[list[str], dict[str, str]]] = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs["env"]))
            if cmd[:2] == ["docker", "info"]:
                return _completed(args=cmd, returncode=0)
            if cmd[:2] == ["docker", "build"]:
                return _completed(args=cmd, returncode=0)
            if cmd[:3] == ["docker", "image", "inspect"]:
                return _completed(args=cmd, returncode=0, stdout="12345\n")
            if cmd[:2] == ["docker", "run"]:
                return _completed(args=cmd, returncode=0, stdout="cid-docker\n")
            return _completed(args=cmd, returncode=0)

        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run", side_effect=fake_run
        ):
            ensure_docker_available()
            size = build_ephemeral_image(tmp_path, "Dockerfile", "img:1")
            with run_container_context("img:1", 8080, {}):
                pass

        assert size == 12345
        assert [cmd[:2] for cmd, _ in calls] == [
            ["docker", "info"],
            ["docker", "build"],
            ["docker", "image"],
            ["docker", "run"],
            ["docker", "rm"],
        ]
        assert all(
            env["DOCKER_HOST"] == "unix:///tmp/custom-docker.sock" for _, env in calls
        )

    @pytest.mark.parametrize(
        "effect",
        [
            _completed(returncode=1, stderr="daemon unavailable"),
            FileNotFoundError("podman"),
            subprocess.TimeoutExpired(cmd=["podman", "info"], timeout=5),
        ],
    )
    def test_ensure_docker_available_raises_infra_error(
        self, effect, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        kwargs = (
            {"side_effect": effect}
            if isinstance(effect, Exception)
            else {"return_value": effect}
        )
        with patch("geronimo.sensors.docker_runtime.subprocess.run", **kwargs):
            with pytest.raises(
                SensorInfraError,
                match="Container runtime 'podman' is not running or 'podman' CLI is not installed.",
            ):
                ensure_docker_available()

    def test_build_ephemeral_image_and_size_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["podman", "build"]:
                return _completed(args=cmd, returncode=0)
            return _completed(args=cmd, returncode=0, stdout="104857600\n")

        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run", side_effect=fake_run
        ):
            size = build_ephemeral_image(tmp_path, "Dockerfile", "test-img:1")

        assert size == 104857600
        assert calls[0] == ["podman", "build", "-f", "Dockerfile", "-t", "test-img:1", "."]
        assert calls[1] == [
            "podman",
            "image",
            "inspect",
            "--format",
            "{{.Size}}",
            "test-img:1",
        ]

        assert check_image_size(MAX_IMAGE_SIZE_BYTES) == []
        violations = check_image_size(MAX_IMAGE_SIZE_BYTES + 1, "Dockerfile")
        assert [v.code for v in violations] == ["CONTAINER_IMAGE_TOO_LARGE"]
        assert "2048 MB" in violations[0].message

    def test_build_and_run_errors_reference_active_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run",
            return_value=_completed(returncode=1, stderr="build boom"),
        ):
            with pytest.raises(RuntimeError, match="docker build failed"):
                build_ephemeral_image(tmp_path, "Dockerfile", "test-img:1")

        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run",
            return_value=_completed(returncode=1, stderr="run boom"),
        ):
            with pytest.raises(RuntimeError, match="docker run failed"):
                with run_container_context("test-img:1", 8080, {}):
                    pass

    def test_run_container_context_cleans_up_on_exit_and_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["podman", "run"]:
                return _completed(args=cmd, returncode=0, stdout="cid-12345\n")
            return _completed(args=cmd, returncode=0)

        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run", side_effect=fake_run
        ):
            with run_container_context("demo:tag", 8080, {"FOO": "bar", "PORT": "9999"}) as url:
                assert url.startswith("http://127.0.0.1:")

        run_cmd = calls[0]
        assert run_cmd[:6] == ["podman", "run", "-d", "--rm", "--user", "1000:1000"]
        assert "FOO=bar" in run_cmd
        assert "PORT=8080" in run_cmd
        assert "PORT=9999" not in run_cmd
        assert run_cmd[-1] == "demo:tag"
        assert calls[1] == ["podman", "rm", "-f", "cid-12345"]

        calls.clear()
        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run", side_effect=fake_run
        ):
            with pytest.raises(TimeoutError, match="probe timed out"):
                with run_container_context("demo:tag", 8080, {}):
                    raise TimeoutError("probe timed out")

        assert calls[-1] == ["podman", "rm", "-f", "cid-12345"]


class TestHttpProbe:
    """Tests for src/geronimo/sensors/http_probe.py."""

    def test_http_probe_passes(self) -> None:
        manifest = HttpManifest(name="svc")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"openapi": "3.1.0"})
            if request.url.path == "/predict":
                assert json.loads(request.content) == {"__geronimo_invalid__": True}
                return httpx.Response(422, json={"detail": "validation error"})
            return httpx.Response(404)

        with patch(
            "geronimo.sensors.http_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_http("http://127.0.0.1:9000", manifest)

        assert violations == []
        assert passed == 3

    def test_http_missing_healthz(self) -> None:
        manifest = HttpManifest(name="svc")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        with patch(
            "geronimo.sensors.http_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_http("http://127.0.0.1:9000", manifest)

        assert passed == 0
        assert [v.code for v in violations] == ["HTTP_MISSING_HEALTHZ"]

    def test_http_healthz_timeout(self) -> None:
        manifest = HttpManifest(name="svc")

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with (
            patch(
                "geronimo.sensors.http_probe.httpx.Client",
                side_effect=_mock_httpx_client(handler),
            ),
            patch("geronimo.sensors.http_probe.time.sleep"),
            patch(
                "geronimo.sensors.http_probe.time.monotonic",
                side_effect=[0.0, 0.0, 0.0, 0.5, 11.0, 11.0],
            ),
        ):
            violations, passed = probe_http(
                "http://127.0.0.1:9000",
                manifest,
                health_timeout=10.0,
            )

        assert passed == 0
        assert [v.code for v in violations] == ["HTTP_HEALTHZ_TIMEOUT"]

    def test_http_invalid_openapi_and_predict_500(self) -> None:
        manifest = HttpManifest(name="svc")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200)
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"openapi": "2.0"})
            if request.url.path == "/predict":
                return httpx.Response(500, text="boom")
            return httpx.Response(404)

        with patch(
            "geronimo.sensors.http_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_http("http://127.0.0.1:9000", manifest)

        assert passed == 1
        assert [v.code for v in violations] == [
            "HTTP_INVALID_OPENAPI",
            "HTTP_MALFORMED_PAYLOAD_500",
        ]

    def test_http_predict_not_found(self) -> None:
        manifest = HttpManifest(name="svc")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200)
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json={"openapi": "3.0.3"})
            return httpx.Response(404)

        with patch(
            "geronimo.sensors.http_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_http("http://127.0.0.1:9000", manifest)

        assert passed == 2
        assert [v.code for v in violations] == ["HTTP_PREDICT_NOT_FOUND"]


class TestMcpProbe:
    """Tests for src/geronimo/sensors/mcp_probe.py."""

    def test_mcp_probe_passes_json_and_forwards_session_id(self) -> None:
        manifest = McpManifest(name="srv")
        seen_session_ids: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200, json={"status": "ok"})
            body = json.loads(request.content)
            seen_session_ids.append(request.headers.get("mcp-session-id"))
            if body["method"] == "initialize":
                return httpx.Response(
                    200,
                    headers={"mcp-session-id": "sess-42"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"protocolVersion": "2024-11-05"},
                    },
                )
            if body["method"] == "tools/list":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "result": {
                            "tools": [
                                {
                                    "name": "echo",
                                    "description": "Echo a message.",
                                    "inputSchema": {"type": "object", "properties": {}},
                                }
                            ]
                        },
                    },
                )
            return httpx.Response(404)

        with patch(
            "geronimo.sensors.mcp_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_mcp("http://127.0.0.1:9000", manifest)

        assert violations == []
        assert passed == 3
        assert seen_session_ids == [None, "sess-42"]

    def test_mcp_probe_supports_sse_responses(self) -> None:
        manifest = McpManifest(name="srv")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200)
            body = json.loads(request.content)
            if body["method"] == "initialize":
                payload = json.dumps(
                    {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {}}}
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=f"event: message\ndata: {payload}\n\n",
                )
            payload = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {
                        "tools": [
                            {
                                "name": "ping",
                                "description": "Ping the server.",
                                "inputSchema": {"type": "object"},
                            }
                        ]
                    },
                }
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"event: message\ndata: {payload}\n\n",
            )

        with patch(
            "geronimo.sensors.mcp_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_mcp("http://127.0.0.1:9000", manifest)

        assert violations == []
        assert passed == 3

    def test_mcp_handshake_failed(self) -> None:
        manifest = McpManifest(name="srv")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200)
            return httpx.Response(500, text="server error")

        with patch(
            "geronimo.sensors.mcp_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_mcp("http://127.0.0.1:9000", manifest)

        assert passed == 1
        assert [v.code for v in violations] == ["MCP_HANDSHAKE_FAILED"]

    def test_mcp_tool_metadata_violations(self) -> None:
        manifest = McpManifest(name="srv")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200)
            body = json.loads(request.content)
            if body["method"] == "initialize":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {
                        "tools": [
                            {"name": "no_desc", "description": "  ", "inputSchema": {}},
                            {"name": "bad_schema", "description": "ok", "inputSchema": []},
                        ]
                    },
                },
            )

        with patch(
            "geronimo.sensors.mcp_probe.httpx.Client",
            side_effect=_mock_httpx_client(handler),
        ):
            violations, passed = probe_mcp("http://127.0.0.1:9000", manifest)

        assert passed == 2
        assert [v.code for v in violations] == [
            "MCP_TOOL_MISSING_DESCRIPTION",
            "MCP_TOOL_INVALID_SCHEMA",
        ]


class TestBatchProbe:
    """Tests for src/geronimo/sensors/batch_probe.py."""

    def test_batch_probe_passes_with_json_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/podman.sock")
        _write_batch_workload(tmp_path)
        manifest = BatchManifest(name="job", entrypoint="python -m src.job")
        # Tests dir paths are ignored
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_job.py").write_text('p = "/Users/dev/data"\n', encoding="utf-8")

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            return_value=_completed(
                returncode=0,
                stdout='starting...\n{"level": "INFO", "status": "ok"}\n',
            ),
        ) as mock_run:
            violations, passed = probe_batch(tmp_path, "demo-batch:1", manifest)

        assert violations == []
        assert passed == 3
        cmd = mock_run.call_args.args[0]
        assert cmd[:5] == ["podman", "run", "--rm", "--user", "1000:1000"]
        assert cmd[-2:] == ["demo-batch:1", "--dry-run"]
        assert mock_run.call_args.kwargs["timeout"] == 20.0
        assert mock_run.call_args.kwargs["env"]["DOCKER_HOST"] == "unix:///tmp/podman.sock"

    def test_batch_probe_container_cli_override_and_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        _write_batch_workload(tmp_path)
        manifest = BatchManifest(name="job", entrypoint="python -m src.job")

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            return_value=_completed(
                returncode=0,
                stdout='{"level": "INFO", "status": "ok"}\n',
            ),
        ) as mock_run:
            violations, passed = probe_batch(tmp_path, "demo-batch:1", manifest)

        assert violations == []
        assert passed == 3
        assert mock_run.call_args.args[0][0] == "docker"

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            side_effect=FileNotFoundError("docker"),
        ):
            with pytest.raises(
                SensorInfraError,
                match="Container runtime 'docker' is not running or 'docker' CLI is not installed.",
            ):
                probe_batch(tmp_path, "demo-batch:1", manifest)

    def test_batch_hardcoded_local_paths_and_unstructured_warning(
        self, tmp_path: Path
    ) -> None:
        _write_batch_workload(tmp_path)
        (tmp_path / "src" / "job.py").write_text(
            'a = "/Users/alice/file.csv"\n'
            'b = "/home/bob/data.parquet"\n'
            'c = "C:\\\\Temp\\\\out.json"\n',
            encoding="utf-8",
        )
        manifest = BatchManifest(name="job", entrypoint="python -m src.job")

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            return_value=_completed(returncode=0, stdout="plain text log only\n"),
        ):
            violations, _ = probe_batch(tmp_path, "demo-batch:1", manifest)

        path_violations = [
            v for v in violations if v.code == "BATCH_HARDCODED_LOCAL_PATH"
        ]
        assert [v.line for v in path_violations] == [1, 2, 3]
        warn_violations = [
            v for v in violations if v.code == "BATCH_UNSTRUCTURED_LOGS"
        ]
        assert len(warn_violations) == 1
        assert warn_violations[0].severity == "warning"

    def test_batch_dry_run_failure_and_timeout_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        _write_batch_workload(tmp_path)
        manifest = BatchManifest(name="job", entrypoint="python -m src.job")

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            return_value=_completed(returncode=1, stderr="crash"),
        ):
            violations, _ = probe_batch(tmp_path, "demo-batch:1", manifest)
        assert [v.code for v in violations] == ["BATCH_DRY_RUN_FAILED"]

        calls: list[list[str]] = []

        def fake_timeout(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["podman", "run"]:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=20.0)
            return _completed(args=cmd, returncode=0)

        with patch(
            "geronimo.sensors.batch_probe.subprocess.run",
            side_effect=fake_timeout,
        ):
            violations, _ = probe_batch(tmp_path, "demo-batch:1", manifest)

        assert [v.code for v in violations] == ["BATCH_DRY_RUN_FAILED"]
        assert "timed out" in violations[0].message
        assert calls[1][:3] == ["podman", "rm", "-f"]


class TestRunnerAndCliRuntime:
    """Integration tests for runner.py and `geronimo validate --runtime`."""

    def test_static_failure_skips_runtime_probe(self, tmp_path: Path) -> None:
        _write_http_workload(tmp_path, dockerfile="FROM python:latest\n")
        with patch("geronimo.sensors.runner.ensure_docker_available") as mock_docker:
            report = run_validation(tmp_path, runtime=True)

        assert report.status == "failed"
        assert report.validation_hash is None
        mock_docker.assert_not_called()

    def test_cli_runtime_exits_2_when_docker_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        _write_http_workload(tmp_path)
        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run",
            return_value=_completed(returncode=1, stderr="cannot connect"),
        ):
            result = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )

        assert result.exit_code == 2
        payload = json.loads(result.stdout)
        assert payload["status"] == "infra_error"
        assert "podman" in payload["message"]

    def test_cli_runtime_exits_2_when_override_cli_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        _write_http_workload(tmp_path)
        with patch(
            "geronimo.sensors.docker_runtime.subprocess.run",
            side_effect=FileNotFoundError("docker"),
        ):
            result = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )

        assert result.exit_code == 2
        payload = json.loads(result.stdout)
        assert payload["status"] == "infra_error"
        assert "docker" in payload["message"]

    @pytest.mark.parametrize("container_cli,expected_cli", [(None, "podman"), ("docker", "docker")])
    def test_cli_runtime_build_and_run_failure_messages_use_active_cli(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        container_cli: str | None,
        expected_cli: str,
    ) -> None:
        if container_cli is None:
            monkeypatch.delenv("CONTAINER_CLI", raising=False)
        else:
            monkeypatch.setenv("CONTAINER_CLI", container_cli)

        _write_http_workload(tmp_path)

        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch(
                "geronimo.sensors.runner.build_ephemeral_image",
                side_effect=RuntimeError(f"{expected_cli} build failed"),
            ),
        ):
            build_res = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )
        assert build_res.exit_code == 1
        build_v = json.loads(build_res.stdout)["violations"][0]
        assert build_v["code"] == "CONTAINER_BUILD_FAILED"
        assert f"`{expected_cli} build -f Dockerfile .`" in build_v["remediation"]
        assert build_v["example"].startswith(f"{expected_cli} build -f Dockerfile ")

        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch("geronimo.sensors.runner.build_ephemeral_image", return_value=5000),
            patch(
                "geronimo.sensors.runner.run_container_context",
                side_effect=RuntimeError(f"{expected_cli} run failed"),
            ),
        ):
            run_res = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )
        assert run_res.exit_code == 1
        run_v = json.loads(run_res.stdout)["violations"][0]
        assert run_v["code"] == "CONTAINER_RUN_FAILED"
        assert run_v["example"].startswith(f"{expected_cli} run --rm --user 1000:1000 ")

    def test_cli_runtime_oversized_image_fails_with_null_hash(
        self, tmp_path: Path
    ) -> None:
        _write_http_workload(tmp_path)
        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch(
                "geronimo.sensors.runner.build_ephemeral_image",
                return_value=MAX_IMAGE_SIZE_BYTES + 1024,
            ),
            patch("geronimo.sensors.runner.run_container_context") as mock_ctx,
            patch("geronimo.sensors.runner.probe_http", return_value=([], 3)),
        ):
            mock_ctx.return_value.__enter__.return_value = "http://127.0.0.1:9000"
            result = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )

        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert payload["status"] == "failed"
        assert payload["validation_hash"] is None
        assert [v["code"] for v in payload["violations"]] == [
            "CONTAINER_IMAGE_TOO_LARGE"
        ]

    def test_cli_runtime_http_pass_computes_hash_after_runtime(
        self, tmp_path: Path
    ) -> None:
        _write_http_workload(tmp_path)
        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch("geronimo.sensors.runner.build_ephemeral_image", return_value=5000),
            patch("geronimo.sensors.runner.run_container_context") as mock_ctx,
            patch("geronimo.sensors.runner.probe_http", return_value=([], 3)),
            patch(
                "geronimo.sensors.runner.compute_validation_hash",
                wraps=compute_validation_hash,
            ) as mock_hash,
        ):
            mock_ctx.return_value.__enter__.return_value = "http://127.0.0.1:9000"
            result = runner.invoke(
                app, ["validate", "--runtime", "--path", str(tmp_path), "--format", "json"]
            )

        assert result.exit_code == 0, result.stdout
        payload = json.loads(result.stdout)
        assert payload["status"] == "passed"
        assert payload["validation_hash"] == compute_validation_hash(tmp_path)
        assert mock_hash.call_count == 1

    def test_cli_runtime_mcp_and_batch_dispatch(self, tmp_path: Path) -> None:
        mcp_dir = _write_mcp_workload(tmp_path / "mcp")
        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch("geronimo.sensors.runner.build_ephemeral_image", return_value=5000),
            patch("geronimo.sensors.runner.run_container_context") as mock_ctx,
            patch("geronimo.sensors.runner.probe_mcp", return_value=([], 3)) as mock_mcp,
        ):
            mock_ctx.return_value.__enter__.return_value = "http://127.0.0.1:9001"
            res_mcp = runner.invoke(
                app, ["validate", "--runtime", "--path", str(mcp_dir), "--format", "json"]
            )
        assert res_mcp.exit_code == 0, res_mcp.stdout
        mock_mcp.assert_called_once()

        batch_dir = _write_batch_workload(tmp_path / "batch")
        with (
            patch("geronimo.sensors.runner.ensure_docker_available"),
            patch("geronimo.sensors.runner.build_ephemeral_image", return_value=5000),
            patch(
                "geronimo.sensors.runner.probe_batch", return_value=([], 3)
            ) as mock_batch,
        ):
            res_batch = runner.invoke(
                app, ["validate", "--runtime", "--path", str(batch_dir), "--format", "json"]
            )
        assert res_batch.exit_code == 0, res_batch.stdout
        mock_batch.assert_called_once()

    def test_cli_runtime_spa_skips_docker(self, tmp_path: Path) -> None:
        spa_dir = tmp_path / "spa"
        spa_dir.mkdir()
        (spa_dir / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: spa\nname: demo-spa\n',
            encoding="utf-8",
        )
        with (
            patch("geronimo.sensors.runner.validate_spa", return_value=([], 3)),
            patch("geronimo.sensors.runner.ensure_docker_available") as mock_docker,
        ):
            res = runner.invoke(
                app, ["validate", "--runtime", "--path", str(spa_dir), "--format", "json"]
            )
        assert res.exit_code == 0, res.stdout
        mock_docker.assert_not_called()
