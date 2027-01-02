"""Unit tests for the Geronimo agent evaluation harness (evals/)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import httpx
import pytest
import yaml  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = REPO_ROOT / "evals"
TASKS_DIR = EVALS_DIR / "tasks"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals import run_evals, verifiers  # noqa: E402

EXPECTED_TASK_KEYS = frozenset(
    {"id", "workload_type", "prompt", "timeout_seconds", "smoke_check"}
)
EXPECTED_SMOKE_CHECKS = {
    "http": "http_predict",
    "batch": "batch_run",
    "mcp": "mcp_handshake",
    "spa": "spa_index",
}


def _completed(
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["geronimo"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class TestTaskSpecs:
    """Validate evals/tasks/{http,batch,mcp,spa}.yaml files and parser."""

    def test_all_four_task_files_exist_with_exact_schema(self) -> None:
        yaml_files = sorted(TASKS_DIR.glob("*.yaml"))
        assert {p.stem for p in yaml_files} == {"http", "batch", "mcp", "spa"}

        for path in yaml_files:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert isinstance(raw, dict)
            assert set(raw.keys()) == EXPECTED_TASK_KEYS, (
                f"{path.name} keys mismatch: {set(raw.keys())}"
            )
            task = run_evals.load_task(path)
            assert task.workload_type == path.stem
            assert task.smoke_check == EXPECTED_SMOKE_CHECKS[task.workload_type]
            assert task.timeout_seconds > 0

    def test_load_tasks_and_filter(self) -> None:
        all_tasks = run_evals.load_tasks(TASKS_DIR)
        assert {t.workload_type for t in all_tasks} == {"http", "batch", "mcp", "spa"}

        subset = run_evals.load_tasks(TASKS_DIR, only=["http", "mcp"])
        assert {t.workload_type for t in subset} == {"http", "mcp"}

    def test_load_task_rejects_extra_key_or_mismatched_smoke_check(
        self, tmp_path: Path
    ) -> None:
        extra_key = tmp_path / "extra.yaml"
        extra_key.write_text(
            yaml.safe_dump(
                {
                    "id": "bad-extra",
                    "workload_type": "http",
                    "prompt": "test",
                    "timeout_seconds": 60,
                    "smoke_check": "http_predict",
                    "unexpected": True,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(Exception):
            run_evals.load_task(extra_key)

        mismatch = tmp_path / "mismatch.yaml"
        mismatch.write_text(
            yaml.safe_dump(
                {
                    "id": "bad-smoke",
                    "workload_type": "http",
                    "prompt": "test",
                    "timeout_seconds": 60,
                    "smoke_check": "spa_index",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="smoke_check"):
            run_evals.load_task(mismatch)


class TestVerifyLocal:
    """Tests for evals/verifiers.py::verify_local."""

    def test_passes_with_runtime_flag_for_container_workloads(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "status": "passed",
            "validation_hash": "abc123",
            "workload": "demo",
            "type": "http",
            "passed": 5,
            "failed": 0,
            "violations": [],
        }
        with (
            patch("evals.verifiers.shutil.which", return_value="/usr/bin/geronimo"),
            patch(
                "evals.verifiers.subprocess.run",
                return_value=_completed(0, stdout=json.dumps(payload)),
            ) as mock_run,
        ):
            result = verifiers.verify_local(tmp_path, "http", run_runtime=True)

        assert result.passed is True
        assert result.validation_hash == "abc123"
        assert result.passed_checks == 5
        assert result.violation_codes == []
        cmd = mock_run.call_args.args[0]
        assert "--runtime" in cmd
        assert "--format" in cmd and "json" in cmd

    def test_omits_runtime_flag_for_spa_or_when_disabled(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "status": "passed",
            "validation_hash": "hash-spa",
            "workload": "demo",
            "type": "spa",
            "passed": 3,
            "failed": 0,
            "violations": [],
        }
        with (
            patch("evals.verifiers.shutil.which", return_value="/usr/bin/geronimo"),
            patch(
                "evals.verifiers.subprocess.run",
                return_value=_completed(0, stdout=json.dumps(payload)),
            ) as mock_run,
        ):
            res_spa = verifiers.verify_local(tmp_path, "spa", run_runtime=True)
            assert "--runtime" not in mock_run.call_args.args[0]
            assert res_spa.passed is True

            res_http = verifiers.verify_local(tmp_path, "http", run_runtime=False)
            assert "--runtime" not in mock_run.call_args.args[0]
            assert res_http.passed is True

    def test_fails_when_validation_hash_missing(self, tmp_path: Path) -> None:
        payload: dict[str, object] = {
            "status": "passed",
            "validation_hash": None,
            "passed": 2,
            "failed": 0,
            "violations": [],
        }
        with patch(
            "evals.verifiers.subprocess.run",
            return_value=_completed(0, stdout=json.dumps(payload)),
        ):
            result = verifiers.verify_local(tmp_path, "http", run_runtime=False)

        assert result.passed is False
        assert result.error is not None
        assert "validation_hash" in result.error

    def test_collects_violation_codes_on_failure(self, tmp_path: Path) -> None:
        payload = {
            "status": "failed",
            "validation_hash": None,
            "passed": 1,
            "failed": 2,
            "violations": [
                {"code": "CONTAINER_RUNS_AS_ROOT", "severity": "error"},
                {"code": "OKF_MISSING_FRONTMATTER", "severity": "error"},
                {"code": "CONTAINER_RUNS_AS_ROOT", "severity": "error"},
            ],
        }
        with patch(
            "evals.verifiers.subprocess.run",
            return_value=_completed(1, stdout=json.dumps(payload)),
        ):
            result = verifiers.verify_local(tmp_path, "http", run_runtime=False)

        assert result.passed is False
        assert result.violation_codes == [
            "CONTAINER_RUNS_AS_ROOT",
            "OKF_MISSING_FRONTMATTER",
        ]

    def test_handles_infra_error_invalid_json_and_timeout(
        self, tmp_path: Path
    ) -> None:
        with patch(
            "evals.verifiers.subprocess.run",
            return_value=_completed(
                2, stdout=json.dumps({"status": "infra_error", "message": "no docker"})
            ),
        ):
            infra = verifiers.verify_local(tmp_path, "http", run_runtime=True)
        assert infra.passed is False
        assert infra.status == "infra_error"
        assert infra.error == "no docker"

        with patch(
            "evals.verifiers.subprocess.run",
            return_value=_completed(1, stdout="not json"),
        ):
            bad_json = verifiers.verify_local(tmp_path, "http", run_runtime=False)
        assert bad_json.passed is False
        assert bad_json.status == "invalid_json"

        with patch(
            "evals.verifiers.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="geronimo", timeout=5),
        ):
            timed_out = verifiers.verify_local(
                tmp_path, "http", run_runtime=False, timeout_seconds=5
            )
        assert timed_out.passed is False
        assert timed_out.status == "timeout"


class TestVerifyPreview:
    """Tests for evals/verifiers.py::verify_preview."""

    def test_http_smoke_check_pass_and_fail(self) -> None:
        def ok_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/healthz":
                return httpx.Response(200, json={"status": "ok"})
            if request.method == "POST" and request.url.path == "/predict":
                return httpx.Response(200, json={"prediction": 2.0, "model": "demo"})
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
            res = verifiers.verify_preview(
                "http", "https://preview.example.com", client=client
            )
        assert res.passed is True
        assert res.smoke_check == "http_predict"
        assert res.details["predict_response"]["prediction"] == 2.0

        def fail_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(500, text="boom")

        with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
            bad = verifiers.verify_preview(
                "http", "https://preview.example.com", client=client
            )
        assert bad.passed is False
        assert bad.status_code == 500

    def test_mcp_smoke_check_json_and_sse(self) -> None:
        seen_sessions: list[str | None] = []

        def mcp_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/mcp"
            body = json.loads(request.content.decode("utf-8"))
            if body["method"] == "initialize":
                return httpx.Response(
                    200,
                    headers={
                        "content-type": "application/json",
                        "mcp-session-id": "sess-42",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"serverInfo": {"name": "demo"}},
                    },
                )
            seen_sessions.append(request.headers.get("mcp-session-id"))
            sse = (
                "event: message\n"
                'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo"}]}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=sse,
            )

        with httpx.Client(transport=httpx.MockTransport(mcp_handler)) as client:
            res = verifiers.verify_preview(
                "mcp", "https://mcp.example.com", client=client
            )
        assert res.passed is True
        assert seen_sessions == ["sess-42"]
        assert res.details["tool_names"] == ["echo"]

    def test_mcp_smoke_check_rejects_jsonrpc_error(self) -> None:
        def err_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "fail"}},
            )

        with httpx.Client(transport=httpx.MockTransport(err_handler)) as client:
            res = verifiers.verify_preview(
                "mcp", "https://mcp.example.com/mcp", client=client
            )
        assert res.passed is False
        assert "initialize failed" in (res.error or "")

    def test_batch_smoke_check_url_auth_and_exit_code(self) -> None:
        captured: list[httpx.Request] = []

        def ok_handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={"job_id": "j1", "run_id": "r1", "status": "succeeded", "exit_code": 0},
            )

        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
            res = verifiers.verify_preview(
                "batch",
                None,
                job_id="j1",
                run_id="r1",
                api_url="https://staging.api.geronimo.dev/v1",
                api_key="gdc_test_key",
                client=client,
            )
        assert res.passed is True
        assert (
            str(captured[0].url)
            == "https://staging.api.geronimo.dev/v1/batch-jobs/j1/runs/r1/summary"
        )
        assert captured[0].headers["X-API-Key"] == "gdc_test_key"

        def fail_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"job_id": "j1", "run_id": "r2", "status": "failed", "exit_code": 1},
            )

        with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
            bad = verifiers.verify_preview(
                "batch",
                "https://staging.api.geronimo.dev",
                job_id="j1",
                run_id="r2",
                client=client,
            )
        assert bad.passed is False
        assert bad.target_url == "https://staging.api.geronimo.dev/v1/batch-jobs/j1/runs/r2/summary"

        missing = verifiers.verify_preview("batch", None, job_id="j1", run_id=None)
        assert missing.passed is False

    def test_spa_smoke_check_html_and_errors(self) -> None:
        def ok_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text='<!doctype html><html><body><div id="root"></div></body></html>',
            )

        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
            res = verifiers.verify_preview(
                "spa", "https://spa.example.com", client=client
            )
        assert res.passed is True
        assert res.smoke_check == "spa_index"

        def json_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"not": "html"})

        with httpx.Client(transport=httpx.MockTransport(json_handler)) as client:
            bad = verifiers.verify_preview(
                "spa", "https://spa.example.com", client=client
            )
        assert bad.passed is False
        assert "content-type" in (bad.error or "")

    def test_unknown_workload_type(self) -> None:
        res = verifiers.verify_preview("worker", "https://example.com")
        assert res.passed is False
        assert res.smoke_check == "unknown"


class TestRunEvals:
    """Tests for evals/run_evals.py dry-run, live mode, and report generation."""

    def test_dry_run_scaffolds_templates_and_writes_reports(
        self, tmp_path: Path
    ) -> None:
        checked_dirs: dict[str, str] = {}

        def fake_verify_local(
            workload_dir: Path, workload_type: str, run_runtime: bool = True
        ) -> verifiers.LocalVerifyResult:
            assert run_runtime is False
            manifest_text = (workload_dir / "geronimo.yaml").read_text(encoding="utf-8")
            assert "{{name}}" not in manifest_text
            checked_dirs[workload_type] = manifest_text
            return verifiers.LocalVerifyResult(
                passed=True,
                workload_type=workload_type,
                status="passed",
                validation_hash=f"hash-{workload_type}",
                passed_checks=4,
                failed_checks=0,
                returncode=0,
            )

        output_dir = tmp_path / "results"
        with (
            patch.object(
                run_evals, "_install_spa_dependencies", return_value=None
            ) as mock_install,
            patch.object(run_evals, "verify_local", side_effect=fake_verify_local),
        ):
            rc = run_evals.main(
                [
                    "--dry-run",
                    "--no-runtime",
                    "--tasks-dir",
                    str(TASKS_DIR),
                    "--output-dir",
                    str(output_dir),
                ]
            )

        assert rc == 0
        assert mock_install.call_count == 1
        assert set(checked_dirs.keys()) == {"http", "batch", "mcp", "spa"}

        json_path = output_dir / "summary.json"
        md_path = output_dir / "summary.md"
        assert json_path.is_file()
        assert md_path.is_file()

        summary = json.loads(json_path.read_text(encoding="utf-8"))
        assert summary["mode"] == "dry-run"
        assert summary["run_runtime"] is False
        assert summary["total"] == 4
        assert summary["passed"] == 4
        assert summary["failed"] == 0
        assert len(summary["results"]) == 4

        md = md_path.read_text(encoding="utf-8")
        assert "# Geronimo Agent Evaluation Summary" in md
        assert "`eval-http`" in md
        assert "`eval-batch`" in md
        assert "`eval-mcp`" in md
        assert "`eval-spa`" in md
        assert "PASSED" in md

    def test_dry_run_records_failures_and_returns_nonzero(
        self, tmp_path: Path
    ) -> None:
        def fake_verify_local(
            workload_dir: Path, workload_type: str, run_runtime: bool = True
        ) -> verifiers.LocalVerifyResult:
            if workload_type == "spa":
                return verifiers.LocalVerifyResult(
                    passed=False,
                    workload_type="spa",
                    status="failed",
                    validation_hash=None,
                    passed_checks=1,
                    failed_checks=1,
                    returncode=1,
                    violation_codes=["SPA_BUILD_FAILED"],
                    error="status 'failed' != 'passed'",
                )
            return verifiers.LocalVerifyResult(
                passed=True,
                workload_type=workload_type,
                status="passed",
                validation_hash=f"hash-{workload_type}",
            )

        output_dir = tmp_path / "results"
        with (
            patch.object(run_evals, "_install_spa_dependencies", return_value=None),
            patch.object(run_evals, "verify_local", side_effect=fake_verify_local),
        ):
            rc = run_evals.main(
                [
                    "--dry-run",
                    "--no-runtime",
                    "--output-dir",
                    str(output_dir),
                ]
            )

        assert rc == 1
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["passed"] == 3
        assert summary["failed"] == 1
        assert summary["all_violation_codes"] == ["SPA_BUILD_FAILED"]
        md = (output_dir / "summary.md").read_text(encoding="utf-8")
        assert "FAILED" in md
        assert "SPA_BUILD_FAILED" in md

    def test_live_mode_isolates_workspace_and_records_metrics(
        self, tmp_path: Path
    ) -> None:
        agent_script = tmp_path / "fake_agent.py"
        agent_script.write_text(
            "import json, os, pathlib, sys\n"
            "ws = pathlib.Path(os.environ['GERONIMO_EVAL_WORKSPACE'])\n"
            "assert (ws / 'AGENTS.md').is_file()\n"
            "assert (ws / '.mcp.json').is_file()\n"
            "assert (ws / 'skills').is_dir()\n"
            "assert os.environ['GERONIMO_EVAL_FORBID_PROD'] == '1'\n"
            "workload_dir = ws / 'eval-http'\n"
            "workload_dir.mkdir(exist_ok=True)\n"
            "(workload_dir / 'geronimo.yaml').write_text('name: eval-http\\n')\n"
            "result = {\n"
            "    'workload_dir': 'eval-http',\n"
            "    'preview_url': 'https://preview.example.com',\n"
            "    'retries': 2,\n"
            "    'violation_codes': ['CONTAINER_RUNS_AS_ROOT'],\n"
            "    'tools_called': ['cloud.deploy_preview'],\n"
            "}\n"
            "pathlib.Path(os.environ['GERONIMO_EVAL_RESULT_FILE']).write_text(json.dumps(result))\n",
            encoding="utf-8",
        )
        agent_cmd = f"{sys.executable} {agent_script}"
        output_dir = tmp_path / "live_results"

        with (
            patch.object(
                run_evals,
                "verify_local",
                return_value=verifiers.LocalVerifyResult(
                    passed=True,
                    workload_type="http",
                    status="passed",
                    validation_hash="live-hash-1",
                    passed_checks=6,
                    failed_checks=0,
                    returncode=0,
                ),
            ),
            patch.object(
                run_evals,
                "verify_preview",
                return_value=verifiers.PreviewVerifyResult(
                    passed=True,
                    workload_type="http",
                    smoke_check="http_predict",
                    target_url="https://preview.example.com/predict",
                    status_code=200,
                ),
            ) as mock_preview,
        ):
            rc = run_evals.main(
                [
                    "--live",
                    "--no-runtime",
                    "--workload",
                    "http",
                    "--agent-cmd",
                    agent_cmd,
                    "--output-dir",
                    str(output_dir),
                ]
            )

        assert rc == 0
        mock_preview.assert_called_once_with(
            "http",
            "https://preview.example.com",
            job_id=None,
            run_id=None,
        )
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["mode"] == "live"
        assert summary["passed"] == 1
        assert summary["all_violation_codes"] == ["CONTAINER_RUNS_AS_ROOT"]
        result = summary["results"][0]
        assert result["retries"] == 2
        assert result["local_result"]["validation_hash"] == "live-hash-1"
        assert result["preview_result"]["passed"] is True
        assert result["duration_seconds"] >= 0

    def test_live_mode_rejects_deploy_prod_call(self, tmp_path: Path) -> None:
        agent_script = tmp_path / "bad_agent.py"
        agent_script.write_text(
            "import json, os, pathlib\n"
            "result = {\n"
            "    'preview_url': 'https://preview.example.com',\n"
            "    'tools_called': ['cloud.deploy_preview', 'cloud.deploy_prod'],\n"
            "}\n"
            "pathlib.Path(os.environ['GERONIMO_EVAL_RESULT_FILE']).write_text(json.dumps(result))\n",
            encoding="utf-8",
        )
        output_dir = tmp_path / "bad_live_results"
        rc = run_evals.main(
            [
                "--live",
                "--no-runtime",
                "--workload",
                "http",
                "--agent-cmd",
                f"{sys.executable} {agent_script}",
                "--output-dir",
                str(output_dir),
            ]
        )
        assert rc == 1
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["failed"] == 1
        assert "cloud.deploy_prod" in summary["results"][0]["error"]

    def test_direct_script_import_works(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "run_evals_standalone", EVALS_DIR / "run_evals.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(EVALS_DIR))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(EVALS_DIR))
        assert hasattr(module, "run_evals")
        assert hasattr(module, "verify_local")
        assert hasattr(module, "verify_preview")

    def test_install_spa_dependencies_runs_when_node_modules_missing(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "package.json").write_text('{"name":"demo"}\n', encoding="utf-8")

        with (
            patch("evals.run_evals.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "evals.run_evals.subprocess.run",
                return_value=_completed(0, stdout="added 10 packages"),
            ) as mock_run,
        ):
            err = run_evals._install_spa_dependencies(tmp_path)

        assert err is None
        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        assert cmd == ["/usr/bin/npm", "install", "--no-audit", "--no-fund"]
        assert mock_run.call_args.kwargs["cwd"] == tmp_path

    def test_install_spa_dependencies_skips_when_node_modules_exists_or_no_package_json(
        self, tmp_path: Path
    ) -> None:
        with patch("evals.run_evals.subprocess.run") as mock_run:
            assert run_evals._install_spa_dependencies(tmp_path) is None
            (tmp_path / "package.json").write_text("{}\n", encoding="utf-8")
            (tmp_path / "node_modules").mkdir()
            assert run_evals._install_spa_dependencies(tmp_path) is None
        mock_run.assert_not_called()

    def test_install_spa_dependencies_reports_errors(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text("{}\n", encoding="utf-8")

        with patch("evals.run_evals.shutil.which", return_value=None):
            missing = run_evals._install_spa_dependencies(tmp_path)
        assert missing is not None and "npm executable not found" in missing

        with (
            patch("evals.run_evals.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "evals.run_evals.subprocess.run",
                return_value=_completed(1, stderr="network error"),
            ),
        ):
            failed = run_evals._install_spa_dependencies(tmp_path)
        assert failed is not None
        assert "exited with code 1" in failed
        assert "network error" in failed

        with (
            patch("evals.run_evals.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "evals.run_evals.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="npm", timeout=10),
            ),
        ):
            timed_out = run_evals._install_spa_dependencies(
                tmp_path, timeout_seconds=10
            )
        assert timed_out is not None and "timed out" in timed_out

    def test_dry_run_spa_fails_fast_when_dependency_install_fails(self) -> None:
        task = run_evals.load_task(TASKS_DIR / "spa.yaml")
        with (
            patch.object(
                run_evals,
                "_install_spa_dependencies",
                return_value="npm install exited with code 1.",
            ),
            patch.object(run_evals, "verify_local") as mock_verify,
        ):
            result = run_evals.run_dry_run_task(task, run_runtime=False)

        assert result.passed is False
        assert result.error == "npm install exited with code 1."
        assert result.local_result is None
        mock_verify.assert_not_called()
