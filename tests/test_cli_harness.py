"""Tests for Layer 1 harness scaffolding, local runner, and starter templates."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest
from starlette.testclient import TestClient as StarletteTestClient
from typer.testing import CliRunner
import yaml

from geronimo.cli.main import app
from geronimo.cli.runner import run_build_dry_run, run_dev
from geronimo.cli.scaffold import scaffold_workload
from geronimo.contracts import (
    BatchManifest,
    HttpManifest,
    McpManifest,
    SpaManifest,
    load_manifest,
)

EXPECTED_FILES = {
    "http": [
        "geronimo.yaml",
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "src/app.py",
        "tests/test_app.py",
        "knowledge/overview.md",
    ],
    "mcp": [
        "geronimo.yaml",
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "src/server.py",
        "tests/test_server.py",
        "knowledge/overview.md",
    ],
    "batch": [
        "geronimo.yaml",
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "src/job.py",
        "tests/test_job.py",
        "knowledge/overview.md",
    ],
    "spa": [
        "geronimo.yaml",
        "package.json",
        "vite.config.ts",
        "index.html",
        "src/main.tsx",
        "knowledge/overview.md",
    ],
}

EXPECTED_MANIFEST_CLASSES = {
    "http": HttpManifest,
    "mcp": McpManifest,
    "batch": BatchManifest,
    "spa": SpaManifest,
}


def _parse_frontmatter(markdown_path: Path) -> dict:
    """Extract YAML frontmatter from an OKF markdown document."""
    text = markdown_path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{markdown_path} must start with YAML frontmatter"
    parts = text.split("---\n", 2)
    assert len(parts) == 3, f"{markdown_path} must close YAML frontmatter with '---'"
    data = yaml.safe_load(parts[1])
    assert isinstance(data, dict)
    return data


def _load_module_from_path(module_name: str, file_path: Path):
    """Load a Python module from an arbitrary scaffolded file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)


class TestScaffoldWorkload:
    """Tests for scaffold_workload() and starter templates."""

    @pytest.mark.parametrize("workload_type", ["http", "batch", "mcp", "spa"])
    def test_scaffold_all_templates_manifest_and_okf(
        self, tmp_path: Path, workload_type: str
    ) -> None:
        name = f"demo-{workload_type}"
        target = scaffold_workload(workload_type, name, tmp_path)  # type: ignore[arg-type]

        assert target == tmp_path / name
        assert target.is_dir()

        for rel_file in EXPECTED_FILES[workload_type]:
            assert (target / rel_file).is_file(), f"Missing {rel_file} for {workload_type}"

        # No unrendered Jinja placeholders remain
        for file_path in target.rglob("*"):
            if file_path.is_file():
                assert "{{name}}" not in file_path.read_text(encoding="utf-8")

        # Valid geronimo.yaml v2 manifest
        manifest = load_manifest(target / "geronimo.yaml")
        assert isinstance(manifest, EXPECTED_MANIFEST_CLASSES[workload_type])
        assert manifest.name == name

        # Valid OKF frontmatter in knowledge/overview.md
        frontmatter = _parse_frontmatter(target / "knowledge" / "overview.md")
        for key in ("type", "title", "description", "tags"):
            assert key in frontmatter, f"Missing OKF key {key!r} in {workload_type}"
        assert isinstance(frontmatter["type"], str) and frontmatter["type"].strip()
        assert isinstance(frontmatter["title"], str) and frontmatter["title"].strip()
        assert (
            isinstance(frontmatter["description"], str)
            and frontmatter["description"].strip()
        )
        assert isinstance(frontmatter["tags"], list) and len(frontmatter["tags"]) >= 1
        assert all(isinstance(tag, str) and tag.strip() for tag in frontmatter["tags"])

    @pytest.mark.parametrize("workload_type", ["http", "batch", "mcp"])
    def test_container_templates_hygiene(
        self, tmp_path: Path, workload_type: str
    ) -> None:
        target = scaffold_workload(workload_type, f"svc-{workload_type}", tmp_path)  # type: ignore[arg-type]

        dockerfile = (target / "Dockerfile").read_text(encoding="utf-8")
        assert "FROM python:3.11.11-slim" in dockerfile
        assert "USER 1000:1000" in dockerfile
        assert ":latest" not in dockerfile
        if workload_type in ("http", "mcp"):
            assert "ENV PORT=8080" in dockerfile or "PORT=8080" in dockerfile
            assert "${PORT:-8080}" in dockerfile

        dockerignore_lines = {
            line.strip()
            for line in (target / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for required in (".venv", ".git", ".env", "__pycache__"):
            assert required in dockerignore_lines

    def test_http_template_runtime_contract(self, tmp_path: Path) -> None:
        target = scaffold_workload("http", "price-api", tmp_path)
        mod = _load_module_from_path("_tpl_http_app", target / "src" / "app.py")
        with TestClient(mod.app) as client:
            health = client.get("/healthz")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            valid = client.post("/predict", json={"features": [2.0, 4.0]})
            assert valid.status_code == 200
            assert valid.json() == {"prediction": 3.0, "model": "price-api"}

            invalid = client.post("/predict", json={"__geronimo_invalid__": True})
            assert invalid.status_code == 422

    def test_mcp_template_runtime_contract(self, tmp_path: Path) -> None:
        target = scaffold_workload("mcp", "tools-mcp", tmp_path)
        mod = _load_module_from_path("_tpl_mcp_server", target / "src" / "server.py")
        with StarletteTestClient(mod.app) as client:
            health = client.get("/healthz")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

        tools = asyncio.run(mod.mcp.list_tools())
        assert len(tools) >= 1
        assert all(tool.description and tool.description.strip() for tool in tools)

    def test_batch_template_runtime_contract(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = scaffold_workload("batch", "nightly-job", tmp_path)
        job_src = (target / "src" / "job.py").read_text(encoding="utf-8")
        assert "/Users/" not in job_src
        assert "/home/" not in job_src
        assert "C:\\" not in job_src

        mod = _load_module_from_path("_tpl_batch_job", target / "src" / "job.py")
        assert mod.main(["--dry-run"]) == 0
        lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        record = json.loads(lines[-1])
        assert isinstance(record, dict)
        assert record["job"] == "nightly-job"
        assert record["dry_run"] is True

    def test_spa_template_no_localhost_and_uses_vite_env(self, tmp_path: Path) -> None:
        target = scaffold_workload("spa", "comp-ui", tmp_path)
        main_tsx = (target / "src" / "main.tsx").read_text(encoding="utf-8")
        assert "import.meta.env.VITE_API_URL" in main_tsx
        for file_path in target.rglob("*"):
            if file_path.is_file():
                content = file_path.read_text(encoding="utf-8")
                assert "localhost" not in content.lower()
                assert "127.0.0.1" not in content

    @pytest.mark.parametrize("workload_type", ["http", "mcp", "batch"])
    def test_python_template_pytest_passes_out_of_box(
        self, tmp_path: Path, workload_type: str
    ) -> None:
        target = scaffold_workload(workload_type, f"pt-{workload_type}", tmp_path)  # type: ignore[arg-type]
        result = subprocess.run(
            [sys.executable, "-m", "pytest"],
            cwd=target,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"pytest failed for {workload_type}:\n{result.stdout}\n{result.stderr}"
        )

    def test_scaffold_cleans_up_on_render_error(self, tmp_path: Path) -> None:
        target = tmp_path / "broken-app"
        with patch("geronimo.cli.scaffold.Environment.from_string") as mock_from_string:
            mock_from_string.side_effect = RuntimeError("render boom")
            with pytest.raises(RuntimeError, match="render boom"):
                scaffold_workload("http", "broken-app", tmp_path)
        assert not target.exists()

    def test_scaffold_refuses_existing_directory(self, tmp_path: Path) -> None:
        (tmp_path / "existing-app").mkdir()
        with pytest.raises(FileExistsError, match="already exists"):
            scaffold_workload("http", "existing-app", tmp_path)

    @pytest.mark.parametrize(
        "bad_name",
        ["a", "MyApp", "1app", "app-", "-app", "app_1", "a" + "0" * 62 + "z", "", "app\n"],
    )
    def test_scaffold_rejects_invalid_names(self, tmp_path: Path, bad_name: str) -> None:
        with pytest.raises(ValueError, match="Invalid workload name"):
            scaffold_workload("http", bad_name, tmp_path)

    def test_scaffold_rejects_invalid_workload_type(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Invalid workload type"):
            scaffold_workload("worker", "my-app", tmp_path)  # type: ignore[arg-type]


class TestRunner:
    """Tests for run_dev() and run_build_dry_run()."""

    def test_run_dev_http_env_port_and_secret_warnings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: http\n"
            "name: my-api\n"
            "port: 9090\n"
            "env:\n"
            '  LOG_LEVEL: "debug"\n'
            "secrets:\n"
            "  - SET_SECRET\n"
            "  - EMPTY_SECRET\n"
            "  - MISSING_SECRET\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("SET_SECRET", "present")
        monkeypatch.setenv("EMPTY_SECRET", "")
        monkeypatch.delenv("MISSING_SECRET", raising=False)

        with patch("geronimo.cli.runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            rc = run_dev(tmp_path)

        assert rc == 0
        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        assert cmd == [
            "uv",
            "run",
            "uvicorn",
            "src.app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
        ]
        env = mock_run.call_args.kwargs["env"]
        assert env["LOG_LEVEL"] == "debug"
        assert env["PORT"] == "9090"
        assert mock_run.call_args.kwargs["cwd"] == tmp_path

        stderr = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
        assert "MISSING_SECRET" in stderr
        assert "EMPTY_SECRET" in stderr
        assert "SET_SECRET" not in stderr

    def test_run_dev_mcp_batch_and_spa_commands(self, tmp_path: Path) -> None:
        cases = [
            (
                'schema_version: "2"\ntype: mcp\nname: my-mcp\nport: 8081\n',
                ["uv", "run", "uvicorn", "src.server:app", "--reload", "--host", "0.0.0.0", "--port", "8081"],
                "8081",
            ),
            (
                'schema_version: "2"\ntype: batch\nname: my-job\nentrypoint: python -m src.job\n',
                ["uv", "run", "python", "-m", "src.job", "--dry-run"],
                None,
            ),
            (
                'schema_version: "2"\ntype: spa\nname: my-spa\n',
                ["npm", "run", "dev"],
                None,
            ),
        ]
        for yaml_text, expected_cmd, expected_port in cases:
            (tmp_path / "geronimo.yaml").write_text(yaml_text, encoding="utf-8")
            with patch("geronimo.cli.runner.subprocess.run") as mock_run:
                mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
                assert run_dev(tmp_path) == 0
                assert mock_run.call_args.args[0] == expected_cmd
                if expected_port is not None:
                    assert mock_run.call_args.kwargs["env"]["PORT"] == expected_port

    @pytest.mark.parametrize("workload_type,yaml_extra", [
        ("http", ""),
        ("mcp", ""),
        ("batch", "entrypoint: python -m src.job\n"),
    ])
    def test_build_dry_run_container_exit_codes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        workload_type: str,
        yaml_extra: str,
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/podman.sock")
        (tmp_path / "geronimo.yaml").write_text(
            f'schema_version: "2"\ntype: {workload_type}\nname: my-app\n{yaml_extra}',
            encoding="utf-8",
        )

        # Missing podman -> exit 2
        with patch("geronimo.cli.runner.shutil.which", return_value=None) as mock_which:
            assert run_build_dry_run(tmp_path) == 2
            mock_which.assert_called_once_with("podman")
        assert "'podman'" in capsys.readouterr().err

        # Success -> exit 0
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/podman"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            assert run_build_dry_run(tmp_path) == 0
            mock_run.assert_called_once()
            assert mock_run.call_args.args[0] == [
                "podman",
                "build",
                "-t",
                "geronimo-dryrun-my-app:local",
                ".",
            ]
            assert mock_run.call_args.kwargs["cwd"] == tmp_path
            assert mock_run.call_args.kwargs["check"] is False
            assert (
                mock_run.call_args.kwargs["env"]["DOCKER_HOST"]
                == "unix:///tmp/podman.sock"
            )

        # Failure -> exit 1 (even if subprocess returned e.g. 125)
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/podman"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=125)
            assert run_build_dry_run(tmp_path) == 1

    def test_build_dry_run_container_cli_override(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("CONTAINER_CLI", "docker")
        monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/docker.sock")
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: http\nname: my-app\n',
            encoding="utf-8",
        )

        # Missing overridden CLI -> exit 2 naming docker
        with patch("geronimo.cli.runner.shutil.which", return_value=None) as mock_which:
            assert run_build_dry_run(tmp_path) == 2
            mock_which.assert_called_once_with("docker")
        assert "'docker'" in capsys.readouterr().err

        # Uses overridden CLI and passes DOCKER_HOST through
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/docker"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            assert run_build_dry_run(tmp_path) == 0
            mock_run.assert_called_once()
            assert mock_run.call_args.args[0] == [
                "docker",
                "build",
                "-t",
                "geronimo-dryrun-my-app:local",
                ".",
            ]
            assert (
                mock_run.call_args.kwargs["env"]["DOCKER_HOST"]
                == "unix:///tmp/docker.sock"
            )

    def test_build_dry_run_container_custom_dockerfile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINER_CLI", raising=False)
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: http\nname: my-app\ndockerfile: docker/Dockerfile.prod\n',
            encoding="utf-8",
        )
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/podman"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            assert run_build_dry_run(tmp_path) == 0
            mock_run.assert_called_once()
            assert mock_run.call_args.args[0] == [
                "podman",
                "build",
                "-f",
                "docker/Dockerfile.prod",
                "-t",
                "geronimo-dryrun-my-app:local",
                ".",
            ]
            assert mock_run.call_args.kwargs["cwd"] == tmp_path
            assert mock_run.call_args.kwargs["check"] is False

    def test_build_dry_run_spa_exit_codes(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: spa\n"
            "name: my-ui\n"
            "build_command: npm run build\n"
            "env:\n"
            '  VITE_API_URL: "https://api.example.com"\n',
            encoding="utf-8",
        )

        # Missing npm -> exit 2
        with patch("geronimo.cli.runner.shutil.which", return_value=None):
            assert run_build_dry_run(tmp_path) == 2

        # Success -> exit 0 and injects manifest.env
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/npm"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            assert run_build_dry_run(tmp_path) == 0
            assert mock_run.call_args.args[0] == ["npm", "run", "build"]
            assert mock_run.call_args.kwargs["cwd"] == tmp_path
            assert mock_run.call_args.kwargs["check"] is False
            assert mock_run.call_args.kwargs["env"]["VITE_API_URL"] == "https://api.example.com"

        # Failure -> exit 1
        with (
            patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/npm"),
            patch("geronimo.cli.runner.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=2)
            assert run_build_dry_run(tmp_path) == 1


class TestHarnessCLI:
    """End-to-end Typer CLI tests for init, dev, and build --dry-run."""

    runner = CliRunner()

    @pytest.mark.parametrize("workload_type", ["http", "batch", "mcp", "spa"])
    def test_cli_init_all_types(self, tmp_path: Path, workload_type: str) -> None:
        name = f"cli-{workload_type}"
        result = self.runner.invoke(
            app, ["init", workload_type, name, "--output", str(tmp_path)]
        )
        assert result.exit_code == 0, result.output
        manifest = load_manifest(tmp_path / name / "geronimo.yaml")
        assert manifest.name == name

    def test_cli_init_duplicate_exits_1(self, tmp_path: Path) -> None:
        (tmp_path / "dup-app").mkdir()
        result = self.runner.invoke(
            app, ["init", "http", "dup-app", "--output", str(tmp_path)]
        )
        assert result.exit_code == 1
        assert "already exists" in result.output

    def test_cli_init_invalid_name_exits_1(self, tmp_path: Path) -> None:
        result = self.runner.invoke(
            app, ["init", "http", "Bad_Name", "--output", str(tmp_path)]
        )
        assert result.exit_code == 1
        assert "Invalid workload name" in result.output

    def test_cli_dev_invokes_runner(self, tmp_path: Path) -> None:
        with patch("geronimo.cli.main.run_dev", return_value=0) as mock_dev:
            result = self.runner.invoke(app, ["dev", "--path", str(tmp_path)])
        assert result.exit_code == 0
        mock_dev.assert_called_once_with(tmp_path)

    def test_cli_dev_missing_manifest_exits_1(self, tmp_path: Path) -> None:
        result = self.runner.invoke(app, ["dev", "--path", str(tmp_path)])
        assert result.exit_code == 1
        assert "Error" in result.output

    @pytest.mark.parametrize("exit_code", [0, 1, 2])
    def test_cli_build_dry_run_propagates_exit_codes(
        self, tmp_path: Path, exit_code: int
    ) -> None:
        with patch("geronimo.cli.main.run_build_dry_run", return_value=exit_code) as mock_build:
            result = self.runner.invoke(
                app, ["build", "--dry-run", "--path", str(tmp_path)]
            )
        assert result.exit_code == exit_code
        mock_build.assert_called_once_with(tmp_path)

    def test_cli_build_requires_dry_run(self, tmp_path: Path) -> None:
        result = self.runner.invoke(app, ["build", "--path", str(tmp_path)])
        assert result.exit_code == 1
        assert "--dry-run" in result.output

    def test_cli_build_unbalanced_quotes_exits_1(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: spa\n"
            "name: bad-cmd\n"
            "build_command: \"npm run 'unclosed\"\n",
            encoding="utf-8",
        )
        with patch("geronimo.cli.runner.shutil.which", return_value="/usr/bin/npm"):
            result = self.runner.invoke(
                app, ["build", "--dry-run", "--path", str(tmp_path)]
            )
        assert result.exit_code == 1
        assert "Error" in result.output
