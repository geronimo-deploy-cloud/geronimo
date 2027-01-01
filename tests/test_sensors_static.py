"""Tests for static validation sensors, remediation JSON, and validation_hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from geronimo.cli.main import app
from geronimo.cli.scaffold import scaffold_workload
from geronimo.contracts import HttpManifest, SpaManifest
from geronimo.sensors import (
    SensorInfraError,
    ValidationReport,
    compute_validation_hash,
    run_static_validation,
)
from geronimo.sensors.container import validate_container
from geronimo.sensors.knowledge import validate_knowledge
from geronimo.sensors.manifest import validate_manifest
from geronimo.sensors.spa_probe import validate_spa

runner = CliRunner()
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _write_minimal_http(
    root: Path,
    manifest: str | None = None,
    dockerfile: str | None = None,
    dockerignore: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "geronimo.yaml").write_text(
        manifest
        if manifest is not None
        else (
            'schema_version: "2"\n'
            "type: http\n"
            "name: sample-http\n"
            "port: 8080\n"
        ),
        encoding="utf-8",
    )
    (root / "Dockerfile").write_text(
        dockerfile
        if dockerfile is not None
        else (
            "FROM python:3.11.11-slim\n"
            "USER 1000:1000\n"
            'CMD ["python", "-m", "http.server"]\n'
        ),
        encoding="utf-8",
    )
    (root / ".dockerignore").write_text(
        dockerignore if dockerignore is not None else ".venv\n.git\n.env\n",
        encoding="utf-8",
    )
    return root


def _write_minimal_spa(root: Path, manifest: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "geronimo.yaml").write_text(
        manifest
        if manifest is not None
        else (
            'schema_version: "2"\n'
            "type: spa\n"
            "name: sample-spa\n"
            "build_command: npm run build\n"
            "build_dir: dist\n"
            "api_url_env_var: VITE_API_URL\n"
        ),
        encoding="utf-8",
    )
    return root


def _fake_completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=["npm", "run", "build"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class TestValidationHash:
    """Tests for compute_validation_hash() determinism and exclusions."""

    def test_hash_matches_spec_and_excludes_ignored_dirs(self, tmp_path: Path) -> None:
        root = tmp_path / "wk"
        root.mkdir()
        (root / "b.txt").write_bytes(b"bravo")
        sub = root / "src"
        sub.mkdir()
        (sub / "a.py").write_bytes(b"alpha")

        # Excluded directories should not affect the hash
        for excluded in (
            ".git",
            ".venv",
            "__pycache__",
            "node_modules",
            "dist",
            ".pytest_cache",
        ):
            d = root / excluded
            d.mkdir()
            (d / "noise.txt").write_bytes(b"ignore-me")

        expected = hashlib.sha256()
        for rel, content in [("b.txt", b"bravo"), ("src/a.py", b"alpha")]:
            expected.update(rel.encode("utf-8"))
            expected.update(b"\0")
            expected.update(content)

        digest = compute_validation_hash(root)
        assert len(digest) == 64
        assert digest == expected.hexdigest()
        assert digest == compute_validation_hash(root)

        # Mutating an included file changes the hash
        (root / "b.txt").write_bytes(b"bravo-2")
        assert compute_validation_hash(root) != digest


class TestManifestSensor:
    """Tests for src/geronimo/sensors/manifest.py."""

    def test_manifest_missing(self, tmp_path: Path) -> None:
        manifest, violations, passed, _, _ = validate_manifest(tmp_path)
        assert manifest is None
        assert passed == 0
        assert [v.code for v in violations] == ["MANIFEST_MISSING"]
        assert violations[0].remediation
        assert violations[0].example

    def test_manifest_invalid_yaml(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text("name: [unclosed\n", encoding="utf-8")
        manifest, violations, _, _, _ = validate_manifest(tmp_path)
        assert manifest is None
        assert [v.code for v in violations] == ["MANIFEST_INVALID_YAML"]
        assert violations[0].remediation

    def test_manifest_schema_error(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\ntype: http\nname: INVALID_NAME\n',
            encoding="utf-8",
        )
        manifest, violations, _, _, _ = validate_manifest(tmp_path)
        assert manifest is None
        assert any(v.code == "MANIFEST_SCHEMA_ERROR" for v in violations)
        assert all(v.remediation for v in violations)

    @pytest.mark.parametrize(
        "resources_block",
        [
            "  cpu: 8000m\n",
            "  memory: 16Gi\n",
            "  min_replicas: 2\n  max_replicas: 1\n",
            "  max_replicas: 10\n",
        ],
    )
    def test_manifest_resource_limit(
        self, tmp_path: Path, resources_block: str
    ) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: http\n"
            "name: bad-resources\n"
            "resources:\n"
            f"{resources_block}",
            encoding="utf-8",
        )
        manifest, violations, _, _, _ = validate_manifest(tmp_path)
        assert manifest is None
        assert any(v.code == "MANIFEST_RESOURCE_LIMIT" for v in violations)
        assert all(v.remediation for v in violations)

    def test_manifest_secret_plaintext_in_env_and_prefix(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: http\n"
            "name: leaky-service\n"
            "env:\n"
            "  OPENAI_API_KEY: super-secret-value\n"
            "  CUSTOM_FIELD: ghp_1234567890abcdef\n"
            "  LOG_LEVEL: info\n",
            encoding="utf-8",
        )
        manifest, violations, _, _, _ = validate_manifest(tmp_path)
        assert manifest is not None
        assert [v.code for v in violations] == [
            "MANIFEST_SECRET_PLAINTEXT",
            "MANIFEST_SECRET_PLAINTEXT",
        ]
        assert all(v.remediation for v in violations)

    def test_manifest_secret_plaintext_in_secrets_list(self, tmp_path: Path) -> None:
        (tmp_path / "geronimo.yaml").write_text(
            'schema_version: "2"\n'
            "type: http\n"
            "name: leaky-list\n"
            "secrets:\n"
            "  - DB_PASSWORD=hunter2\n",
            encoding="utf-8",
        )
        manifest, violations, _, _, _ = validate_manifest(tmp_path)
        assert manifest is None
        assert [v.code for v in violations] == ["MANIFEST_SECRET_PLAINTEXT"]
        assert violations[0].line == 5
        assert violations[0].remediation


class TestContainerSensor:
    """Tests for src/geronimo/sensors/container.py."""

    def test_missing_dockerfile_and_dockerignore(self, tmp_path: Path) -> None:
        manifest = HttpManifest(name="svc")
        violations, passed = validate_container(tmp_path, manifest)
        assert passed == 0
        codes = {v.code for v in violations}
        assert codes == {"CONTAINER_MISSING_DOCKERFILE", "CONTAINER_MISSING_DOCKERIGNORE"}

    def test_unpinned_base_image_and_root_user_line_numbers(
        self, tmp_path: Path
    ) -> None:
        _write_minimal_http(
            tmp_path,
            dockerfile=(
                "# header comment\n"
                "FROM python:latest\n"
                "FROM alpine\n"
                "USER root\n"
            ),
        )
        manifest = HttpManifest(name="svc")
        violations, _ = validate_container(tmp_path, manifest)
        unpinned = [v for v in violations if v.code == "CONTAINER_UNPINNED_BASE_IMAGE"]
        assert [v.line for v in unpinned] == [2, 3]
        root_user = [v for v in violations if v.code == "CONTAINER_ROOT_USER"]
        assert len(root_user) == 1
        assert root_user[0].line == 4

    def test_missing_user_in_final_stage_and_digest_allowed(
        self, tmp_path: Path
    ) -> None:
        _write_minimal_http(
            tmp_path,
            dockerfile=(
                "FROM python:3.11.11-slim AS builder\n"
                "USER 1000:1000\n"
                "FROM python@sha256:0123456789abcdef\n"
                "COPY --from=builder /app /app\n"
            ),
        )
        manifest = HttpManifest(name="svc")
        violations, _ = validate_container(tmp_path, manifest)
        assert [v.code for v in violations] == ["CONTAINER_ROOT_USER"]
        assert violations[0].line is None

    def test_dockerignore_incomplete_and_negated_env(self, tmp_path: Path) -> None:
        _write_minimal_http(
            tmp_path,
            dockerignore=".venv\n.env\n!.env\n",
        )
        manifest = HttpManifest(name="svc")
        violations, _ = validate_container(tmp_path, manifest)
        assert [v.code for v in violations] == ["CONTAINER_DOCKERIGNORE_INCOMPLETE"]
        assert ".git" in violations[0].message
        assert ".env" in violations[0].message

    def test_valid_multistage_container(self, tmp_path: Path) -> None:
        _write_minimal_http(
            tmp_path,
            dockerfile=(
                "FROM python:3.11.11-slim AS builder\n"
                "FROM builder\n"
                "USER 1000:1000\n"
            ),
        )
        manifest = HttpManifest(name="svc")
        violations, passed = validate_container(tmp_path, manifest)
        assert violations == []
        assert passed == 3


class TestSpaProbeSensor:
    """Tests for src/geronimo/sensors/spa_probe.py."""

    def test_missing_build_binary_raises_infra_error(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        manifest = SpaManifest(name="web", build_command="nonexistent-npm-bin build")
        with pytest.raises(SensorInfraError, match="nonexistent-npm-bin"):
            validate_spa(tmp_path, manifest)

    def test_build_failure_emits_spa_build_failed(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        manifest = SpaManifest(name="web")
        with (
            patch("geronimo.sensors.spa_probe.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "geronimo.sensors.spa_probe.subprocess.run",
                return_value=_fake_completed(returncode=1, stderr="vite error"),
            ),
        ):
            violations, _ = validate_spa(tmp_path, manifest)
        assert [v.code for v in violations] == ["SPA_BUILD_FAILED"]
        assert "vite error" in violations[0].message

    def test_missing_index_html(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        (tmp_path / "dist").mkdir()
        manifest = SpaManifest(name="web")
        with (
            patch("geronimo.sensors.spa_probe.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "geronimo.sensors.spa_probe.subprocess.run",
                return_value=_fake_completed(returncode=0),
            ),
        ):
            violations, _ = validate_spa(tmp_path, manifest)
        assert [v.code for v in violations] == ["SPA_MISSING_INDEX_HTML"]

    def test_hardcoded_localhost_detected(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        dist = tmp_path / "dist"
        dist.mkdir()
        (dist / "index.html").write_text(
            '<html>\n<script src="http://127.0.0.1:8080/app.js"></script>\n</html>\n',
            encoding="utf-8",
        )
        (dist / "bundle.js").write_text(
            'const url = "http://localhost:8000/predict";\n',
            encoding="utf-8",
        )
        manifest = SpaManifest(name="web")
        with (
            patch("geronimo.sensors.spa_probe.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "geronimo.sensors.spa_probe.subprocess.run",
                return_value=_fake_completed(returncode=0),
            ),
        ):
            violations, _ = validate_spa(tmp_path, manifest)
        assert [v.code for v in violations] == [
            "SPA_HARDCODED_LOCALHOST",
            "SPA_HARDCODED_LOCALHOST",
        ]
        assert {(v.file, v.line) for v in violations} == {
            ("dist/bundle.js", 1),
            ("dist/index.html", 2),
        }

    def test_clean_spa_build_passes(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        dist = tmp_path / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("<html><body>ok</body></html>\n", encoding="utf-8")
        (dist / "bundle.js").write_text('const api = "";\n', encoding="utf-8")
        manifest = SpaManifest(name="web")
        with (
            patch("geronimo.sensors.spa_probe.shutil.which", return_value="/usr/bin/npm"),
            patch(
                "geronimo.sensors.spa_probe.subprocess.run",
                return_value=_fake_completed(returncode=0),
            ),
        ):
            violations, passed = validate_spa(tmp_path, manifest)
        assert violations == []
        assert passed == 3


class TestKnowledgeSensor:
    """Tests for src/geronimo/sensors/knowledge.py."""

    def test_missing_frontmatter_and_type(self, tmp_path: Path) -> None:
        kdir = tmp_path / "knowledge"
        kdir.mkdir()
        (kdir / "no_fm.md").write_text("# No frontmatter\n", encoding="utf-8")
        (kdir / "bad_yaml.md").write_text(
            "---\ntitle: [broken\n---\n# Bad\n", encoding="utf-8"
        )
        (kdir / "no_type.md").write_text(
            "---\ntitle: Missing Type\n---\n# Body\n", encoding="utf-8"
        )
        (kdir / "empty_type.md").write_text(
            "---\ntype: '   '\n---\n# Body\n", encoding="utf-8"
        )

        violations, _ = validate_knowledge(tmp_path)
        by_file = {v.file: v.code for v in violations}
        assert by_file == {
            "knowledge/no_fm.md": "OKF_MISSING_FRONTMATTER",
            "knowledge/bad_yaml.md": "OKF_MISSING_FRONTMATTER",
            "knowledge/no_type.md": "OKF_MISSING_TYPE",
            "knowledge/empty_type.md": "OKF_MISSING_TYPE",
        }
        assert all(v.remediation for v in violations)

    def test_relative_links_and_ignored_targets(self, tmp_path: Path) -> None:
        kdir = tmp_path / "knowledge"
        kdir.mkdir()
        (tmp_path / "README.md").write_text("# Root\n", encoding="utf-8")
        (kdir / "exists.md").write_text(
            "---\ntype: note\n---\n# Exists\n", encoding="utf-8"
        )
        (kdir / "index.md").write_text(
            "---\n"
            "type: overview\n"
            "---\n"
            "[ok](./exists.md#top)\n"
            "[root](../README.md)\n"
            "[ext](https://example.com)\n"
            "[http](http://example.com)\n"
            "[mail](mailto:test@example.com)\n"
            "[anchor](#section)\n"
            "`[inline](./ignored.md)`\n"
            "```md\n"
            "[fenced](./also-ignored.md)\n"
            "```\n"
            "[broken](./missing.md)\n"
            "[broken-parent](../nope.md)\n",
            encoding="utf-8",
        )

        violations, _ = validate_knowledge(tmp_path)
        assert [v.code for v in violations] == ["OKF_BROKEN_LINK", "OKF_BROKEN_LINK"]
        assert [v.line for v in violations] == [14, 15]

    def test_knowledge_dir_absent_is_skipped(self, tmp_path: Path) -> None:
        _write_minimal_http(tmp_path)
        report = run_static_validation(tmp_path)
        assert report.status == "passed"
        assert report.violations == []


class TestCliAndTemplates:
    """Tests for `geronimo validate` CLI and scaffolded starter templates."""

    @pytest.mark.parametrize("workload_type", ["http", "mcp", "batch"])
    def test_starter_container_templates_pass_json(
        self, tmp_path: Path, workload_type: str
    ) -> None:
        target = scaffold_workload(workload_type, f"demo-{workload_type}", tmp_path)  # type: ignore[arg-type]
        start = time.monotonic()
        result = runner.invoke(
            app, ["validate", "--path", str(target), "--format", "json"]
        )
        elapsed = time.monotonic() - start

        assert elapsed < 5.0
        assert result.exit_code == 0, result.stdout
        assert not ANSI_RE.search(result.stdout)

        payload = json.loads(result.stdout)
        assert set(payload.keys()) == {
            "status",
            "validation_hash",
            "workload",
            "type",
            "passed",
            "failed",
            "violations",
        }
        assert payload["status"] == "passed"
        assert payload["type"] == workload_type
        assert payload["failed"] == 0
        assert payload["violations"] == []
        assert len(payload["validation_hash"]) == 64
        assert payload["validation_hash"] == compute_validation_hash(target)

    def test_starter_spa_template_passes_with_mocked_build(
        self, tmp_path: Path
    ) -> None:
        target = scaffold_workload("spa", "demo-spa", tmp_path)

        def fake_run(cmd, cwd, env, capture_output, text, check):
            dist = Path(cwd) / "dist"
            dist.mkdir(exist_ok=True)
            (dist / "index.html").write_text("<html></html>\n", encoding="utf-8")
            return _fake_completed(returncode=0)

        with (
            patch("geronimo.sensors.spa_probe.shutil.which", return_value="/usr/bin/npm"),
            patch("geronimo.sensors.spa_probe.subprocess.run", side_effect=fake_run),
        ):
            result = runner.invoke(
                app, ["validate", "--path", str(target), "--format", "json"]
            )

        assert result.exit_code == 0, result.stdout
        assert not ANSI_RE.search(result.stdout)
        payload = json.loads(result.stdout)
        assert payload["status"] == "passed"
        assert payload["type"] == "spa"
        assert payload["validation_hash"] == compute_validation_hash(target)

    def test_cli_exit_1_and_null_hash_on_failure(self, tmp_path: Path) -> None:
        _write_minimal_http(tmp_path, dockerfile="FROM python:latest\n")
        result = runner.invoke(
            app, ["validate", "--path", str(tmp_path), "--format", "json"]
        )
        assert result.exit_code == 1
        assert not ANSI_RE.search(result.stdout)

        payload = json.loads(result.stdout)
        report = ValidationReport.model_validate(payload)
        assert report.status == "failed"
        assert report.validation_hash is None
        assert report.failed == len(report.violations)
        for v in payload["violations"]:
            assert set(v.keys()) == {
                "code",
                "severity",
                "file",
                "line",
                "message",
                "remediation",
                "example",
            }
            assert v["remediation"]

    def test_cli_exit_2_on_infra_error_json(self, tmp_path: Path) -> None:
        _write_minimal_spa(tmp_path)
        with patch("geronimo.sensors.spa_probe.shutil.which", return_value=None):
            result = runner.invoke(
                app, ["validate", "--path", str(tmp_path), "--format", "json"]
            )
        assert result.exit_code == 2
        assert not ANSI_RE.search(result.stdout)
        payload = json.loads(result.stdout)
        assert payload["status"] == "infra_error"
        assert "npm" in payload["message"]

    def test_cli_text_format_pass_and_fail(self, tmp_path: Path) -> None:
        _write_minimal_http(tmp_path)
        ok = runner.invoke(
            app, ["validate", "--path", str(tmp_path), "--format", "text"]
        )
        assert ok.exit_code == 0
        assert "passed" in ok.stdout.lower()

        (tmp_path / "Dockerfile").write_text("FROM python:latest\n", encoding="utf-8")
        fail = runner.invoke(
            app, ["validate", "--path", str(tmp_path), "--format", "text"]
        )
        assert fail.exit_code == 1
        assert "CONTAINER_UNPINNED_BASE_IMAGE" in fail.stdout
        assert "CONTAINER_ROOT_USER" in fail.stdout
