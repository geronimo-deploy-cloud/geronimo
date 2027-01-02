"""Validation runner (static + optional Docker runtime) and validation_hash."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal
import uuid

from geronimo.contracts import BatchManifest, HttpManifest, McpManifest, SpaManifest
from geronimo.sensors.base import ValidationReport, Violation
from geronimo.sensors.batch_probe import probe_batch
from geronimo.sensors.container import validate_container
from geronimo.sensors.docker_runtime import (
    build_ephemeral_image,
    check_image_size,
    ensure_docker_available,
    resolve_container_cli,
    run_container_context,
)
from geronimo.sensors.http_probe import probe_http
from geronimo.sensors.knowledge import validate_knowledge
from geronimo.sensors.manifest import validate_manifest
from geronimo.sensors.mcp_probe import probe_mcp
from geronimo.sensors.spa_probe import validate_spa

RUNTIME_TIMEOUT_SECONDS = 20.0

EXCLUDED_HASH_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "dist",
        ".pytest_cache",
    }
)


def compute_validation_hash(workload_dir: Path) -> str:
    """Compute a deterministic SHA-256 hex digest over ``workload_dir``.

    Walks ``workload_dir`` in sorted POSIX relative-path order while excluding
    common build/cache/VCS directories, updating SHA-256 with
    ``rel_path + "\\0" + file_bytes`` for each regular file.
    """
    root = Path(workload_dir).resolve()
    files: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_HASH_DIRS)
        base = Path(dirpath)
        for filename in filenames:
            file_path = base / filename
            if not file_path.is_file():
                continue
            rel_path = file_path.relative_to(root).as_posix()
            files.append((rel_path, file_path))

    files.sort(key=lambda item: item[0])

    digest = hashlib.sha256()
    for rel_path, file_path in files:
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())

    return digest.hexdigest()


def _run_runtime_probe(
    root: Path,
    manifest: HttpManifest | McpManifest | BatchManifest,
) -> tuple[list[Violation], int]:
    """Build an ephemeral container image and execute the workload's runtime probe."""
    ensure_docker_available()
    cli = resolve_container_cli()

    tag = f"geronimo-validate-{manifest.name}:{uuid.uuid4().hex[:12]}"
    try:
        size_bytes = build_ephemeral_image(root, manifest.dockerfile, tag)
    except RuntimeError as exc:
        return (
            [
                Violation(
                    code="CONTAINER_BUILD_FAILED",
                    severity="error",
                    file=manifest.dockerfile,
                    line=None,
                    message=str(exc),
                    remediation=(
                        f"Fix the container build error and verify "
                        f"`{cli} build -f {manifest.dockerfile} .` succeeds locally."
                    ),
                    example=f"{cli} build -f {manifest.dockerfile} -t {manifest.name}:local .",
                )
            ],
            0,
        )

    violations: list[Violation] = []
    passed = 0

    size_violations = check_image_size(size_bytes, manifest.dockerfile)
    if size_violations:
        violations.extend(size_violations)
    else:
        passed += 1

    try:
        if isinstance(manifest, HttpManifest):
            with run_container_context(tag, manifest.port, manifest.env) as base_url:
                r_violations, r_passed = probe_http(
                    base_url,
                    manifest,
                    timeout_seconds=RUNTIME_TIMEOUT_SECONDS,
                )
        elif isinstance(manifest, McpManifest):
            with run_container_context(tag, manifest.port, manifest.env) as base_url:
                r_violations, r_passed = probe_mcp(
                    base_url,
                    manifest,
                    timeout_seconds=RUNTIME_TIMEOUT_SECONDS,
                )
        else:
            r_violations, r_passed = probe_batch(
                root,
                tag,
                manifest,
                timeout_seconds=RUNTIME_TIMEOUT_SECONDS,
            )
    except RuntimeError as exc:
        violations.append(
            Violation(
                code="CONTAINER_RUN_FAILED",
                severity="error",
                file=manifest.dockerfile,
                line=None,
                message=str(exc),
                remediation=(
                    "Ensure the container starts cleanly as UID/GID 1000:1000 "
                    "and does not exit immediately on boot."
                ),
                example=f"{cli} run --rm --user 1000:1000 {tag}",
            )
        )
        return violations, passed

    violations.extend(r_violations)
    passed += r_passed
    return violations, passed


def run_validation(
    workload_dir: Path,
    *,
    runtime: bool = False,
) -> ValidationReport:
    """Run static sensors and optional Docker runtime probes against ``workload_dir``."""
    root = Path(workload_dir)
    manifest, manifest_violations, passed, workload_name, workload_type = (
        validate_manifest(root)
    )
    violations: list[Violation] = list(manifest_violations)

    manifest_ok = manifest is not None and not any(
        v.severity == "error" for v in manifest_violations
    )
    if manifest_ok and manifest is not None:
        if isinstance(manifest, (HttpManifest, McpManifest, BatchManifest)):
            c_violations, c_passed = validate_container(root, manifest)
            violations.extend(c_violations)
            passed += c_passed
        elif isinstance(manifest, SpaManifest):
            s_violations, s_passed = validate_spa(root, manifest)
            violations.extend(s_violations)
            passed += s_passed

        if (root / "knowledge").is_dir():
            k_violations, k_passed = validate_knowledge(root)
            violations.extend(k_violations)
            passed += k_passed

    error_count = sum(1 for v in violations if v.severity == "error")
    if (
        runtime
        and error_count == 0
        and manifest is not None
        and isinstance(manifest, (HttpManifest, McpManifest, BatchManifest))
    ):
        r_violations, r_passed = _run_runtime_probe(root, manifest)
        violations.extend(r_violations)
        passed += r_passed
        error_count = sum(1 for v in violations if v.severity == "error")

    status: Literal["passed", "failed"] = "passed" if error_count == 0 else "failed"
    validation_hash = compute_validation_hash(root) if error_count == 0 else None

    return ValidationReport(
        status=status,
        validation_hash=validation_hash,
        workload=workload_name,
        type=workload_type,
        passed=passed,
        failed=error_count,
        violations=violations,
    )


def run_static_validation(workload_dir: Path) -> ValidationReport:
    """Run all applicable static sensors against ``workload_dir``."""
    return run_validation(workload_dir, runtime=False)
