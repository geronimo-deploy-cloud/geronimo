"""Runtime contract probe for batch job workloads."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

from geronimo.contracts import BatchManifest
from geronimo.sensors.base import SensorInfraError, Violation
from geronimo.sensors.docker_runtime import (
    container_unavailable_message,
    remove_container_force,
    resolve_container_cli,
)

DEFAULT_RUNTIME_TIMEOUT_SECONDS = 20.0

_EXCLUDED_SCAN_DIRS = frozenset(
    {
        "tests",
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "dist",
        ".pytest_cache",
    }
)
_HARDCODED_LOCAL_PATH_RE = re.compile(r"(?:/Users/|/home/|[Cc]:\\)")
_STRING_LITERAL_RE = re.compile(r"""(['"])((?:\\.|(?!\1).)*)\1""")


def _truncate_output(output: str, limit: int = 400) -> str:
    detail = output.strip()
    if len(detail) > limit:
        return detail[:limit] + "..."
    return detail


def _scan_hardcoded_local_paths(workload_dir: Path) -> tuple[list[Violation], int]:
    """Scan workload Python files (excluding ``tests/``) for hardcoded local paths."""
    root = Path(workload_dir).resolve()
    py_files: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_SCAN_DIRS)
        base = Path(dirpath)
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            file_path = base / filename
            if not file_path.is_file():
                continue
            rel_path = file_path.relative_to(root).as_posix()
            py_files.append((rel_path, file_path))

    py_files.sort(key=lambda item: item[0])

    violations: list[Violation] = []
    for rel_path, file_path in py_files:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(source, filename=rel_path)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and _HARDCODED_LOCAL_PATH_RE.search(node.value)
                ):
                    violations.append(
                        Violation(
                            code="BATCH_HARDCODED_LOCAL_PATH",
                            severity="error",
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                "Hardcoded developer filesystem path found in "
                                f"string literal: {node.value!r}."
                            ),
                            remediation=(
                                "Replace hardcoded local paths (/Users/, /home/, C:\\) "
                                "with environment variables, CLI arguments, or relative paths."
                            ),
                            example='data_dir = Path(os.environ["DATA_DIR"])',
                        )
                    )
        except SyntaxError:
            for line_no, line in enumerate(source.splitlines(), start=1):
                for match in _STRING_LITERAL_RE.finditer(line):
                    literal = match.group(2)
                    if _HARDCODED_LOCAL_PATH_RE.search(literal):
                        violations.append(
                            Violation(
                                code="BATCH_HARDCODED_LOCAL_PATH",
                                severity="error",
                                file=rel_path,
                                line=line_no,
                                message=(
                                    "Hardcoded developer filesystem path found in "
                                    f"string literal: {literal!r}."
                                ),
                                remediation=(
                                    "Replace hardcoded local paths (/Users/, /home/, C:\\) "
                                    "with environment variables, CLI arguments, or relative paths."
                                ),
                                example='data_dir = Path(os.environ["DATA_DIR"])',
                            )
                        )

    return violations, 0 if violations else 1


def _has_structured_json_log(output: str) -> bool:
    """Return True if at least one non-empty line parses as a JSON dict."""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return True
    return False


def probe_batch(
    workload_dir: Path,
    tag: str,
    manifest: BatchManifest,
    *,
    timeout_seconds: float = DEFAULT_RUNTIME_TIMEOUT_SECONDS,
) -> tuple[list[Violation], int]:
    """Validate a batch workload image via local path scan and ``--dry-run``."""
    violations, passed = _scan_hardcoded_local_paths(Path(workload_dir))

    cli = resolve_container_cli()
    container_name = f"geronimo-batch-{uuid.uuid4().hex[:12]}"
    cmd = [cli, "run", "--rm", "--user", "1000:1000", "--name", container_name]
    for key, value in manifest.env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend([tag, "--dry-run"])

    try:
        result = subprocess.run(
            cmd,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SensorInfraError(container_unavailable_message(cli)) from exc
    except subprocess.TimeoutExpired:
        remove_container_force(container_name)
        violations.append(
            Violation(
                code="BATCH_DRY_RUN_FAILED",
                severity="error",
                file=manifest.entrypoint,
                line=None,
                message=(
                    f"Batch dry-run timed out after {timeout_seconds:.0f}s."
                ),
                remediation=(
                    "Ensure the batch entrypoint supports --dry-run and exits 0 "
                    f"within {timeout_seconds:.0f}s without external side effects."
                ),
                example='parser.add_argument("--dry-run", action="store_true")',
            )
        )
        return violations, passed

    if result.returncode != 0:
        detail = _truncate_output(result.stderr or result.stdout or "")
        msg = f"Batch dry-run exited with code {result.returncode}."
        if detail:
            msg = f"{msg} Output: {detail}"
        violations.append(
            Violation(
                code="BATCH_DRY_RUN_FAILED",
                severity="error",
                file=manifest.entrypoint,
                line=None,
                message=msg,
                remediation=(
                    "Ensure the container supports `--dry-run` and exits with "
                    "status code 0 under UID/GID 1000:1000."
                ),
                example='print(json.dumps({"level": "INFO", "status": "ok"}), flush=True)',
            )
        )
        return violations, passed

    passed += 1

    combined_output = f"{result.stdout or ''}\n{result.stderr or ''}"
    if _has_structured_json_log(combined_output):
        passed += 1
    else:
        violations.append(
            Violation(
                code="BATCH_UNSTRUCTURED_LOGS",
                severity="warning",
                file=manifest.entrypoint,
                line=None,
                message=(
                    "Batch dry-run did not emit any structured JSON object log lines."
                ),
                remediation=(
                    "Emit at least one JSON-formatted log line per run (e.g. via "
                    "json.dumps) for structured cloud logging."
                ),
                example='print(json.dumps({"level": "INFO", "event": "dry_run_ok"}), flush=True)',
            )
        )

    return violations, passed
