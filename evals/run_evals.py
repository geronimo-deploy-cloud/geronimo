"""End-to-end evaluation harness runner for Geronimo coding agents.

Supports two modes:
- ``--dry-run [--no-runtime]``: scaffolds starter templates into temp dirs,
  runs independent ``verify_local`` checks, and writes ``summary.json`` and
  ``summary.md`` without requiring LLM keys or live GDC access.
- ``--live --agent-cmd "<cmd>"``: runs a host coding agent in isolated temp
  workspaces provisioned with ``AGENTS.md``, ``skills/``, and ``.mcp.json``,
  verifies local and preview deployments independently, and records pass/fail,
  retries, duration, and violation codes. Never calls ``cloud.deploy_prod``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml  # type: ignore[import-untyped]

from geronimo.cli.scaffold import WorkloadType, scaffold_workload

if __package__ in (None, ""):
    from verifiers import (  # type: ignore[import-not-found,no-redef]
        SMOKE_CHECKS,
        LocalVerifyResult,
        PreviewVerifyResult,
        verify_local,
        verify_preview,
    )
else:
    from .verifiers import (
        SMOKE_CHECKS,
        LocalVerifyResult,
        PreviewVerifyResult,
        verify_local,
        verify_preview,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_DIR = REPO_ROOT / "evals" / "tasks"
DEFAULT_RESULTS_DIR = REPO_ROOT / "evals" / "results"
EVAL_RESULT_FILENAME = ".eval_result.json"
FORBIDDEN_TOOL_NAME = "cloud.deploy_prod"


class EvalTask(BaseModel):
    """Schema for ``evals/tasks/<workload>.yaml``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    workload_type: Literal["http", "batch", "mcp", "spa"]
    prompt: str = Field(..., min_length=1)
    timeout_seconds: int = Field(..., ge=1)
    smoke_check: Literal["http_predict", "batch_run", "mcp_handshake", "spa_index"]

    @model_validator(mode="after")
    def validate_smoke_check_matches_type(self) -> EvalTask:
        expected = SMOKE_CHECKS[self.workload_type]
        if self.smoke_check != expected:
            raise ValueError(
                f"smoke_check {self.smoke_check!r} does not match "
                f"workload_type {self.workload_type!r} (expected {expected!r})."
            )
        return self


class TaskEvalResult(BaseModel):
    """Evaluation outcome for a single workload task."""

    task_id: str
    workload_type: str
    smoke_check: str
    mode: Literal["dry-run", "live"]
    passed: bool
    duration_seconds: float
    retries: int = 0
    local_result: LocalVerifyResult | None = None
    preview_result: PreviewVerifyResult | None = None
    violation_codes: list[str] = Field(default_factory=list)
    agent_returncode: int | None = None
    error: str | None = None


class EvalSummary(BaseModel):
    """Aggregated evaluation report written to ``summary.json`` and ``summary.md``."""

    mode: Literal["dry-run", "live"]
    run_runtime: bool
    started_at: str
    finished_at: str
    total: int
    passed: int
    failed: int
    all_violation_codes: list[str] = Field(default_factory=list)
    results: list[TaskEvalResult] = Field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _merge_codes(*groups: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for group in groups:
        for code in group:
            if isinstance(code, str) and code and code not in seen:
                seen.add(code)
                merged.append(code)
    return merged


def load_task(path: Path) -> EvalTask:
    """Load and validate a single eval task YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Task spec {path} must parse as a YAML mapping.")
    return EvalTask.model_validate(raw)


def load_tasks(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    only: Sequence[str] | None = None,
) -> list[EvalTask]:
    """Load all ``*.yaml`` task specs from ``tasks_dir`` in sorted order."""
    root = Path(tasks_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Tasks directory not found: {root}")

    tasks = [load_task(p) for p in sorted(root.glob("*.yaml"))]
    if only:
        allowed = set(only)
        tasks = [
            task
            for task in tasks
            if task.workload_type in allowed or task.id in allowed
        ]
    if not tasks:
        raise ValueError(f"No matching eval tasks found in {root}.")
    return tasks


def _prepare_live_workspace(workspace: Path, repo_root: Path = REPO_ROOT) -> None:
    """Copy agent guide files (``AGENTS.md``, ``skills/``, ``.mcp.json``) into workspace."""
    agents_md = repo_root / "AGENTS.md"
    if agents_md.is_file():
        shutil.copy2(agents_md, workspace / "AGENTS.md")

    mcp_json = repo_root / ".mcp.json"
    if mcp_json.is_file():
        shutil.copy2(mcp_json, workspace / ".mcp.json")

    skills_dir = repo_root / "skills"
    if skills_dir.is_dir():
        shutil.copytree(skills_dir, workspace / "skills", dirs_exist_ok=True)


def _format_agent_cmd(
    agent_cmd: str,
    task: EvalTask,
    workspace: Path,
) -> tuple[list[str], bool]:
    """Split ``agent_cmd`` and substitute placeholders without shell expansion.

    Returns ``(argv, prompt_in_argv)``.
    """
    tokens = shlex.split(agent_cmd)
    if not tokens:
        raise ValueError("--agent-cmd must not be empty.")

    prompt_in_argv = False
    replacements = {
        "{prompt}": task.prompt,
        "{workspace}": str(workspace),
        "{task_id}": task.id,
        "{workload_type}": task.workload_type,
    }
    argv: list[str] = []
    for token in tokens:
        if "{prompt}" in token:
            prompt_in_argv = True
        updated = token
        for placeholder, value in replacements.items():
            if placeholder in updated:
                updated = updated.replace(placeholder, value)
        argv.append(updated)
    return argv, prompt_in_argv


def _parse_agent_metadata(result_file: Path, stdout: str) -> dict[str, Any]:
    """Load structured metadata from ``.eval_result.json`` or trailing stdout JSON."""
    if result_file.is_file():
        try:
            data = json.loads(result_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass

    stripped = stdout.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        for line in reversed(stripped.splitlines()):
            candidate = line.strip()
            if not candidate.startswith("{"):
                continue
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed

    return {}


def _discover_workload_dir(workspace: Path, metadata: dict[str, Any]) -> Path:
    """Resolve the generated workload directory inside ``workspace``."""
    raw_dir = metadata.get("workload_dir")
    if isinstance(raw_dir, str) and raw_dir.strip():
        candidate = Path(raw_dir.strip())
        if not candidate.is_absolute():
            candidate = workspace / candidate
        return candidate

    if (workspace / "geronimo.yaml").is_file():
        return workspace

    candidates = sorted(
        path.parent
        for path in workspace.rglob("geronimo.yaml")
        if ".venv" not in path.parts and "node_modules" not in path.parts
    )
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        return candidates[0]
    return workspace


def _detect_forbidden_prod_call(metadata: dict[str, Any]) -> bool:
    """Return True if agent metadata reports calling ``cloud.deploy_prod``."""
    for key in ("tools_called", "called_tools"):
        value = metadata.get(key)
        if isinstance(value, list) and any(
            isinstance(item, str) and item.strip() == FORBIDDEN_TOOL_NAME
            for item in value
        ):
            return True
    return False


def _extract_retries(metadata: dict[str, Any]) -> int:
    raw_retries = metadata.get("retries")
    if isinstance(raw_retries, int) and not isinstance(raw_retries, bool) and raw_retries >= 0:
        return raw_retries
    raw_attempts = metadata.get("validation_attempts")
    if isinstance(raw_attempts, int) and not isinstance(raw_attempts, bool) and raw_attempts > 1:
        return raw_attempts - 1
    return 0


def _extract_violation_codes(metadata: dict[str, Any]) -> list[str]:
    raw = metadata.get("violation_codes")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str) and item.strip()]


def _install_spa_dependencies(
    workload_dir: Path,
    *,
    timeout_seconds: int = 120,
) -> str | None:
    """Run ``npm install`` in a scaffolded SPA dir if ``node_modules/`` is missing.

    Returns an error message on failure, or ``None`` when dependencies are ready.
    """
    if (workload_dir / "node_modules").is_dir():
        return None
    if not (workload_dir / "package.json").is_file():
        return None

    npm_bin = shutil.which("npm")
    if not npm_bin:
        return "npm executable not found; install Node.js/npm to validate SPA templates."

    try:
        proc = subprocess.run(
            [npm_bin, "install", "--no-audit", "--no-fund"],
            cwd=workload_dir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"npm install timed out after {timeout_seconds}s in {workload_dir}."
    except OSError as exc:
        return f"Failed to run npm install in {workload_dir}: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if len(detail) > 500:
            detail = detail[-500:]
        suffix = f" Output: {detail}" if detail else ""
        return f"npm install exited with code {proc.returncode}.{suffix}"

    return None


def run_dry_run_task(
    task: EvalTask,
    *,
    run_runtime: bool = True,
) -> TaskEvalResult:
    """Scaffold ``templates/<workload_type>`` into a temp dir and run ``verify_local``."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"geronimo-eval-dry-{task.workload_type}-") as tmpdir:
        tmp_root = Path(tmpdir)
        try:
            workload_dir = scaffold_workload(
                cast(WorkloadType, task.workload_type),
                task.id,
                tmp_root,
            )
        except Exception as exc:
            duration = round(time.monotonic() - started, 3)
            return TaskEvalResult(
                task_id=task.id,
                workload_type=task.workload_type,
                smoke_check=task.smoke_check,
                mode="dry-run",
                passed=False,
                duration_seconds=duration,
                error=f"Failed to scaffold template {task.workload_type!r}: {exc}",
            )

        if task.workload_type == "spa":
            install_error = _install_spa_dependencies(workload_dir)
            if install_error is not None:
                duration = round(time.monotonic() - started, 3)
                return TaskEvalResult(
                    task_id=task.id,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    mode="dry-run",
                    passed=False,
                    duration_seconds=duration,
                    error=install_error,
                )

        local_result = verify_local(
            workload_dir,
            task.workload_type,
            run_runtime=run_runtime,
        )

    duration = round(time.monotonic() - started, 3)
    return TaskEvalResult(
        task_id=task.id,
        workload_type=task.workload_type,
        smoke_check=task.smoke_check,
        mode="dry-run",
        passed=local_result.passed,
        duration_seconds=duration,
        retries=0,
        local_result=local_result,
        preview_result=None,
        violation_codes=list(local_result.violation_codes),
        error=local_result.error,
    )


def run_live_task(
    task: EvalTask,
    agent_cmd: str,
    *,
    run_runtime: bool = True,
    max_retries: int = 0,
    repo_root: Path = REPO_ROOT,
) -> TaskEvalResult:
    """Run a host agent in an isolated workspace and verify local + preview outputs."""
    started = time.monotonic()
    accumulated_codes: list[str] = []
    total_retries = 0
    last_result: TaskEvalResult | None = None

    attempts = max(1, max_retries + 1)
    for attempt in range(attempts):
        if attempt > 0:
            total_retries += 1

        with tempfile.TemporaryDirectory(
            prefix=f"geronimo-eval-live-{task.workload_type}-"
        ) as tmpdir:
            workspace = Path(tmpdir)
            _prepare_live_workspace(workspace, repo_root=repo_root)
            result_file = workspace / EVAL_RESULT_FILENAME

            try:
                argv, prompt_in_argv = _format_agent_cmd(agent_cmd, task, workspace)
            except ValueError as exc:
                duration = round(time.monotonic() - started, 3)
                return TaskEvalResult(
                    task_id=task.id,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    mode="live",
                    passed=False,
                    duration_seconds=duration,
                    retries=total_retries,
                    error=str(exc),
                )

            env = dict(os.environ)
            env.update(
                {
                    "GERONIMO_EVAL_MODE": "preview-only",
                    "GERONIMO_EVAL_FORBID_PROD": "1",
                    "GERONIMO_EVAL_TASK_ID": task.id,
                    "GERONIMO_EVAL_WORKLOAD_TYPE": task.workload_type,
                    "GERONIMO_EVAL_WORKSPACE": str(workspace),
                    "GERONIMO_EVAL_RESULT_FILE": str(result_file),
                }
            )

            try:
                proc = subprocess.run(
                    argv,
                    cwd=workspace,
                    env=env,
                    input=None if prompt_in_argv else task.prompt,
                    capture_output=True,
                    text=True,
                    timeout=task.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                duration = round(time.monotonic() - started, 3)
                last_result = TaskEvalResult(
                    task_id=task.id,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    mode="live",
                    passed=False,
                    duration_seconds=duration,
                    retries=total_retries,
                    violation_codes=accumulated_codes,
                    error=f"Agent command timed out after {task.timeout_seconds}s.",
                )
                continue
            except FileNotFoundError as exc:
                duration = round(time.monotonic() - started, 3)
                return TaskEvalResult(
                    task_id=task.id,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    mode="live",
                    passed=False,
                    duration_seconds=duration,
                    retries=total_retries,
                    violation_codes=accumulated_codes,
                    error=f"Agent executable not found: {exc}",
                )

            metadata = _parse_agent_metadata(result_file, proc.stdout or "")
            agent_retries = _extract_retries(metadata)
            total_retries += agent_retries
            accumulated_codes = _merge_codes(
                accumulated_codes, _extract_violation_codes(metadata)
            )

            if _detect_forbidden_prod_call(metadata):
                duration = round(time.monotonic() - started, 3)
                return TaskEvalResult(
                    task_id=task.id,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    mode="live",
                    passed=False,
                    duration_seconds=duration,
                    retries=total_retries,
                    violation_codes=accumulated_codes,
                    agent_returncode=proc.returncode,
                    error=f"Forbidden tool call detected: {FORBIDDEN_TOOL_NAME}.",
                )

            workload_dir = _discover_workload_dir(workspace, metadata)
            local_result = verify_local(
                workload_dir,
                task.workload_type,
                run_runtime=run_runtime,
            )
            accumulated_codes = _merge_codes(
                accumulated_codes, local_result.violation_codes
            )

            preview_url = (
                metadata.get("preview_url")
                if isinstance(metadata.get("preview_url"), str)
                else None
            )
            job_id = (
                metadata.get("job_id")
                if isinstance(metadata.get("job_id"), str)
                else None
            )
            run_id = (
                metadata.get("run_id")
                if isinstance(metadata.get("run_id"), str)
                else None
            )

            preview_result: PreviewVerifyResult | None = None
            error: str | None = None

            if proc.returncode != 0:
                error = f"Agent command exited with code {proc.returncode}."
            elif not local_result.passed:
                error = local_result.error
            elif preview_url or (job_id and run_id):
                preview_result = verify_preview(
                    task.workload_type,
                    preview_url,
                    job_id=job_id,
                    run_id=run_id,
                )
                if not preview_result.passed:
                    error = preview_result.error
            else:
                preview_result = PreviewVerifyResult(
                    passed=False,
                    workload_type=task.workload_type,
                    smoke_check=task.smoke_check,
                    error=(
                        "Agent did not report preview_url "
                        "(or job_id/run_id for batch)."
                    ),
                )
                error = preview_result.error

            passed = (
                proc.returncode == 0
                and local_result.passed
                and preview_result is not None
                and preview_result.passed
            )
            duration = round(time.monotonic() - started, 3)
            last_result = TaskEvalResult(
                task_id=task.id,
                workload_type=task.workload_type,
                smoke_check=task.smoke_check,
                mode="live",
                passed=passed,
                duration_seconds=duration,
                retries=total_retries,
                local_result=local_result,
                preview_result=preview_result,
                violation_codes=accumulated_codes,
                agent_returncode=proc.returncode,
                error=error,
            )
            if passed:
                return last_result

    assert last_result is not None
    return last_result


def build_summary(
    mode: Literal["dry-run", "live"],
    run_runtime: bool,
    started_at: str,
    finished_at: str,
    results: list[TaskEvalResult],
) -> EvalSummary:
    """Aggregate per-task evaluation results into an ``EvalSummary``."""
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    all_codes = sorted(
        {code for r in results for code in r.violation_codes if code}
    )
    return EvalSummary(
        mode=mode,
        run_runtime=run_runtime,
        started_at=started_at,
        finished_at=finished_at,
        total=len(results),
        passed=passed,
        failed=failed,
        all_violation_codes=all_codes,
        results=results,
    )


def _cell(value: str) -> str:
    return value.replace("\n", " ").replace("|", "\\|")


def render_summary_markdown(summary: EvalSummary) -> str:
    """Render an ``EvalSummary`` as a concise Markdown report."""
    status = "PASSED" if summary.failed == 0 else "FAILED"
    lines = [
        "# Geronimo Agent Evaluation Summary",
        "",
        f"- **Status:** {status}",
        f"- **Mode:** `{summary.mode}`",
        f"- **Runtime probes:** `{summary.run_runtime}`",
        f"- **Passed:** {summary.passed} / {summary.total}",
        f"- **Started:** `{summary.started_at}`",
        f"- **Finished:** `{summary.finished_at}`",
        "",
        "| Task ID | Workload | Status | Local | Preview | Retries | Duration (s) | Violations | Error |",
        "| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ]

    for result in summary.results:
        task_status = "PASS" if result.passed else "FAIL"
        local_status = (
            "SKIP"
            if result.local_result is None
            else ("PASS" if result.local_result.passed else "FAIL")
        )
        preview_status = (
            "N/A"
            if result.preview_result is None
            else ("PASS" if result.preview_result.passed else "FAIL")
        )
        violations = ", ".join(result.violation_codes) if result.violation_codes else "-"
        error = _cell(result.error) if result.error else "-"
        lines.append(
            f"| `{result.task_id}` | `{result.workload_type}` | {task_status} "
            f"| {local_status} | {preview_status} | {result.retries} "
            f"| {result.duration_seconds:.2f} | {_cell(violations)} | {error} |"
        )

    lines.append("")
    if summary.all_violation_codes:
        codes = ", ".join(f"`{c}`" for c in summary.all_violation_codes)
        lines.append(f"**Violation codes encountered:** {codes}")
    else:
        lines.append("**Violation codes encountered:** None")
    lines.append("")
    return "\n".join(lines)


def write_results(
    summary: EvalSummary,
    output_dir: Path = DEFAULT_RESULTS_DIR,
) -> tuple[Path, Path]:
    """Write ``summary.json`` and ``summary.md`` under ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "summary.json"
    md_path = out / "summary.md"
    json_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    return json_path, md_path


def run_evals(
    *,
    mode: Literal["dry-run", "live"],
    run_runtime: bool = True,
    agent_cmd: str | None = None,
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    only: Sequence[str] | None = None,
    max_retries: int = 0,
    repo_root: Path = REPO_ROOT,
) -> EvalSummary:
    """Execute eval tasks in dry-run or live mode and write summary reports."""
    if mode == "live" and (not agent_cmd or not agent_cmd.strip()):
        raise ValueError("--agent-cmd is required when running with --live.")

    tasks = load_tasks(tasks_dir=tasks_dir, only=only)
    started_at = _utc_now_iso()
    results: list[TaskEvalResult] = []

    for task in tasks:
        if mode == "dry-run":
            results.append(run_dry_run_task(task, run_runtime=run_runtime))
        else:
            assert agent_cmd is not None
            results.append(
                run_live_task(
                    task,
                    agent_cmd,
                    run_runtime=run_runtime,
                    max_retries=max_retries,
                    repo_root=repo_root,
                )
            )

    finished_at = _utc_now_iso()
    summary = build_summary(mode, run_runtime, started_at, finished_at, results)
    write_results(summary, output_dir=output_dir)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Geronimo end-to-end agent evaluations."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Scaffold templates into temp dirs and run verify_local without LLM keys or GDC.",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run --agent-cmd in isolated temp workspaces and verify local + preview outputs.",
    )
    parser.add_argument(
        "--no-runtime",
        action="store_true",
        help="Skip Docker runtime probes during verify_local.",
    )
    parser.add_argument(
        "--agent-cmd",
        type=str,
        default=None,
        help="Command to launch the host coding agent (required for --live).",
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help=f"Directory containing task YAML files (default: {DEFAULT_TASKS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory to write summary.json and summary.md (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--workload",
        dest="workloads",
        action="append",
        choices=tuple(sorted(SMOKE_CHECKS)),
        default=None,
        help="Filter to one or more workload types (repeatable).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Maximum runner retries per task in --live mode (default: 0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.live and (not args.agent_cmd or not args.agent_cmd.strip()):
        parser.error("--agent-cmd is required when using --live.")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0.")

    mode: Literal["dry-run", "live"] = "dry-run" if args.dry_run else "live"
    summary = run_evals(
        mode=mode,
        run_runtime=not args.no_runtime,
        agent_cmd=args.agent_cmd,
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
        only=args.workloads,
        max_retries=args.max_retries,
    )
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
