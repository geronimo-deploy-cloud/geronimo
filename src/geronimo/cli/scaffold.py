"""Workload starter template scaffolding for the Geronimo harness CLI."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Literal

from jinja2 import Environment

from geronimo.contracts.manifest import NAME_PATTERN

WorkloadType = Literal["http", "batch", "mcp", "spa"]

VALID_WORKLOAD_TYPES: tuple[WorkloadType, ...] = ("http", "batch", "mcp", "spa")
_NAME_RE = re.compile(NAME_PATTERN)


def _resolve_templates_root() -> Path:
    """Locate starter templates in an installed wheel or source checkout."""
    package_templates = Path(__file__).resolve().parent.parent / "templates"
    if package_templates.is_dir():
        return package_templates
    repo_templates = Path(__file__).resolve().parents[3] / "templates"
    if repo_templates.is_dir():
        return repo_templates
    raise FileNotFoundError("Could not locate Geronimo starter templates directory.")


def scaffold_workload(
    workload_type: WorkloadType,
    name: str,
    output_dir: Path,
) -> Path:
    """Scaffold a new workload directory from a starter template.

    Args:
        workload_type: One of ``"http"``, ``"batch"``, ``"mcp"``, or ``"spa"``.
        name: Workload name matching ``geronimo.contracts.manifest.NAME_PATTERN``.
        output_dir: Parent directory in which ``<name>`` will be created.

    Returns:
        Path to the newly created workload directory.

    Raises:
        ValueError: If ``workload_type`` or ``name`` is invalid.
        FileExistsError: If ``output_dir / name`` already exists.
        FileNotFoundError: If the starter template directory cannot be found.
    """
    if workload_type not in VALID_WORKLOAD_TYPES:
        valid = ", ".join(VALID_WORKLOAD_TYPES)
        raise ValueError(f"Invalid workload type {workload_type!r}. Choose from: {valid}.")

    if not _NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid workload name {name!r}. Must match {NAME_PATTERN}."
        )

    template_dir = _resolve_templates_root() / workload_type
    if not template_dir.is_dir():
        raise FileNotFoundError(f"Starter template not found: {template_dir}")

    target_dir = Path(output_dir) / name
    if target_dir.exists():
        raise FileExistsError(f"Target directory already exists: {target_dir}")

    env = Environment(keep_trailing_newline=True, autoescape=False)

    target_dir.mkdir(parents=True)
    try:
        for src_path in sorted(template_dir.rglob("*")):
            rel_path = src_path.relative_to(template_dir)
            dest_path = target_dir / rel_path
            if src_path.is_dir():
                dest_path.mkdir(parents=True, exist_ok=True)
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            rendered = env.from_string(src_path.read_text(encoding="utf-8")).render(
                name=name
            )
            dest_path.write_text(rendered, encoding="utf-8")
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    return target_dir
