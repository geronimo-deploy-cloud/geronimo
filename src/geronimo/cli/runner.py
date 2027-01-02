"""Local development and dry-run build helpers for the Geronimo harness CLI."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

from rich.console import Console

from geronimo.contracts import (
    BatchManifest,
    HttpManifest,
    McpManifest,
    SpaManifest,
    WorkloadManifest,
    load_manifest,
)
from geronimo.sensors.docker_runtime import resolve_container_cli

stderr_console = Console(stderr=True)


def _build_env(manifest: WorkloadManifest) -> dict[str, str]:
    """Build subprocess environment from os.environ, manifest.env, and PORT."""
    env = dict(os.environ)
    env.update(manifest.env)
    if isinstance(manifest, (HttpManifest, McpManifest)):
        env["PORT"] = str(manifest.port)
    return env


def _warn_unset_secrets(manifest: WorkloadManifest, env: dict[str, str]) -> None:
    """Print Rich warnings to stderr for any declared secrets missing from env."""
    for secret in manifest.secrets:
        if not env.get(secret):
            stderr_console.print(
                f"[yellow]Warning:[/yellow] Secret [bold]{secret}[/bold] is not set in environment."
            )


def _dev_command(manifest: WorkloadManifest) -> list[str]:
    """Resolve the local development command for a workload manifest."""
    if isinstance(manifest, HttpManifest):
        return [
            "uv",
            "run",
            "uvicorn",
            "src.app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            str(manifest.port),
        ]
    if isinstance(manifest, McpManifest):
        return [
            "uv",
            "run",
            "uvicorn",
            "src.server:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            str(manifest.port),
        ]
    if isinstance(manifest, BatchManifest):
        return ["uv", "run", *shlex.split(manifest.entrypoint), "--dry-run"]
    if isinstance(manifest, SpaManifest):
        return ["npm", "run", "dev"]
    raise ValueError(f"Unsupported workload type: {manifest!r}")


def run_dev(workload_dir: Path) -> int:
    """Run a workload locally using settings from ``geronimo.yaml``.

    Args:
        workload_dir: Directory containing ``geronimo.yaml``.

    Returns:
        Exit code returned by the dev subprocess.
    """
    manifest = load_manifest(Path(workload_dir) / "geronimo.yaml")
    env = _build_env(manifest)
    _warn_unset_secrets(manifest, env)
    cmd = _dev_command(manifest)
    result = subprocess.run(cmd, cwd=workload_dir, env=env, check=False)
    return result.returncode


def run_build_dry_run(workload_dir: Path) -> int:
    """Run a local dry-run build without pushing artifacts.

    For containerized workloads (``http``, ``mcp``, ``batch``), runs
    ``<container_cli> build -t geronimo-dryrun-<name>:local .`` (defaulting to
    ``podman`` or ``CONTAINER_CLI``). For ``spa`` workloads, runs
    ``manifest.build_command``.

    Args:
        workload_dir: Directory containing ``geronimo.yaml``.

    Returns:
        ``0`` on success, ``1`` on build failure, or ``2`` if required
        tooling (container CLI or ``npm``) is not installed.
    """
    manifest = load_manifest(Path(workload_dir) / "geronimo.yaml")

    if isinstance(manifest, SpaManifest):
        if shutil.which("npm") is None:
            stderr_console.print(
                "[bold red]Error:[/bold red] 'npm' is not installed or not on PATH."
            )
            return 2
        cmd = shlex.split(manifest.build_command)
        env = _build_env(manifest)
    else:
        cli = resolve_container_cli()
        if shutil.which(cli) is None:
            stderr_console.print(
                f"[bold red]Error:[/bold red] '{cli}' is not installed or not on PATH."
            )
            return 2
        tag = f"geronimo-dryrun-{manifest.name}:local"
        cmd = [cli, "build"]
        if manifest.dockerfile != "Dockerfile":
            cmd.extend(["-f", manifest.dockerfile])
        cmd.extend(["-t", tag, "."])
        env = dict(os.environ)

    result = subprocess.run(cmd, cwd=workload_dir, env=env, check=False)
    return 0 if result.returncode == 0 else 1
