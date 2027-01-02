"""Container runtime lifecycle helpers for local runtime validation probes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess

from geronimo.sensors.base import SensorInfraError, Violation

DEFAULT_CONTAINER_CLI = "podman"


def resolve_container_cli() -> str:
    """Resolve the active container CLI from ``CONTAINER_CLI`` (default: ``podman``)."""
    return os.getenv("CONTAINER_CLI", "").strip() or DEFAULT_CONTAINER_CLI


def container_unavailable_message(cli: str) -> str:
    """Build an infrastructure error message for the active container CLI."""
    return (
        f"Container runtime '{cli}' is not running or '{cli}' CLI is not installed."
    )


DOCKER_UNAVAILABLE_MESSAGE = container_unavailable_message(DEFAULT_CONTAINER_CLI)
MAX_IMAGE_SIZE_BYTES = 2 * 1024 * 1024 * 1024  # 2048 MiB
_CLEANUP_TIMEOUT_SECONDS = 10
_RUN_START_TIMEOUT_SECONDS = 10


def _truncate_output(output: str, limit: int = 400) -> str:
    detail = output.strip()
    if len(detail) > limit:
        return detail[:limit] + "..."
    return detail


def _find_free_port() -> int:
    """Bind an ephemeral TCP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def ensure_docker_available() -> None:
    """Verify the active container CLI is installed and responds to ``info``.

    Raises:
        SensorInfraError: If the CLI is missing, times out, or returns non-zero.
    """
    cli = resolve_container_cli()
    unavailable_msg = container_unavailable_message(cli)
    try:
        result = subprocess.run(
            [cli, "info"],
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise SensorInfraError(unavailable_msg) from exc

    if result.returncode != 0:
        raise SensorInfraError(unavailable_msg)


def build_ephemeral_image(workload_dir: Path, dockerfile: str, tag: str) -> int:
    """Build a container image and return its size in bytes.

    Runs ``<cli> build -f <dockerfile> -t <tag> .`` followed by
    ``<cli> image inspect --format '{{.Size}}' <tag>``.

    Raises:
        SensorInfraError: If the container CLI binary is missing.
        RuntimeError: If building or inspecting the image fails.
    """
    cli = resolve_container_cli()
    unavailable_msg = container_unavailable_message(cli)
    root = Path(workload_dir)
    env = dict(os.environ)
    try:
        build_result = subprocess.run(
            [cli, "build", "-f", dockerfile, "-t", tag, "."],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SensorInfraError(unavailable_msg) from exc

    if build_result.returncode != 0:
        detail = _truncate_output(build_result.stderr or build_result.stdout or "")
        msg = f"{cli} build failed with exit code {build_result.returncode}."
        if detail:
            msg = f"{msg} Output: {detail}"
        raise RuntimeError(msg)

    try:
        inspect_result = subprocess.run(
            [cli, "image", "inspect", "--format", "{{.Size}}", tag],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SensorInfraError(unavailable_msg) from exc

    if inspect_result.returncode != 0:
        detail = _truncate_output(inspect_result.stderr or inspect_result.stdout or "")
        msg = f"{cli} image inspect failed with exit code {inspect_result.returncode}."
        if detail:
            msg = f"{msg} Output: {detail}"
        raise RuntimeError(msg)

    raw_size = (inspect_result.stdout or "").strip()
    try:
        return int(raw_size)
    except ValueError as exc:
        raise RuntimeError(
            f"{cli} image inspect returned invalid size {raw_size!r}."
        ) from exc


def check_image_size(
    size_bytes: int,
    dockerfile: str = "Dockerfile",
) -> list[Violation]:
    """Return a ``CONTAINER_IMAGE_TOO_LARGE`` violation if ``size_bytes`` > 2048 MB."""
    if size_bytes <= MAX_IMAGE_SIZE_BYTES:
        return []

    size_mb = size_bytes / (1024 * 1024)
    return [
        Violation(
            code="CONTAINER_IMAGE_TOO_LARGE",
            severity="error",
            file=dockerfile,
            line=None,
            message=(
                f"Built container image is {size_mb:.1f} MB, exceeding the "
                "2048 MB limit."
            ),
            remediation=(
                "Use a slim pinned base image, remove build-time tooling via a "
                "multi-stage Dockerfile, and exclude large local files in .dockerignore."
            ),
            example=(
                "FROM python:3.11.11-slim AS builder\n"
                "...\n"
                "FROM python:3.11.11-slim\n"
                "COPY --from=builder /app /app\n"
                "USER 1000:1000"
            ),
        )
    ]


def remove_container_force(container_id: str) -> None:
    """Best-effort ``<cli> rm -f <container_id>`` cleanup."""
    if not container_id:
        return
    cli = resolve_container_cli()
    try:
        subprocess.run(
            [cli, "rm", "-f", container_id],
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=_CLEANUP_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


@contextmanager
def run_container_context(
    tag: str,
    port: int,
    env: dict[str, str],
) -> Iterator[str]:
    """Start an ephemeral non-root container bound to loopback and clean it up on exit.

    Yields:
        The local base URL ``http://127.0.0.1:<host_port>``.
    """
    cli = resolve_container_cli()
    unavailable_msg = container_unavailable_message(cli)
    host_port = _find_free_port()
    cmd = [cli, "run", "-d", "--rm", "--user", "1000:1000"]
    for key, value in env.items():
        if key == "PORT":
            continue
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend(
        [
            "-e",
            f"PORT={port}",
            "-p",
            f"127.0.0.1:{host_port}:{port}",
            tag,
        ]
    )

    try:
        result = subprocess.run(
            cmd,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=_RUN_START_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SensorInfraError(unavailable_msg) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{cli} run timed out after {_RUN_START_TIMEOUT_SECONDS}s."
        ) from exc

    if result.returncode != 0:
        detail = _truncate_output(result.stderr or result.stdout or "")
        msg = f"{cli} run failed with exit code {result.returncode}."
        if detail:
            msg = f"{msg} Output: {detail}"
        raise RuntimeError(msg)

    container_id = (result.stdout or "").strip()
    if not container_id:
        raise RuntimeError(f"{cli} run succeeded without returning a container ID.")

    try:
        yield f"http://127.0.0.1:{host_port}"
    finally:
        remove_container_force(container_id)
