"""FastMCP stdio server exposing bounded Geronimo Cloud operations."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import shlex
import tempfile
from typing import Any, Literal
import zipfile

from fastmcp import FastMCP
import httpx

from geronimo.contracts import (
    BatchManifest,
    ManifestValidationError,
    SpaManifest,
    load_manifest,
)
from geronimo.gdc.client import GeronimoCloudClient, UnauthenticatedError

_AUTH_REMEDIATION = (
    "Set GERONIMO_API_KEY or run 'geronimo auth login' to configure "
    "~/.geronimo/credentials."
)

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)
_IGNORED_FILES = frozenset({".env", ".DS_Store"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")

_MAX_ERROR_DETAIL_CHARS = 500


def _error_payload(
    error: str,
    status_code: int | None,
    detail: str,
    remediation: str,
) -> dict[str, Any]:
    return {
        "error": error,
        "status_code": status_code,
        "detail": detail[:_MAX_ERROR_DETAIL_CHARS],
        "remediation": remediation,
    }


def _extract_http_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip()
        return text or response.reason_phrase or f"HTTP {response.status_code}"

    if isinstance(body, dict):
        for key in ("detail", "error", "message"):
            val = body.get(key)
            if val:
                return str(val)
    return str(body)


def _remediation_for_status(status_code: int) -> str:
    if status_code in (401, 403):
        return _AUTH_REMEDIATION
    if status_code == 404:
        return "Verify the resource ID using cloud.list_workloads or cloud.list_knowledge."
    if status_code == 409:
        return "Approval may be expired, rejected, or already consumed; request a new approval or inspect state."
    if status_code == 422:
        return "Check request parameters and ensure 'geronimo validate --format json' passes."
    if status_code == 503:
        return "The control-plane capability is unavailable or unconfigured; retry later."
    return "Inspect the error detail and retry or check control-plane health."


def _run_cloud_call(
    client_factory: Callable[[], GeronimoCloudClient],
    action: Callable[[GeronimoCloudClient], dict[str, Any]],
) -> dict[str, Any]:
    try:
        client = client_factory()
        return action(client)
    except UnauthenticatedError as exc:
        return _error_payload(
            error="unauthenticated",
            status_code=401,
            detail=str(exc),
            remediation=_AUTH_REMEDIATION,
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        return _error_payload(
            error="http_error",
            status_code=status,
            detail=_extract_http_detail(exc.response),
            remediation=_remediation_for_status(status),
        )
    except httpx.RequestError as exc:
        return _error_payload(
            error="network_error",
            status_code=None,
            detail=str(exc),
            remediation="Check GERONIMO_API_URL and network connectivity.",
        )
    except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
        return _error_payload(
            error="validation_error",
            status_code=422,
            detail=str(exc),
            remediation="Fix the input arguments or geronimo.yaml manifest and retry.",
        )


def _zip_directory(source_dir: Path, zip_path: Path, *, skip_ignored: bool) -> None:
    """Create a zip archive from ``source_dir`` with paths relative to it."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(source_dir):
            if skip_ignored:
                dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
            else:
                dirs.sort()
            root_path = Path(root)
            for filename in sorted(files):
                if skip_ignored and (
                    filename in _IGNORED_FILES or filename.endswith(_IGNORED_SUFFIXES)
                ):
                    continue
                file_path = root_path / filename
                arcname = file_path.relative_to(source_dir).as_posix()
                zf.write(file_path, arcname)


def create_server(
    client_factory: Callable[[], GeronimoCloudClient] | None = None,
) -> FastMCP:
    """Build and return the Geronimo Cloud FastMCP server.

    Args:
        client_factory: Optional factory returning a ``GeronimoCloudClient``.
            Defaults to ``GeronimoCloudClient`` (resolving ``GERONIMO_API_KEY``
            or ``~/.geronimo/credentials`` on each call).
    """
    factory = client_factory or GeronimoCloudClient
    server = FastMCP("geronimo-cloud")

    @server.tool(name="cloud.list_workloads")
    def list_workloads(limit: int = 20) -> dict[str, Any]:
        """List unified workloads (http, mcp, spa, batch). Limit is clamped to 1..50."""
        return _run_cloud_call(factory, lambda c: c.list_workloads(limit=limit))

    @server.tool(name="cloud.get_status")
    def get_status(workload_id: str) -> dict[str, Any]:
        """Get workload readiness status, replica counts, and up to 5 recent events."""
        return _run_cloud_call(factory, lambda c: c.get_workload_status(workload_id))

    @server.tool(name="cloud.tail_logs")
    def tail_logs(
        workload_id: str,
        lines: int = 100,
        level: Literal["ERROR", "WARNING", "INFO"] | None = None,
        since_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Tail bounded workload logs (1..100 lines, capped at 16 KiB UTF-8)."""
        return _run_cloud_call(
            factory,
            lambda c: c.tail_workload_logs(
                workload_id,
                lines=lines,
                level=level,
                since_seconds=since_seconds,
            ),
        )

    @server.tool(name="cloud.get_job_run")
    def get_job_run(job_id: str, run_id: str) -> dict[str, Any]:
        """Get bounded execution summary for a batch job run."""
        return _run_cloud_call(factory, lambda c: c.get_job_run_summary(job_id, run_id))

    @server.tool(name="cloud.list_knowledge")
    def list_knowledge(
        workload_id: str | None = None,
        doc_type: str | None = None,
        tag: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List tenancy-scoped OKF knowledge documents. Limit is clamped to 1..50."""
        return _run_cloud_call(
            factory,
            lambda c: c.list_knowledge(
                workload_id=workload_id,
                doc_type=doc_type,
                tag=tag,
                limit=limit,
            ),
        )

    @server.tool(name="cloud.read_knowledge")
    def read_knowledge(document_id: str) -> dict[str, Any]:
        """Read an OKF knowledge document (content capped at 16 KiB UTF-8)."""
        return _run_cloud_call(factory, lambda c: c.read_knowledge(document_id))

    @server.tool(name="cloud.deploy_preview")
    def deploy_preview(
        validation_hash: str,
        path: str = ".",
        workload_id: str | None = None,
        version: str = "0.1.0",
        image: str | None = None,
    ) -> dict[str, Any]:
        """Deploy a preview bundle from geronimo.yaml (requires validation_hash).

        Routes ``spa`` manifests to ``POST /v1/workloads/spa`` (zipping ``build_dir``),
        ``batch`` manifests to ``upload_artifact_source`` + ``POST /v1/batch-jobs``
        (zipping project source), and ``http``/``mcp`` manifests to JSON
        ``POST /v1/workloads/{workload_id}/deploy-preview``.
        """
        stripped_hash = validation_hash.strip()
        if not stripped_hash:
            return _error_payload(
                error="invalid_validation_hash",
                status_code=422,
                detail="validation_hash must be a non-empty string.",
                remediation="Run 'geronimo validate --format json' and pass its validation_hash.",
            )

        def _execute(client: GeronimoCloudClient) -> dict[str, Any]:
            project_dir = Path(path).resolve()
            manifest = load_manifest(project_dir / "geronimo.yaml")

            if isinstance(manifest, SpaManifest):
                build_dir = project_dir / manifest.build_dir
                if not build_dir.is_dir():
                    raise FileNotFoundError(
                        f"SPA build_dir not found: {build_dir}"
                    )
                with tempfile.TemporaryDirectory(prefix="geronimo-preview-") as tmpdir:
                    bundle_zip = Path(tmpdir) / f"{manifest.name}.zip"
                    _zip_directory(build_dir, bundle_zip, skip_ignored=False)
                    return client.deploy_spa(
                        name=manifest.name,
                        version=version,
                        validation_hash=stripped_hash,
                        bundle_zip=bundle_zip,
                    )

            if isinstance(manifest, BatchManifest):
                with tempfile.TemporaryDirectory(prefix="geronimo-preview-") as tmpdir:
                    bundle_zip = Path(tmpdir) / f"{manifest.name}.zip"
                    _zip_directory(project_dir, bundle_zip, skip_ignored=True)
                    upload_meta = client.upload_artifact_source(
                        project_name=manifest.name,
                        version=version,
                        zip_path=bundle_zip,
                    )
                source_uri = upload_meta.get("storage_uri")
                if not isinstance(source_uri, str) or not source_uri.strip():
                    raise ValueError(
                        "Artifact upload response missing required 'storage_uri'."
                    )
                return client.create_batch_job(
                    project_name=manifest.name,
                    version=version,
                    source_uri=source_uri,
                    command=shlex.split(manifest.entrypoint),
                    config={
                        "entrypoint": manifest.entrypoint,
                        "resources": manifest.resources.model_dump(exclude_none=True),
                    },
                )

            if not workload_id or not workload_id.strip():
                raise ValueError(
                    "workload_id is required for http and mcp preview deploys."
                )
            return client.deploy_preview(
                workload_id=workload_id.strip(),
                validation_hash=stripped_hash,
                image=image,
            )

        return _run_cloud_call(factory, _execute)

    @server.tool(name="cloud.deploy_prod")
    def deploy_prod(
        workload_id: str,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        """Promote a workload to production (returns HTTP 202 ApprovalRequest if gated)."""
        return _run_cloud_call(
            factory,
            lambda c: c.deploy_prod(workload_id, approval_id=approval_id),
        )

    @server.tool(name="cloud.trigger_batch")
    def trigger_batch(
        job_id: str,
        parameters: dict[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        """Trigger a batch job run (returns HTTP 202 ApprovalRequest if HITL-gated)."""
        return _run_cloud_call(
            factory,
            lambda c: c.trigger_batch(
                job_id,
                parameters=parameters,
                approval_id=approval_id,
            ),
        )

    @server.tool(name="cloud.rollback")
    def rollback(
        workload_id: str,
        target_revision: int | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        """Rollback a workload to a previous revision (returns HTTP 202 ApprovalRequest if gated)."""
        return _run_cloud_call(
            factory,
            lambda c: c.rollback_workload(
                workload_id,
                target_revision=target_revision,
                approval_id=approval_id,
            ),
        )

    return server


mcp = create_server()
