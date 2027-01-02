"""Client for Geronimo Cloud API."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import Any, Dict, Generator, Literal, Optional, cast

import httpx

from geronimo import __version__
from geronimo.gdc.http_utils import API_TIMEOUT, TRANSFER_TIMEOUT, api_client, transfer_client

LogLevel = Literal["ERROR", "WARNING", "INFO"]
VALID_LOG_LEVELS = frozenset({"ERROR", "WARNING", "INFO"})

MAX_CONTEXT_BYTES = 16384
MIN_LOG_LINES = 1
MAX_LOG_LINES = 100
MIN_LIST_LIMIT = 1
MAX_LIST_LIMIT = 50


class UnauthenticatedError(RuntimeError):
    """Raised when no Geronimo Cloud API key or token is configured."""


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(value, maximum))


def _auth_headers(token: Optional[str]) -> Dict[str, str]:
    """Build authentication header for a gdc_ API key or JWT token."""
    if not token:
        return {}
    if token.startswith("gdc_"):
        return {"X-API-Key": token}
    return {"Authorization": f"Bearer {token}"}


def _truncate_utf8_head(text: str, max_bytes: int = MAX_CONTEXT_BYTES) -> tuple[str, bool, int]:
    """Truncate text to at most ``max_bytes`` UTF-8 bytes from the start."""
    encoded = text.encode("utf-8")
    total_bytes = len(encoded)
    if total_bytes <= max_bytes:
        return text, False, total_bytes
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True, total_bytes


def _truncate_log_lines_tail(
    lines: list[str],
    max_bytes: int = MAX_CONTEXT_BYTES,
) -> tuple[list[str], bool, int]:
    """Keep the newest log lines within ``max_bytes`` UTF-8 bytes."""
    total_bytes = len("\n".join(lines).encode("utf-8"))
    if total_bytes <= max_bytes:
        return lines, False, total_bytes

    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        line_bytes = line.encode("utf-8")
        sep = 1 if kept else 0
        if used + sep + len(line_bytes) <= max_bytes:
            kept.append(line)
            used += sep + len(line_bytes)
        elif not kept:
            # Single trailing line exceeds max_bytes; keep its UTF-8 tail.
            tail = line_bytes[-max_bytes:]
            start = 0
            while start < len(tail) and (tail[start] & 0xC0) == 0x80:
                start += 1
            kept.append(tail[start:].decode("utf-8", errors="ignore"))
            break
        else:
            break

    kept.reverse()
    return kept, True, total_bytes


class GeronimoCloudClient:
    """Client for interacting with Geronimo Cloud API."""

    DEFAULT_API_URL = "https://api.geronimo.dev/v1"
    """Default base URL for the API."""

    api_url: str
    """The API URL for Geronimo Cloud."""

    token: Optional[str]
    """The authentication API key or JWT token."""

    headers: Dict[str, str]
    """HTTP headers for API requests."""

    def __init__(
        self,
        api_url: Optional[str] = None,
        token: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        """Initialize the cloud client.

        Args:
            api_url: Optional API URL override.
            token: Optional auth key/token. If not provided, resolves
                ``GERONIMO_API_KEY`` first, then ``~/.geronimo/credentials``.
            transport: Optional httpx transport override (useful for testing).
        """
        self.api_url = api_url or os.getenv("GERONIMO_API_URL") or self.DEFAULT_API_URL
        self._transport = transport
        env_key = os.getenv("GERONIMO_API_KEY")
        resolved = token or (env_key.strip() if env_key and env_key.strip() else None) or self._load_token()
        self.token = resolved.strip() if isinstance(resolved, str) and resolved.strip() else None

        self.headers = {
            **_auth_headers(self.token),
            "User-Agent": f"geronimo-cli/{__version__}",
            "Content-Type": "application/json",
        }

    def _load_token(self) -> Optional[str]:
        """Load token or API key from credentials file."""
        creds_path = Path.home() / ".geronimo" / "credentials"
        if creds_path.exists():
            try:
                data = json.loads(creds_path.read_text(encoding="utf-8"))
                return cast(Optional[str], data.get("token") or data.get("api_key"))
            except Exception:
                return None
        return None

    def _require_auth(self) -> None:
        if not self.token:
            raise UnauthenticatedError(
                "Not authenticated. Set GERONIMO_API_KEY or run 'geronimo auth login' first."
            )

    def _multipart_headers(self) -> Dict[str, str]:
        return {k: v for k, v in self.headers.items() if k.lower() != "content-type"}

    @contextmanager
    def _client(
        self,
        operation: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> Generator[httpx.Client, None, None]:
        req_headers = self.headers if headers is None else headers
        if self._transport is None:
            with api_client(self.api_url, req_headers, operation=operation) as client:
                yield client
        else:
            with httpx.Client(
                base_url=self.api_url,
                headers=req_headers,
                timeout=API_TIMEOUT,
                transport=self._transport,
            ) as client:
                yield client

    @contextmanager
    def _transfer_client(
        self,
        operation: str,
    ) -> Generator[httpx.Client, None, None]:
        if self._transport is None:
            with transfer_client(operation=operation) as client:
                yield client
        else:
            with httpx.Client(
                timeout=TRANSFER_TIMEOUT,
                transport=self._transport,
            ) as client:
                yield client

    @staticmethod
    def _parse_mutation_response(resp: httpx.Response) -> Dict[str, Any]:
        data = cast(Dict[str, Any], resp.json()) if resp.content else {}
        if resp.status_code == 202:
            data.setdefault("status_code", 202)
            data.setdefault("approval_required", True)
        return data

    def login(self, token: str) -> Dict[str, Any]:
        """Verify token and save credentials."""
        # Validate token with API
        with self._client("login", headers=_auth_headers(token)) as client:
            response = client.get("/auth/verify")
            response.raise_for_status()
            user_data = response.json()

        # Save to file
        creds_dir = Path.home() / ".geronimo"
        creds_dir.mkdir(parents=True, exist_ok=True)
        (creds_dir / "credentials").write_text(json.dumps({"token": token}), encoding="utf-8")

        # Update current instance
        self.token = token
        self.headers = {
            **_auth_headers(token),
            "User-Agent": f"geronimo-cli/{__version__}",
            "Content-Type": "application/json",
        }

        return cast(Dict[str, Any], user_data)

    def deploy_project(
        self,
        project_name: str,
        config: Dict[str, Any],
        zip_path: Path,
        version: Optional[str] = None,
        artifact_uris: Optional[Dict[str, str]] = None,
        validation_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deploy a project to the cloud.

        Args:
            project_name: Name of the project.
            config: Full deployment configuration.
            zip_path: Path to the zipped project artifacts.
            version: Optional project version for the deployment record.
            artifact_uris: Optional mapping of artifact name to storage URI.
            validation_hash: Optional validation hash from ``geronimo validate``.
        """
        self._require_auth()

        payload: Dict[str, Any] = {
            "project_name": project_name,
            "config": config,
        }
        if version is not None:
            payload["version"] = version
        if artifact_uris:
            payload["artifact_uris"] = artifact_uris
        if validation_hash and validation_hash.strip():
            payload["validation_hash"] = validation_hash.strip()

        # 1. Create deployment record
        with self._client("create_deployment") as client:
            resp = client.post("/deployments", json=payload)
            resp.raise_for_status()
            deployment = resp.json()
            upload_url = deployment["upload_url"]
            deployment_id = deployment["id"]

        # 2. Upload artifacts
        with open(zip_path, "rb") as f:
            with self._transfer_client("upload_deployment") as client:
                resp = client.put(upload_url, content=f)
                resp.raise_for_status()

        # 3. Trigger build/deploy
        with self._client("start_deployment") as client:
            resp = client.post(f"/deployments/{deployment_id}/start")
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def upload_artifact_source(
        self,
        project_name: str,
        version: str,
        zip_path: Path,
        name: str = "__source__.zip",
    ) -> Dict[str, Any]:
        """Request a signed upload URL, upload a source zip, and return its metadata."""
        self._require_auth()

        params: Dict[str, str] = {
            "project_name": project_name,
            "version": version,
            "name": name,
        }
        with self._client("request_artifact_upload_url") as client:
            resp = client.post("/artifacts/upload-url", params=params)
            resp.raise_for_status()
            metadata = cast(Dict[str, Any], resp.json())

        upload_url = metadata["upload_url"]
        data = Path(zip_path).read_bytes()
        with self._transfer_client("upload_artifact_source") as client:
            put_resp = client.put(
                upload_url,
                content=data,
                headers={"Content-Type": "application/zip"},
            )
            put_resp.raise_for_status()

        return metadata

    def create_batch_job(
        self,
        project_name: str,
        version: str,
        source_uri: str,
        command: list[str],
        args: Optional[list[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a container-mode batch job via POST /v1/batch-jobs."""
        self._require_auth()

        payload: Dict[str, Any] = {
            "project_name": project_name,
            "version": version,
            "source_uri": source_uri,
            "command": command,
        }
        if args is not None:
            payload["args"] = args
        if config is not None:
            payload["config"] = config

        with self._client("create_batch_job") as client:
            resp = client.post("/batch-jobs", json=payload)
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def list_artifacts(
        self, project_name: str, version: Optional[str] = None
    ) -> list[Dict[str, Any]]:
        """List artifacts registered in Geronimo Cloud for a project/version."""
        self._require_auth()

        params: Dict[str, str] = {"project_name": project_name}
        if version is not None:
            params["version"] = version

        with self._client("list_artifacts") as client:
            resp = client.get("/artifacts", params=params)
            resp.raise_for_status()
            return cast(list[Dict[str, Any]], resp.json())

    def get_status(self, deployment_id: str) -> Dict[str, Any]:
        """Get deployment status."""
        with self._client("get_status") as client:
            resp = client.get(f"/deployments/{deployment_id}")
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def get_active_deployment(self, project_name: str) -> Optional[str]:
        """Get the ID of the running deployment for a project.

        GDC's GET /deployments returns all of the current user's deployments
        with no project filter, so the client must filter client-side.
        """
        with self._client("get_deployments") as client:
            resp = client.get("/deployments")
            resp.raise_for_status()
            deployments = resp.json().get("deployments", [])
            for dep in deployments:
                if dep.get("project_name") == project_name and dep.get("status") == "running":
                    return cast(Optional[str], dep.get("id"))
            return None

    def get_logs(self, deployment_id: str) -> str:
        """Get build/runtime logs."""
        with self._client("get_logs") as client:
            resp = client.get(f"/deployments/{deployment_id}/logs")
            resp.raise_for_status()
            return "\n".join(resp.json().get("logs", []))

    def teardown(self, deployment_id: str, purge_db: bool = False) -> Dict[str, Any]:
        """Teardown a deployment."""
        with self._client("teardown") as client:
            if purge_db:
                resp = client.delete(
                    f"/deployments/{deployment_id}",
                    params={"purge_db": "true"},
                )
            else:
                resp = client.delete(f"/deployments/{deployment_id}")
            resp.raise_for_status()
            # GDC deletes return 204 No Content with no body.
            if resp.status_code == 204:
                return {}
            return cast(Dict[str, Any], resp.json())

    def sync_keys(self, keys: list[Dict[str, Any]]) -> Dict[str, Any]:
        """Sync local API keys to Geronimo Cloud.

        Args:
            keys: List of key dictionaries from APIKey.to_dict().

        Returns:
            Response with synced/skipped counts.

        Raises:
            UnauthenticatedError: If not authenticated.
            httpx.HTTPStatusError: If API request fails.
        """
        self._require_auth()

        with self._client("sync_keys") as client:
            resp = client.post("/inference-keys/sync", json={"keys": keys})
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    # -------------------------------------------------------------------------
    # Agent harness control-plane API (GDC-HARN-02 through GDC-HARN-06)
    # -------------------------------------------------------------------------

    def list_workloads(self, limit: int = 20) -> Dict[str, Any]:
        """List unified workloads (http, mcp, spa, batch) with bounded pagination."""
        self._require_auth()
        clamped_limit = _clamp(limit, MIN_LIST_LIMIT, MAX_LIST_LIMIT)
        with self._client("list_workloads") as client:
            resp = client.get("/workloads", params={"limit": clamped_limit})
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def get_workload_status(self, workload_id: str) -> Dict[str, Any]:
        """Get bounded workload readiness status and up to 5 recent events."""
        self._require_auth()
        with self._client("get_workload_status") as client:
            resp = client.get(f"/workloads/{workload_id}/status")
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def tail_workload_logs(
        self,
        workload_id: str,
        lines: int = 100,
        level: Optional[LogLevel] = None,
        since_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Tail bounded workload logs (1..100 lines, <= 16 KiB UTF-8)."""
        self._require_auth()
        params: Dict[str, Any] = {
            "lines": _clamp(lines, MIN_LOG_LINES, MAX_LOG_LINES),
        }
        if level is not None:
            if level not in VALID_LOG_LEVELS:
                raise ValueError(
                    f"Invalid log level {level!r}. Expected one of: ERROR, WARNING, INFO."
                )
            params["level"] = level
        if since_seconds is not None:
            params["since_seconds"] = since_seconds

        with self._client("tail_workload_logs") as client:
            resp = client.get(f"/workloads/{workload_id}/logs", params=params)
            resp.raise_for_status()
            data = cast(Dict[str, Any], resp.json())

        raw_lines = data.get("lines")
        if isinstance(raw_lines, list):
            str_lines = [str(line) for line in raw_lines]
            capped_lines, truncated, measured_bytes = _truncate_log_lines_tail(
                str_lines, MAX_CONTEXT_BYTES
            )
            data["lines"] = capped_lines
            data["truncated"] = bool(data.get("truncated", False)) or truncated
            data["total_bytes"] = max(int(data.get("total_bytes") or 0), measured_bytes)
        elif isinstance(raw_lines, str):
            capped_text, truncated, measured_bytes = _truncate_utf8_head(
                raw_lines, MAX_CONTEXT_BYTES
            )
            data["lines"] = capped_text
            data["truncated"] = bool(data.get("truncated", False)) or truncated
            data["total_bytes"] = max(int(data.get("total_bytes") or 0), measured_bytes)

        return data

    def get_job_run_summary(self, job_id: str, run_id: str) -> Dict[str, Any]:
        """Get bounded summary for a batch job run."""
        self._require_auth()
        with self._client("get_job_run_summary") as client:
            resp = client.get(f"/batch-jobs/{job_id}/runs/{run_id}/summary")
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def list_knowledge(
        self,
        workload_id: Optional[str] = None,
        doc_type: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """List tenancy-scoped OKF knowledge documents (limit clamped to 1..50)."""
        self._require_auth()
        params: Dict[str, Any] = {
            "limit": _clamp(limit, MIN_LIST_LIMIT, MAX_LIST_LIMIT),
        }
        if workload_id is not None:
            params["workload_id"] = workload_id
        if doc_type is not None:
            params["doc_type"] = doc_type
        if tag is not None:
            params["tag"] = tag

        with self._client("list_knowledge") as client:
            resp = client.get("/knowledge", params=params)
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def read_knowledge(self, document_id: str) -> Dict[str, Any]:
        """Read an OKF knowledge document with content defensively capped at 16 KiB."""
        self._require_auth()
        with self._client("read_knowledge") as client:
            resp = client.get(f"/knowledge/{document_id}")
            resp.raise_for_status()
            data = cast(Dict[str, Any], resp.json())

        content = data.get("content")
        if isinstance(content, str):
            capped, truncated, measured_bytes = _truncate_utf8_head(
                content, MAX_CONTEXT_BYTES
            )
            data["content"] = capped
            data["truncated"] = bool(data.get("truncated", False)) or truncated
            data["total_bytes"] = max(int(data.get("total_bytes") or 0), measured_bytes)

        return data

    def deploy_preview(
        self,
        workload_id: str,
        validation_hash: str,
        image: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deploy a preview revision for a containerized workload."""
        self._require_auth()
        stripped_hash = validation_hash.strip()
        if not stripped_hash:
            raise ValueError("validation_hash must be a non-empty string.")

        payload: Dict[str, Any] = {"validation_hash": stripped_hash}
        if image is not None and image.strip():
            payload["image"] = image.strip()
        if config is not None:
            payload["config"] = config

        with self._client("deploy_preview") as client:
            resp = client.post(
                f"/workloads/{workload_id}/deploy-preview",
                json=payload,
            )
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def deploy_spa(
        self,
        name: str,
        version: str,
        validation_hash: str,
        bundle_zip: Path,
    ) -> Dict[str, Any]:
        """Publish a static SPA zip bundle to Cloudflare R2."""
        self._require_auth()
        stripped_hash = validation_hash.strip()
        if not stripped_hash:
            raise ValueError("validation_hash must be a non-empty string.")

        bundle = Path(bundle_zip)
        with (
            bundle.open("rb") as f,
            self._client("deploy_spa", headers=self._multipart_headers()) as client,
        ):
            resp = client.post(
                "/workloads/spa",
                data={
                    "name": name,
                    "version": version,
                    "validation_hash": stripped_hash,
                },
                files={"bundle": (bundle.name, f, "application/zip")},
            )
            resp.raise_for_status()
            return cast(Dict[str, Any], resp.json())

    def deploy_prod(
        self,
        workload_id: str,
        approval_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Promote a workload to production (may return 202 pending approval)."""
        self._require_auth()
        payload: Dict[str, Any] = {}
        if approval_id is not None:
            payload["approval_id"] = approval_id

        with self._client("deploy_prod") as client:
            resp = client.post(f"/workloads/{workload_id}/deploy-prod", json=payload)
            resp.raise_for_status()
            return self._parse_mutation_response(resp)

    def trigger_batch(
        self,
        job_id: str,
        parameters: Optional[Dict[str, Any]] = None,
        approval_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Trigger a batch job run (may return 202 pending approval)."""
        self._require_auth()
        payload: Dict[str, Any] = {}
        if parameters is not None:
            payload["parameters"] = parameters
        if approval_id is not None:
            payload["approval_id"] = approval_id

        with self._client("trigger_batch") as client:
            resp = client.post(f"/batch-jobs/{job_id}/runs", json=payload)
            resp.raise_for_status()
            return self._parse_mutation_response(resp)

    def rollback_workload(
        self,
        workload_id: str,
        target_revision: Optional[int] = None,
        approval_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Rollback a workload to a previous revision (may return 202 pending approval)."""
        self._require_auth()
        payload: Dict[str, Any] = {}
        if target_revision is not None:
            payload["target_revision"] = target_revision
        if approval_id is not None:
            payload["approval_id"] = approval_id

        with self._client("rollback_workload") as client:
            resp = client.post(f"/workloads/{workload_id}/rollback", json=payload)
            resp.raise_for_status()
            return self._parse_mutation_response(resp)

    def delete_spa(self, workload_id: str) -> Dict[str, Any]:
        """Delete a deployed SPA workload (returns {} on HTTP 204)."""
        self._require_auth()
        with self._client("delete_spa") as client:
            resp = client.delete(f"/workloads/spa/{workload_id}")
            resp.raise_for_status()
            if resp.status_code == 204 or not resp.content:
                return {}
            return cast(Dict[str, Any], resp.json())

    def delete_batch_job(self, job_id: str) -> Dict[str, Any]:
        """Delete a batch job (returns {} on HTTP 204)."""
        self._require_auth()
        with self._client("delete_batch_job") as client:
            resp = client.delete(f"/batch-jobs/{job_id}")
            resp.raise_for_status()
            if resp.status_code == 204 or not resp.content:
                return {}
            return cast(Dict[str, Any], resp.json())
