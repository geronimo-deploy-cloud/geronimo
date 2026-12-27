"""Cloud deployment target implementation."""

import logging
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, Any, Optional

import httpx

from geronimo.config.loader import load_config
from geronimo.gdc.client import GeronimoCloudClient

logger = logging.getLogger(__name__)


class GeronimoCloudTarget:
    """Deployment target for Geronimo Cloud."""

    project: str
    """The project name."""

    region: str
    """The cloud region."""

    version: str
    """The project version."""

    client: GeronimoCloudClient
    """Client for communicating with the cloud API."""

    def __init__(self, project: str, region: str = "us-east-1", version: str = "1.0.0"):
        self.project = project
        self.region = region
        self.version = version
        self.client = GeronimoCloudClient()

    def deploy(self, component: Optional[str] = None, wait: bool = True) -> Dict[str, Any]:
        """Deploy to Geronimo Cloud.
        
        Args:
            component: Optional component filter (ignored for now, full project deployed).
            wait: Whether to wait for deployment completion.
        
        Returns:
            Deployment result with status and URLs.
        """
        print(f"Deploying project '{self.project}' to Geronimo Cloud...")

        # 1. Package Project
        with tempfile.TemporaryDirectory() as temp_dir:
            zip_path = Path(temp_dir) / "project.zip"
            
            # Custom zip bundling to exclude unnecessary files
            def _should_include(path_str: str) -> bool:
                excludes = [".venv", "__pycache__", ".git", "models", ".geronimo"]
                if any(ex in path_str.split(os.sep) for ex in excludes):
                    return False
                if path_str.endswith(".pyc"):
                    return False
                return True

            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk("."):
                    for file in files:
                        file_path = os.path.join(root, file)
                        # Remove leading ./
                        arcname = os.path.relpath(file_path, ".")
                        if _should_include(arcname):
                            zf.write(file_path, arcname)
            
            # 2. Upload and Deploy
            try:
                config_payload = self._deployment_config_payload()
                version = config_payload.get("version", self.version)
                artifact_uris = self._resolve_artifact_uris(version)
                result = self.client.deploy_project(
                    project_name=self.project,
                    config=config_payload,
                    zip_path=zip_path,
                    version=version,
                    artifact_uris=artifact_uris or None,
                )
                
                deployment_id = result["id"]
                print(f"Deployment started: {deployment_id}")
                
                # 3. Poll for completion (if requested)
                if wait:
                    return self._wait_for_deployment(deployment_id)
                else:
                    return result
                
            except Exception as e:
                raise RuntimeError(f"Cloud deployment failed: {e}")

    def _deployment_config_payload(self) -> Dict[str, Any]:
        """Build the POST /v1/deployments config payload.

        Includes infrastructure/monitoring/model settings from geronimo.yaml
        (when present) so the GDC DeployerService and MonitoringService
        receive the schema they expect.
        """
        payload: Dict[str, Any] = {
            "project": self.project,
            "version": self.version,
            "target": "gdc",
            "region": self.region,
        }
        yaml_path = Path("geronimo.yaml")
        if yaml_path.exists():
            yaml_cfg = load_config(yaml_path)
            payload["version"] = yaml_cfg.project.version or self.version
            payload["infrastructure"] = yaml_cfg.infrastructure.model_dump(mode="json")
            payload["monitoring"] = yaml_cfg.monitoring.model_dump(mode="json")
            payload["model"] = yaml_cfg.model.model_dump(mode="json")
            if yaml_cfg.database is not None:
                payload["database"] = yaml_cfg.database.model_dump(mode="json")
        return payload

    def _resolve_artifact_uris(self, version: str) -> Dict[str, str]:
        """Resolve uploaded GDC artifact URIs for this project and version.

        Best-effort: returns an empty dict when no artifacts exist or when
        listing fails with a non-auth error, so projects without pre-trained
        GDC artifacts can still deploy. Auth errors (401/403) propagate.
        """
        try:
            artifacts = self.client.list_artifacts(
                project_name=self.project,
                version=version,
            )
        except httpx.HTTPStatusError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                raise
            logger.warning(
                "Failed to list GDC artifacts for %s:%s (%s); continuing without artifact_uris",
                self.project,
                version,
                e,
            )
            return {}
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(
                "Failed to list GDC artifacts for %s:%s (%s); continuing without artifact_uris",
                self.project,
                version,
                e,
            )
            return {}

        if not isinstance(artifacts, list):
            return {}

        # GDC returns artifacts ordered by created_at DESC; keep newest per name.
        artifact_uris: Dict[str, str] = {}
        for item in artifacts:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            uri = item.get("storage_uri")
            if name and uri and name not in artifact_uris:
                artifact_uris[name] = uri

        if not artifact_uris:
            logger.warning(
                "No GDC artifacts found for %s:%s; continuing without artifact_uris",
                self.project,
                version,
            )

        return artifact_uris

    def _wait_for_deployment(self, deployment_id: str, max_wait_seconds: int = 600) -> Dict[str, Any]:
        """Wait for deployment to complete."""
        print("Waiting for deployment to complete...")
        start_time = time.time()
        while True:
            if time.time() - start_time > max_wait_seconds:
                raise RuntimeError(f"Deployment {deployment_id} timed out after {max_wait_seconds} seconds")

            status = self.client.get_status(deployment_id)
            state = status.get("status")

            if state == "running":
                return status
            elif state in ("failed", "error", "cancelled"):
                raise RuntimeError(f"Deployment failed/cancelled: {status.get('error', state)}")

            time.sleep(5)

    def destroy(self, purge_db: bool = False) -> Dict[str, Any]:
        """Destroy cloud resources."""
        print(f"Teardown requested for project '{self.project}'")
        try:
            deployment_id = self.client.get_active_deployment(self.project)
            if not deployment_id:
                raise RuntimeError(f"No active cloud deployment found for project '{self.project}'")

            if purge_db:
                return self.client.teardown(deployment_id, purge_db=True)
            return self.client.teardown(deployment_id)
        except Exception as e:
            # Raise a clear message specifically for CLI handler
            raise RuntimeError(f"Cloud teardown failed: {e}")

    def logs(self, deployment_id: str) -> str:
        """Get logs."""
        return self.client.get_logs(deployment_id)
