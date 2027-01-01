"""Pytest configuration and fixtures."""

import json
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock

import pytest


# =============================================================================
# Directory and Path Fixtures
# =============================================================================

@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# =============================================================================
# Configuration Fixtures
# =============================================================================

@pytest.fixture
def keys_file(temp_dir: Path) -> Path:
    """Create a temporary keys file."""
    keys_path = temp_dir / "keys.json"
    keys_path.write_text(json.dumps({"keys": {}}))
    return keys_path


# =============================================================================
# Mock HTTP Client Fixtures
# =============================================================================

@pytest.fixture
def mock_http_client() -> MagicMock:
    """Mock httpx.Client for API testing.

    Example:
        def test_api_call(mock_http_client):
            mock_http_client.post.return_value.json.return_value = {"id": "123"}
            # ... test logic ...
    """
    client = MagicMock()

    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {}
    response.text = ""
    response.content = b""
    response.raise_for_status = MagicMock()

    client.get.return_value = response
    client.post.return_value = response
    client.put.return_value = response
    client.delete.return_value = response

    client.__enter__ = MagicMock(return_value=client)
    client.__exit__ = MagicMock(return_value=False)

    return client


@pytest.fixture
def mock_http_response() -> MagicMock:
    """Create a mock HTTP response.

    Example:
        def test_with_response(mock_http_response):
            mock_http_response.json.return_value = {"data": "value"}
            mock_http_response.status_code = 201
    """
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {}
    response.text = ""
    response.content = b""
    response.raise_for_status = MagicMock()
    return response


# =============================================================================
# Cloud Client Fixtures
# =============================================================================

@pytest.fixture
def mock_cloud_client() -> MagicMock:
    """Mock GeronimoCloudClient for testing.

    Example:
        def test_deploy(mock_cloud_client):
            mock_cloud_client.deploy_project.return_value = {"id": "deploy-123"}
    """
    client = MagicMock()
    client.api_url = "https://api.test.geronimo.cloud"
    client.token = "test-token"
    client.headers = {"Authorization": "Bearer test-token"}

    client.login.return_value = {
        "email": "test@example.com",
        "org": "test-org",
    }
    client.deploy_project.return_value = {
        "id": "deploy-123",
        "status": "pending",
        "upload_url": "https://storage.geronimo.cloud/upload/deploy-123",
    }
    client.get_status.return_value = {
        "id": "deploy-123",
        "status": "running",
        "endpoint_url": "https://deploy-123.geronimo.cloud",
    }
    client.sync_keys.return_value = {
        "synced": 1,
        "skipped": 0,
    }
    client.teardown.return_value = {
        "id": "deploy-123",
        "status": "terminated",
    }

    return client
