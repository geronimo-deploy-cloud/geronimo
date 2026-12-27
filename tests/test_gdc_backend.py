"""Tests for GeronimoDeployCloudArtifactBackend."""

import pickle
from unittest.mock import MagicMock, patch, ANY

import pytest
from geronimo.artifacts.gdc_backend import GeronimoDeployCloudArtifactBackend
from geronimo.artifacts import ArtifactStore


class TestGeronimoDeployCloudArtifactBackend:
    """Tests for GDC Backend."""

    @pytest.fixture
    def mock_client(self):
        """Mock Geronimo Cloud Client."""
        client = MagicMock()
        client.api_url = "https://api.test/v1"
        client.headers = {"Authorization": "Bearer test"}
        client.token = "test-token"
        return client

    @pytest.fixture
    def backend(self, mock_client):
        """Backend instance with mock client."""
        return GeronimoDeployCloudArtifactBackend(
            project="test-project",
            version="1.0.0",
            client=mock_client
        )

    @patch("geronimo.gdc.http_utils.httpx.Client")
    def test_save_flow(self, mock_httpx, backend):
        """Test save flow: cloud-save -> upload -> confirm."""
        # Setup mocks
        mock_http = mock_httpx.return_value.__enter__.return_value
        
        # 1. cloud-save response
        mock_http.post.return_value.json.return_value = {
            "upload_url": "https://upload.test/123",
            "artifact_id": "artifact-123",
            "storage_uri": "gs://bucket/u/p/v/model"
        }
        
        # Execute
        uri, size = backend.save(
            "model", 
            {"data": 123}, 
            metadata={"type": "model"}
        )
        
        # Verify
        assert uri == "gs://bucket/u/p/v/model"
        
        # Check calls
        # 1. cloud-save
        mock_http.post.assert_any_call(
            "/artifacts/cloud-save",
            json={
                "project_name": "test-project",
                "version": "1.0.0",
                "name": "model",
                "metadata": {"type": "model"},
            }
        )
        
        # 3. confirm
        mock_http.post.assert_any_call(
            "/artifacts/artifact-123/confirm",
            json={"size_bytes": ANY}
        )

    @patch("geronimo.gdc.http_utils.httpx.Client")
    def test_load_flow(self, mock_httpx, backend):
        """Test load flow: cloud-load -> download -> deserialize."""
        mock_http = mock_httpx.return_value.__enter__.return_value
        
        # cloud-load response
        mock_http.post.return_value.json.return_value = {
            "download_url": "https://download.test/123"
        }
        
        # download response
        mock_http.get.return_value.content = pickle.dumps({"data": 123})
        
        # Execute
        # Case 1: Load by name (uses context)
        data = backend.load("model")
        assert data == {"data": 123}
        
        mock_http.post.assert_called_with(
            "/artifacts/cloud-load",
            json={
                "project_name": "test-project", 
                "version": "1.0.0", 
                "name": "model"
            }
        )
        
        # Case 2: Load by s3:// URI
        backend.load("s3://bucket/u/p/v/other.pkl")
        mock_http.post.assert_called_with(
            "/artifacts/cloud-load",
            json={
                "project_name": "p", 
                "version": "v", 
                "name": "other"
            }
        )

        # Case 3: Load by gs:// URI
        backend.load("gs://bucket/u/p/v/other")
        mock_http.post.assert_called_with(
            "/artifacts/cloud-load",
            json={
                "project_name": "p",
                "version": "v",
                "name": "other"
            }
        )

    @patch("geronimo.gdc.http_utils.httpx.Client")
    def test_list(self, mock_httpx, backend):
        """Test list artifacts."""
        mock_http = mock_httpx.return_value.__enter__.return_value
        mock_http.get.return_value.json.return_value = [
            {"storage_uri": "gs://bucket/a"},
            {"storage_uri": "gs://bucket/b"},
        ]
        
        uris = backend.list()
        assert len(uris) == 2
        assert "gs://bucket/a" in uris
        
        mock_http.get.assert_called_with(
            "/artifacts",
            params={"project_name": "test-project", "version": "1.0.0"}
        )

    @patch("geronimo.gdc.http_utils.httpx.Client")
    def test_delete(self, mock_httpx, backend):
        """Test delete artifact."""
        mock_http = mock_httpx.return_value.__enter__.return_value
        
        # 1. Search response
        mock_http.get.return_value.json.return_value = [{"id": "art-123", "name": "model"}]
        
        # Execute
        backend.delete("model")
        
        # Verify
        # Search
        mock_http.get.assert_called_with(
            "/artifacts",
            params={"project_name": "test-project", "version": "1.0.0"}
        )
        # Delete
        mock_http.delete.assert_called_with("/artifacts/art-123")


class TestArtifactStoreIntegration:
    """Test ArtifactStore integration with Cloud Backend."""
    
    def test_gdc_backend_selection(self):
        """Test that setting backend='gdc' uses the GDC backend."""
        from geronimo.config.user_config import UserConfig

        with (
            patch(
                "geronimo.config.user_config.load_user_config",
                return_value=UserConfig(),
            ),
            patch(
                "geronimo.artifacts.gdc_backend.GeronimoDeployCloudArtifactBackend"
            ) as MockBackend,
        ):
            # Setup mock
            mock_instance = MagicMock()
            mock_instance.save.return_value = ("s3://uri", 100)
            MockBackend.return_value = mock_instance
            
            # Create store
            store = ArtifactStore(
                project="p", 
                version="v", 
                backend="gdc"
            )
            
            # Verify backend init was called
            MockBackend.assert_called_with(project="p", version="v")
            
            # Verify save delegation
            uri = store.save("model", [1, 2, 3])
            assert uri == "s3://uri"
            mock_instance.save.assert_called_once()
            
            arg_name = mock_instance.save.call_args[0][0]
            assert arg_name == "model"

    def test_namespace_parameter(self):
        """Test namespace parameter is supported."""
        client = MagicMock()
        client.token = "test"
        
        backend = GeronimoDeployCloudArtifactBackend(
            project="p",
            version="v",
            namespace="shared",
            client=client
        )
        
        assert backend.namespace == "shared"

    def test_authentication_check(self):
        """Test that operations fail without authentication."""
        client = MagicMock()
        client.token = None  # No token
        
        backend = GeronimoDeployCloudArtifactBackend(
            project="p",
            version="v",
            client=client
        )
        
        with pytest.raises(RuntimeError, match="Not authenticated"):
            backend.save("model", {}, {})
        
        with pytest.raises(RuntimeError, match="Not authenticated"):
            backend.load("model")
        
        with pytest.raises(RuntimeError, match="Not authenticated"):
            backend.list()
        
        with pytest.raises(RuntimeError, match="Not authenticated"):
            backend.delete("model")


class TestGeronimoCloudClient:
    """Tests for GeronimoCloudClient contract alignment."""

    @pytest.fixture
    def client(self):
        from geronimo.gdc.client import GeronimoCloudClient

        return GeronimoCloudClient(api_url="https://api.test/v1", token="test-token")

    @patch("geronimo.gdc.client.api_client")
    def test_get_active_deployment_filters_running_and_project(self, mock_api_client, client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_http.get.return_value.json.return_value = {
            "deployments": [
                {"id": "dep-other", "project_name": "other-proj", "status": "running"},
                {"id": "dep-active", "project_name": "my-proj", "status": "active"},
                {"id": "dep-stopped", "project_name": "my-proj", "status": "stopped"},
                {"id": "dep-match", "project_name": "my-proj", "status": "running"},
            ]
        }

        assert client.get_active_deployment("my-proj") == "dep-match"
        mock_http.get.assert_called_once_with("/deployments")

        assert client.get_active_deployment("missing-proj") is None

    @patch("geronimo.gdc.client.api_client")
    def test_teardown_204_no_content(self, mock_api_client, client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_resp.json.side_effect = ValueError("No JSON body")
        mock_http.delete.return_value = mock_resp

        result = client.teardown("dep-123")

        assert result == {}
        mock_resp.raise_for_status.assert_called_once()
        mock_resp.json.assert_not_called()

    @patch("geronimo.gdc.client.api_client")
    def test_teardown_json_response(self, mock_api_client, client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "dep-123", "status": "terminated"}
        mock_http.delete.return_value = mock_resp

        assert client.teardown("dep-123") == {"id": "dep-123", "status": "terminated"}

    @patch("geronimo.gdc.client.api_client")
    def test_get_logs_joins_lines(self, mock_api_client, client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_http.get.return_value.json.return_value = {"logs": ["line 1", "line 2"]}

        assert client.get_logs("dep-123") == "line 1\nline 2"
        mock_http.get.assert_called_once_with("/deployments/dep-123/logs")

        mock_http.get.return_value.json.return_value = {}
        assert client.get_logs("dep-123") == ""

    @patch("geronimo.gdc.client.api_client")
    def test_list_artifacts_queries_project_and_version(self, mock_api_client, client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_http.get.return_value.json.return_value = [
            {"name": "estimator", "storage_uri": "gs://b/u/p/1.2.0/estimator"},
        ]

        result = client.list_artifacts("my-proj", version="1.2.0")

        assert len(result) == 1
        mock_http.get.assert_called_once_with(
            "/artifacts",
            params={"project_name": "my-proj", "version": "1.2.0"},
        )

    @patch("geronimo.gdc.client.transfer_client")
    @patch("geronimo.gdc.client.api_client")
    def test_deploy_project_includes_version_and_artifact_uris(
        self, mock_api_client, mock_transfer_client, client, tmp_path
    ):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_http.post.side_effect = [
            MagicMock(
                json=MagicMock(
                    return_value={"id": "dep-1", "upload_url": "https://upload.test/1"}
                )
            ),
            MagicMock(json=MagicMock(return_value={"id": "dep-1", "status": "building"})),
        ]
        zip_file = tmp_path / "project.zip"
        zip_file.write_bytes(b"zip")

        uris = {"estimator": "gs://b/u/p/1.2.0/estimator"}
        res = client.deploy_project(
            project_name="my-proj",
            config={"project": "my-proj"},
            zip_path=zip_file,
            version="1.2.0",
            artifact_uris=uris,
        )

        assert res["id"] == "dep-1"
        first_call = mock_http.post.call_args_list[0]
        assert first_call[0][0] == "/deployments"
        assert first_call[1]["json"] == {
            "project": "my-proj",
            "config": {"project": "my-proj"},
            "version": "1.2.0",
            "artifact_uris": uris,
        }


class TestGeronimoCloudTarget:
    """Tests for GeronimoCloudTarget contract alignment."""

    @pytest.fixture
    def target(self):
        from geronimo.gdc.target import GeronimoCloudTarget

        with patch("geronimo.gdc.target.GeronimoCloudClient"):
            return GeronimoCloudTarget(project="my-proj")

    @patch("geronimo.gdc.target.time.sleep")
    def test_wait_for_deployment_running(self, mock_sleep, target):
        target.client.get_status.side_effect = [
            {"id": "dep-1", "status": "pending"},
            {"id": "dep-1", "status": "running", "endpoint_url": "https://run.test"},
        ]

        result = target._wait_for_deployment("dep-1")

        assert result["status"] == "running"
        assert target.client.get_status.call_count == 2
        mock_sleep.assert_called_once_with(5)

    def test_wait_for_deployment_failed(self, target):
        target.client.get_status.return_value = {
            "id": "dep-1",
            "status": "failed",
            "error": "oom",
        }

        with pytest.raises(RuntimeError, match="oom"):
            target._wait_for_deployment("dep-1")

    def test_deployment_config_payload_with_geronimo_yaml(self, target, tmp_path, monkeypatch):
        from geronimo.config.schema import GeronimoConfig, InfrastructureConfig, ModelConfig, MonitoringConfig

        monkeypatch.chdir(tmp_path)
        (tmp_path / "geronimo.yaml").write_text("project:\n  name: my-proj\n")

        fake_cfg = GeronimoConfig(
            project={"name": "my-proj"},
            model=ModelConfig(mcp_enabled=False),
            infrastructure=InfrastructureConfig(cpu=2, memory=4096, gpu="nvidia-tesla-t4"),
            monitoring=MonitoringConfig(),
        )

        with patch("geronimo.gdc.target.load_config", return_value=fake_cfg) as mock_load:
            payload = target._deployment_config_payload()

        mock_load.assert_called_once()
        assert payload["infrastructure"]["cpu"] == 2
        assert payload["infrastructure"]["memory"] == 4096
        assert payload["infrastructure"]["gpu"] == "nvidia-tesla-t4"
        assert payload["monitoring"] == fake_cfg.monitoring.model_dump(mode="json")
        assert payload["model"]["mcp_enabled"] is False
        assert payload["model"]["framework"] == "sklearn"

    def test_deployment_config_payload_without_geronimo_yaml(self, target, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        payload = target._deployment_config_payload()

        assert payload == {
            "project": "my-proj",
            "version": "1.0.0",
            "target": "gdc",
            "region": "us-east-1",
        }
        assert "infrastructure" not in payload

    def test_destroy_uses_active_deployment_and_teardown(self, target):
        target.client.get_active_deployment.return_value = "dep-123"
        target.client.teardown.return_value = {}

        result = target.destroy()

        assert result == {}
        target.client.get_active_deployment.assert_called_once_with("my-proj")
        target.client.teardown.assert_called_once_with("dep-123")

    def test_deploy_passes_deduplicated_artifact_uris_and_yaml_version(
        self, target, tmp_path, monkeypatch
    ):
        from geronimo.config.schema import GeronimoConfig

        monkeypatch.chdir(tmp_path)
        (tmp_path / "geronimo.yaml").write_text("project:\n  name: my-proj\n  version: 2.1.0\n")
        (tmp_path / "app.py").write_text("print('hi')\n")

        fake_cfg = GeronimoConfig(project={"name": "my-proj", "version": "2.1.0"})
        target.client.list_artifacts.return_value = [
            {"name": "estimator", "storage_uri": "gs://b/u/my-proj/2.1.0/estimator-new"},
            {"name": "estimator", "storage_uri": "gs://b/u/my-proj/2.1.0/estimator-old"},
            {"name": "features", "storage_uri": "gs://b/u/my-proj/2.1.0/features"},
        ]
        target.client.deploy_project.return_value = {"id": "dep-1"}

        with patch("geronimo.gdc.target.load_config", return_value=fake_cfg):
            result = target.deploy(wait=False)

        assert result == {"id": "dep-1"}
        target.client.list_artifacts.assert_called_once_with(
            project_name="my-proj", version="2.1.0"
        )
        kwargs = target.client.deploy_project.call_args.kwargs
        assert kwargs["version"] == "2.1.0"
        assert kwargs["config"]["version"] == "2.1.0"
        assert kwargs["artifact_uris"] == {
            "estimator": "gs://b/u/my-proj/2.1.0/estimator-new",
            "features": "gs://b/u/my-proj/2.1.0/features",
        }

    def test_deploy_continues_when_no_artifacts_or_non_auth_error(
        self, target, tmp_path, monkeypatch
    ):
        import httpx

        monkeypatch.chdir(tmp_path)
        (tmp_path / "app.py").write_text("print('hi')\n")

        target.client.list_artifacts.return_value = []
        target.client.deploy_project.return_value = {"id": "dep-1"}
        target.deploy(wait=False)
        assert target.client.deploy_project.call_args.kwargs["artifact_uris"] is None

        resp = httpx.Response(503, request=httpx.Request("GET", "https://api.test/artifacts"))
        target.client.list_artifacts.side_effect = httpx.HTTPStatusError(
            "Service Unavailable", request=resp.request, response=resp
        )
        target.deploy(wait=False)
        assert target.client.deploy_project.call_args.kwargs["artifact_uris"] is None

    def test_deploy_propagates_auth_error_on_list_artifacts(
        self, target, tmp_path, monkeypatch
    ):
        import httpx

        monkeypatch.chdir(tmp_path)
        (tmp_path / "app.py").write_text("print('hi')\n")

        resp = httpx.Response(401, request=httpx.Request("GET", "https://api.test/artifacts"))
        target.client.list_artifacts.side_effect = httpx.HTTPStatusError(
            "Unauthorized", request=resp.request, response=resp
        )

        with pytest.raises(RuntimeError, match="Cloud deployment failed"):
            target.deploy(wait=False)
        target.client.deploy_project.assert_not_called()

    def test_deploy_does_not_swallow_unauthenticated_runtime_error(
        self, target, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "app.py").write_text("print('hi')\n")

        target.client.list_artifacts.side_effect = RuntimeError(
            "Not authenticated. Run 'geronimo auth login' first."
        )

        with pytest.raises(RuntimeError, match="Not authenticated"):
            target.deploy(wait=False)
        target.client.deploy_project.assert_not_called()
        assert "continuing without artifact_uris" not in caplog.text
