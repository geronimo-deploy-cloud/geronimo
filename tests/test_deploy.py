"""Tests for geronimo.deploy module."""

import pytest
from unittest.mock import patch, MagicMock

from pydantic import ValidationError

from geronimo.deploy.config import (
    DeploymentConfig,
    ArtifactStorageConfig,
    ServingConfig,
    BatchConfig,
)
from geronimo.deploy.targets import (
    get_available_targets,
    deploy,
    destroy,
)


# =============================================================================
# DeploymentConfig Tests
# =============================================================================

class TestDeploymentConfig:
    """Tests for DeploymentConfig model."""

    def test_minimal_config(self):
        """Test creating config with minimal required fields."""
        config = DeploymentConfig(project="test-project")

        assert config.project == "test-project"
        assert config.target == "gdc"
        assert config.region == "us-east-1"
        assert config.version == "1.0.0"

    def test_config_has_no_stack_name(self):
        """Test that DeploymentConfig has no stack_name field."""
        config = DeploymentConfig(project="test-project")

        assert not hasattr(config, "stack_name")
        assert "stack_name" not in DeploymentConfig.model_fields

    def test_full_config(self):
        """Test creating config with all fields."""
        config = DeploymentConfig(
            project="iris-classifier",
            version="2.0.0",
            target="gdc",
            region="us-central1",
            artifacts=ArtifactStorageConfig(
                bucket_prefix="my-artifacts",
                retention_days=30,
                versioning=False,
            ),
            serving=ServingConfig(
                cpu=2,
                memory=4096,
                min_replicas=2,
                max_replicas=20,
                port=9000,
            ),
            batch=BatchConfig(
                schedule="0 */4 * * *",
                timeout_minutes=120,
            ),
        )

        assert config.project == "iris-classifier"
        assert config.target == "gdc"
        assert config.region == "us-central1"
        assert config.artifacts.bucket_prefix == "my-artifacts"
        assert config.artifacts.retention_days == 30
        assert config.artifacts.versioning is False
        assert config.serving.cpu == 2
        assert config.serving.memory == 4096
        assert config.batch.schedule == "0 */4 * * *"

    def test_target_validation(self):
        """Test that only gdc target is accepted."""
        # Valid target
        config = DeploymentConfig(project="test", target="gdc")
        assert config.target == "gdc"

        # Invalid targets rejected
        for target in ["aws", "gcp", "azure", "invalid"]:
            with pytest.raises(ValidationError):
                DeploymentConfig(project="test", target=target)

    def test_default_artifact_config(self):
        """Test default artifact storage configuration."""
        config = DeploymentConfig(project="test")

        assert config.artifacts.bucket_prefix == "geronimo-artifacts"
        assert config.artifacts.retention_days == 90
        assert config.artifacts.versioning is True

    def test_serving_config_defaults(self):
        """Test default serving configuration values."""
        serving = ServingConfig()

        assert serving.cpu == 1
        assert serving.memory == 2048
        assert serving.min_replicas == 1
        assert serving.max_replicas == 10
        assert serving.port == 8000

    def test_batch_config_defaults(self):
        """Test default batch configuration values."""
        batch = BatchConfig()

        assert batch.schedule == "0 6 * * *"
        assert batch.timeout_minutes == 60


# =============================================================================
# Targets Module Tests
# =============================================================================

class TestGetAvailableTargets:
    """Tests for get_available_targets function."""

    def test_returns_gdc_only(self):
        """Test that only gdc is returned."""
        targets = get_available_targets()

        assert targets == ["gdc"]


class TestDeployFunction:
    """Tests for deploy function."""

    def test_deploy_calls_geronimo_cloud_target(self):
        """Test that deploy invokes GeronimoCloudTarget directly."""
        config = DeploymentConfig(project="test")
        mock_result = {"outputs": {"url": "https://example.com"}}
        mock_target = MagicMock()
        mock_target.deploy.return_value = mock_result

        with patch("geronimo.gdc.GeronimoCloudTarget", return_value=mock_target) as mock_cls:
            result = deploy(config)

            mock_cls.assert_called_once_with(config)
            mock_target.deploy.assert_called_once_with(None, wait=True)
            assert result == mock_result

    def test_deploy_with_component_parameter(self):
        """Test deploying specific component."""
        config = DeploymentConfig(project="test")
        mock_target = MagicMock()
        mock_target.deploy.return_value = {}

        with patch("geronimo.gdc.GeronimoCloudTarget", return_value=mock_target):
            deploy(config, component="artifacts", wait=False)

            mock_target.deploy.assert_called_once_with("artifacts", wait=False)

    def test_deploy_raises_for_unsupported_target(self):
        """Test that deploy raises ValueError for unsupported target."""
        config = DeploymentConfig(project="test")
        object.__setattr__(config, "target", "aws")

        with pytest.raises(ValueError, match="Unsupported target"):
            deploy(config)


class TestDestroyFunction:
    """Tests for destroy function."""

    def test_destroy_calls_geronimo_cloud_target(self):
        """Test that destroy invokes GeronimoCloudTarget directly."""
        config = DeploymentConfig(project="test")
        mock_result = {"summary": "destroyed"}
        mock_target = MagicMock()
        mock_target.destroy.return_value = mock_result

        with patch("geronimo.gdc.GeronimoCloudTarget", return_value=mock_target) as mock_cls:
            result = destroy(config)

            mock_cls.assert_called_once_with(config)
            mock_target.destroy.assert_called_once_with()
            assert result == mock_result

    def test_destroy_raises_for_unsupported_target(self):
        """Test that destroy raises ValueError for unsupported target."""
        config = DeploymentConfig(project="test")
        object.__setattr__(config, "target", "gcp")

        with pytest.raises(ValueError, match="Unsupported target"):
            destroy(config)


# =============================================================================
# Module Import Tests
# =============================================================================

class TestModuleExports:
    """Tests for module public API."""

    def test_deploy_module_exports(self):
        """Test that deploy module exports expected symbols."""
        from geronimo import deploy

        assert hasattr(deploy, "DeploymentConfig")
        assert hasattr(deploy, "deploy")
        assert hasattr(deploy, "destroy")
        assert hasattr(deploy, "get_available_targets")

    def test_config_module_exports(self):
        """Test that config classes are importable."""
        from geronimo.deploy.config import (
            DeploymentConfig,
            ArtifactStorageConfig,
            ServingConfig,
            BatchConfig,
        )

        assert DeploymentConfig is not None
        assert ArtifactStorageConfig is not None
        assert ServingConfig is not None
        assert BatchConfig is not None
