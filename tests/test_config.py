"""Tests for geronimo.config module."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from geronimo.config.loader import load_config, save_config
from geronimo.config.schema import (
    AlertConfig,
    AlertType,
    GeronimoConfig,
    ProjectConfig,
    ModelConfig,
    ModelType,
    MLFramework,
    MonitoringConfig,
)
from geronimo.validation.engine import ValidationEngine


class TestGeronimoConfig:
    """Tests for GeronimoConfig schema."""

    def test_basic_config(self):
        """Test creating a basic config."""
        config = GeronimoConfig(
            project=ProjectConfig(name="test", version="1.0.0"),
            model=ModelConfig(
                type=ModelType.REALTIME,
                framework=MLFramework.SKLEARN,
                artifact_path="models/model.joblib",
            ),
        )
        assert config.project.name == "test"
        assert config.model.type == ModelType.REALTIME

    def test_config_defaults(self):
        """Test config default values."""
        config = GeronimoConfig(
            project=ProjectConfig(name="test", version="1.0.0"),
            model=ModelConfig(
                type=ModelType.REALTIME,
                framework=MLFramework.SKLEARN,
                artifact_path="model.joblib",
            ),
        )
        # Runtime should have defaults
        assert config.runtime.python_version == "3.11"


class TestConfigLoader:
    """Tests for config loading and saving."""

    def test_save_and_load_config(self, temp_dir: Path):
        """Test saving and loading config."""
        config = GeronimoConfig(
            project=ProjectConfig(
                name="test-project",
                version="1.0.0",
                description="Test",
            ),
            model=ModelConfig(
                type=ModelType.REALTIME,
                framework=MLFramework.SKLEARN,
                artifact_path="models/model.joblib",
            ),
        )
        
        config_path = temp_dir / "geronimo.yaml"
        save_config(config, config_path)
        
        assert config_path.exists()
        
        loaded = load_config(config_path)
        assert loaded.project.name == "test-project"
        assert loaded.model.framework == MLFramework.SKLEARN

    def test_load_minimal_config(self, temp_dir: Path):
        """Test loading minimal YAML config."""
        config_path = temp_dir / "geronimo.yaml"
        config_path.write_text("""
project:
  name: minimal
  version: "1.0.0"

model:
  type: realtime
  framework: sklearn
  artifact_path: model.joblib
""")
        
        config = load_config(config_path)
        assert config.project.name == "minimal"

    def test_load_nonexistent_config(self, temp_dir: Path):
        """Test error on missing config file."""
        with pytest.raises(FileNotFoundError):
            load_config(temp_dir / "nonexistent.yaml")

    def test_load_invalid_yaml(self, temp_dir: Path):
        """Test error on invalid YAML."""
        config_path = temp_dir / "bad.yaml"
        config_path.write_text("invalid: yaml: syntax:")
        
        with pytest.raises(Exception):  # YAML parse error
            load_config(config_path)


class TestRemovedFields:
    """Tests confirming removed self-deploy fields are rejected."""

    def _base_kwargs(self):
        return {
            "project": ProjectConfig(name="test", version="1.0.0"),
            "model": ModelConfig(
                type=ModelType.REALTIME,
                framework=MLFramework.SKLEARN,
                artifact_path="models/model.joblib",
            ),
        }

    def test_rejects_infrastructure_vpc_id(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                infrastructure={"cpu": 512, "memory": 1024, "vpc_id": "vpc-123"},
            )

    def test_rejects_infrastructure_subnets(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                infrastructure={"cpu": 512, "memory": 1024, "subnets": ["subnet-1"]},
            )

    def test_rejects_infrastructure_security_groups(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                infrastructure={
                    "cpu": 512,
                    "memory": 1024,
                    "security_groups": ["sg-1"],
                },
            )

    def test_rejects_batch_backend(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                batch={"enabled": True, "backend": "step-functions"},
            )

    def test_rejects_batch_step_functions(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                batch={
                    "enabled": True,
                    "step_functions": {"object_store_root": "s3://metaflow-data"},
                },
            )

    def test_rejects_batch_airflow(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                batch={
                    "enabled": True,
                    "airflow": {"connection_id": "astronomer_default"},
                },
            )

    def test_rejects_deployment_container_registry(self):
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                deployment={
                    "environments": [{"name": "dev"}],
                    "container_registry": "123.dkr.ecr.us-east-1.amazonaws.com/x",
                },
            )

    def test_rejects_monitoring_dashboard_enabled(self):
        with pytest.raises(ValidationError):
            MonitoringConfig(dashboard_enabled=True)
        with pytest.raises(ValidationError):
            GeronimoConfig(
                **self._base_kwargs(),
                monitoring={"dashboard_enabled": True},
            )

    def test_rejects_alert_type_ado_workitem(self):
        with pytest.raises(ValueError):
            AlertType("ado_workitem")
        with pytest.raises(ValidationError):
            AlertConfig(type="ado_workitem")


class TestExampleConfigs:
    """Tests loading the shipped example configs."""

    def test_iris_realtime_example_loads_and_validates(self):
        config = load_config("examples/iris-realtime/geronimo.yaml")
        result = ValidationEngine().validate(config)
        assert result.is_valid is True, result.errors

    def test_iris_batch_example_loads_and_validates(self):
        config = load_config("examples/iris-batch/geronimo.yaml")
        result = ValidationEngine().validate(config)
        assert result.is_valid is True, result.errors


class TestUserConfig:
    """Tests for global user config and CLI config commands."""

    def test_artifact_config_has_no_s3_bucket(self):
        from geronimo.config.user_config import ArtifactConfig

        cfg = ArtifactConfig()
        assert cfg.backend == "local"
        assert not hasattr(cfg, "s3_bucket")

        with pytest.raises(TypeError):
            ArtifactConfig(s3_bucket="my-bucket")

    def test_set_config_value_rejects_s3(self, tmp_path: Path, monkeypatch):
        from geronimo.config import user_config

        monkeypatch.setattr(user_config, "USER_CONFIG_DIR", tmp_path)
        monkeypatch.setattr(user_config, "USER_CONFIG_FILE", tmp_path / "config.yaml")

        assert user_config.set_config_value("artifacts.backend", "s3") is False
        assert user_config.set_config_value("artifacts.s3_bucket", "my-bucket") is False
        assert user_config.set_config_value("artifacts.backend", "gdc") is True
        assert user_config.get_config_value("artifacts.backend") == "gdc"
        assert user_config.set_config_value("artifacts.backend", "local") is True
        assert user_config.get_config_value("artifacts.backend") == "local"

    def test_config_cli_excludes_s3(self, tmp_path: Path, monkeypatch):
        from typer.testing import CliRunner

        from geronimo.cli import config_cmd
        from geronimo.cli.main import app
        from geronimo.config import user_config

        config_file = tmp_path / "config.yaml"
        monkeypatch.setattr(user_config, "USER_CONFIG_DIR", tmp_path)
        monkeypatch.setattr(user_config, "USER_CONFIG_FILE", config_file)
        monkeypatch.setattr(config_cmd, "USER_CONFIG_FILE", config_file)

        runner = CliRunner()

        init_res = runner.invoke(app, ["config", "init"], input="s3\n")
        assert init_res.exit_code == 0
        assert "Store artifacts in your S3 bucket" not in init_res.output
        assert "Invalid backend: s3" in init_res.output
        assert "S3 Bucket" not in init_res.output

        show_res = runner.invoke(app, ["config", "show"])
        assert show_res.exit_code == 0
        assert "artifacts.s3_bucket" not in show_res.output

        set_res = runner.invoke(app, ["config", "set", "artifacts.backend", "s3"])
        assert set_res.exit_code == 1
        assert "artifacts.s3_bucket" not in set_res.output
        assert "local or gdc" in set_res.output
