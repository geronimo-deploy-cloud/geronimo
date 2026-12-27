"""Tests for geronimo CLI commands."""

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from geronimo.cli.main import app


runner = CliRunner()


def _strip_ansi(text: str) -> str:
    """Strip ANSI escape/color codes from terminal output."""
    ansi_escape = re.compile(r"\x1b\[[0-9;]*m|\x1b\([0-9;]*H")
    return ansi_escape.sub("", text)


class TestCLIVersion:
    """Tests for version command."""

    def test_version_flag(self):
        """Test --version flag."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "Geronimo" in result.output


class TestCLIInit:
    """Tests for init command."""

    def test_init_help(self):
        """Test init --help."""
        result = runner.invoke(app, ["init", "--help"])
        assert result.exit_code == 0
        assert "Initialize" in result.output or "init" in result.output

    def test_init_creates_project(self, temp_dir):
        """Test init creates project structure."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "test-project",
                "--framework", "sklearn",
                "--template", "realtime",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        assert (temp_dir / "test-project").exists()
        assert (temp_dir / "test-project" / "geronimo.yaml").exists()
        assert (temp_dir / "test-project" / "pyproject.toml").exists()

    def test_init_realtime_creates_sdk_files(self, temp_dir):
        """Test realtime template creates SDK endpoint and app.py."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "rt-test",
                "--template", "realtime",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        project_dir = temp_dir / "rt-test"
        pkg_dir = project_dir / "src" / "rt_test"
        sdk_dir = pkg_dir / "sdk"
        
        # Check SDK files exist
        assert sdk_dir.exists()
        assert (sdk_dir / "endpoint.py").exists()
        assert (sdk_dir / "model.py").exists()
        assert (sdk_dir / "features.py").exists()
        assert not (sdk_dir / "monitoring_config.py").exists()
        assert not (pkg_dir / "monitoring").exists()
        
        # Check app.py wrapper exists
        assert (pkg_dir / "app.py").exists()
        
        # Check endpoint has demo mode (not NotImplementedError)
        endpoint_content = (sdk_dir / "endpoint.py").read_text()
        assert "demo_mode" in endpoint_content
        assert "def initialize" in endpoint_content

    def test_init_creates_experiments_directory(self, temp_dir):
        """Test init creates experiments/ alongside sdk/."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "exp-test",
                "--template", "realtime",
                "--output", str(temp_dir),
            ],
        )

        assert result.exit_code == 0
        project_dir = temp_dir / "exp-test"
        pkg_dir = project_dir / "src" / "exp_test"
        experiments_dir = pkg_dir / "experiments"

        assert experiments_dir.exists()
        assert (experiments_dir / "__init__.py").exists()
        init_content = (experiments_dir / "__init__.py").read_text()
        assert "ad-hoc" in init_content
        assert "excluded" in init_content or "production" in init_content

    def test_init_batch_creates_experiments_directory(self, temp_dir):
        """Test batch template also creates experiments/ alongside sdk/."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "exp-batch",
                "--template", "batch",
                "--output", str(temp_dir),
            ],
        )

        assert result.exit_code == 0
        project_dir = temp_dir / "exp-batch"
        pkg_dir = project_dir / "src" / "exp_batch"
        experiments_dir = pkg_dir / "experiments"

        assert experiments_dir.exists()
        init_content = (experiments_dir / "__init__.py").read_text()
        assert "ad-hoc" in init_content

    def test_init_batch_creates_sdk_files(self, temp_dir):
        """Test batch template creates SDK pipeline and flow.py."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "batch-test",
                "--template", "batch",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        project_dir = temp_dir / "batch-test"
        pkg_dir = project_dir / "src" / "batch_test"
        sdk_dir = pkg_dir / "sdk"
        
        # Check SDK files exist
        assert sdk_dir.exists()
        assert (sdk_dir / "pipeline.py").exists()
        assert (sdk_dir / "model.py").exists()
        assert not (sdk_dir / "monitoring_config.py").exists()
        assert not (pkg_dir / "monitoring").exists()
        
        # Check flow.py wrapper exists
        assert (pkg_dir / "flow.py").exists()
        
        # Check pipeline has demo mode
        pipeline_content = (sdk_dir / "pipeline.py").read_text()
        assert "demo_mode" in pipeline_content
        
        # Check metaflow is in dependencies and evidently is removed
        pyproject = (project_dir / "pyproject.toml").read_text()
        assert "metaflow" in pyproject
        assert "evidently" not in pyproject

    def test_init_batch_includes_metaflow_dependency(self, temp_dir):
        """Test batch template includes metaflow in dependencies."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "mf-test",
                "--template", "batch",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        pyproject = (temp_dir / "mf-test" / "pyproject.toml").read_text()
        assert "metaflow" in pyproject

    def test_init_realtime_includes_fastapi_dependency(self, temp_dir):
        """Test realtime template includes fastapi in dependencies."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "fa-test",
                "--template", "realtime",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        pyproject = (temp_dir / "fa-test" / "pyproject.toml").read_text()
        assert "fastapi" in pyproject
        assert "uvicorn" in pyproject

    def test_init_batch_readme_content(self, temp_dir):
        """Test batch template generates batch-specific README."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "readme-batch",
                "--template", "batch",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        readme = (temp_dir / "readme-batch" / "README.md").read_text()
        
        # Should reference batch concepts
        assert "batch pipeline" in readme.lower()
        assert "flow" in readme
        assert "pipeline" in readme
        
        # Should NOT reference realtime concepts
        assert "uvicorn" not in readme
        assert "FastAPI" not in readme

    def test_init_realtime_readme_content(self, temp_dir):
        """Test realtime template generates realtime-specific README."""
        result = runner.invoke(
            app,
            [
                "init",
                "--name", "readme-rt",
                "--template", "realtime",
                "--output", str(temp_dir),
            ],
        )
        
        assert result.exit_code == 0
        readme = (temp_dir / "readme-rt" / "README.md").read_text()
        
        # Should reference realtime concepts
        assert "uvicorn" in readme
        assert "model serving" in readme.lower()
        
        # Should NOT reference batch concepts
        assert "batch pipeline" not in readme.lower()



    def _run_init(self, temp_dir, name, template, extra_args=None):
        args = ["init", "--name", name, "--template", template, "--output", str(temp_dir)]
        if extra_args:
            args.extend(extra_args)
        return runner.invoke(app, args)

    def test_init_rejects_target_flag(self, temp_dir):
        """Test init rejects the removed --target flag."""
        result = self._run_init(temp_dir, "demo", "realtime", ["--target", "aws"])
        assert result.exit_code != 0
        assert "--target" in _strip_ansi(result.output)

    def test_init_realtime_readme_gdc_deploy(self, temp_dir):
        """Realtime README lists GDC deploy commands and no legacy infrastructure."""
        result = self._run_init(temp_dir, "readme-rt", "realtime")
        assert result.exit_code == 0
        readme = (temp_dir / "readme-rt" / "README.md").read_text()
        assert "geronimo auth login" in readme
        assert "geronimo deploy up" in readme
        assert "readme_rt.app:app" in readme
        assert "api.main:app" not in readme
        assert "monitoring/" not in readme
        assert "terraform" not in readme.lower()
        assert "azure-pipelines" not in readme.lower()
        assert "step-functions" not in readme.lower()

    def test_init_batch_readme_gdc_deploy(self, temp_dir):
        """Batch README lists GDC deploy commands and no legacy infrastructure."""
        result = self._run_init(temp_dir, "readme-batch", "batch")
        assert result.exit_code == 0
        readme = (temp_dir / "readme-batch" / "README.md").read_text()
        assert "geronimo auth login" in readme
        assert "geronimo deploy up" in readme
        assert "monitoring/" not in readme
        assert "terraform" not in readme.lower()
        assert "azure-pipelines" not in readme.lower()
        assert "step-functions" not in readme.lower()

        flow_source = (temp_dir / "readme-batch" / "src" / "readme_batch" / "flow.py").read_text()
        pipeline_source = (temp_dir / "readme-batch" / "src" / "readme_batch" / "sdk" / "pipeline.py").read_text()
        assert "class ReadmeBatchBatchPipeline(" in pipeline_source
        assert "from readme_batch.sdk.pipeline import ReadmeBatchBatchPipeline" in flow_source
        assert "ReadmeBatchBatchPipeline()" in flow_source
        assert "ScoringPipeline" not in flow_source

    def test_init_excludes_pulumi_deps_realtime(self, temp_dir):
        """Realtime init does NOT include pulumi dependencies."""
        result = self._run_init(temp_dir, "no-pulumi-rt", "realtime")
        assert result.exit_code == 0
        pyproject = (temp_dir / "no-pulumi-rt" / "pyproject.toml").read_text()
        pulumi_dep_pattern = re.compile(r'"pulumi[-\w]*[><=!]', re.IGNORECASE)
        assert not pulumi_dep_pattern.search(pyproject), "init should not include pulumi dependencies"

    def test_init_excludes_pulumi_deps_batch(self, temp_dir):
        """Batch init does NOT include pulumi dependencies."""
        result = self._run_init(temp_dir, "no-pulumi-batch", "batch")
        assert result.exit_code == 0
        pyproject = (temp_dir / "no-pulumi-batch" / "pyproject.toml").read_text()
        pulumi_dep_pattern = re.compile(r'"pulumi[-\w]*[><=!]', re.IGNORECASE)
        assert not pulumi_dep_pattern.search(pyproject), "init should not include pulumi dependencies"

    def test_init_rejects_both_template(self, temp_dir):
        """Test init rejects the removed 'both' template."""
        result = self._run_init(temp_dir, "demo", "both")
        assert result.exit_code != 0
        assert "invalid template" in _strip_ansi(result.output).lower()

    def test_init_help_documents_only_realtime_and_batch(self):
        """Test init --help documents only realtime and batch templates."""
        result = runner.invoke(app, ["init", "--help"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output).lower()
        assert "realtime" in output
        assert "batch" in output
        assert "both" not in output

    def test_project_generator_rejects_both_template(self, temp_dir):
        """Test ProjectGenerator rejects template='both' with ValueError."""
        from geronimo.generators.project import ProjectGenerator

        with pytest.raises(ValueError, match="Invalid template"):
            ProjectGenerator(
                project_name="demo",
                output_dir=str(temp_dir),
                template="both",
            )



class TestCLIKeys:
    """Tests for keys commands."""

    def test_keys_help(self):
        """Test keys --help."""
        result = runner.invoke(app, ["keys", "--help"])
        assert result.exit_code == 0
        assert "create" in result.output
        assert "list" in result.output

    def test_keys_create(self, temp_dir):
        """Test creating an API key."""
        keys_file = temp_dir / "keys.json"
        result = runner.invoke(
            app,
            [
                "keys", "create",
                "--name", "test-key",
                "--scopes", "predict",
                "--keys-file", str(keys_file),
            ],
        )
        
        assert result.exit_code == 0
        assert "created successfully" in result.output
        assert "gdc_" in result.output
        assert keys_file.exists()

    def test_keys_list(self, temp_dir):
        """Test listing API keys."""
        keys_file = temp_dir / "keys.json"
        
        # Create a key first
        runner.invoke(
            app,
            [
                "keys", "create",
                "--name", "list-test",
                "--keys-file", str(keys_file),
            ],
        )
        
        # List keys
        result = runner.invoke(
            app,
            ["keys", "list", "--keys-file", str(keys_file)],
        )
        
        assert result.exit_code == 0
        assert "list-test" in result.output


class TestCLIKeysSync:
    """Tests for keys sync command."""

    def test_keys_sync_help(self):
        """Test sync --help shows options."""
        result = runner.invoke(app, ["keys", "sync", "--help"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "sync" in output.lower()
        assert "--key-ids" in output
        assert "--interactive" in output

    def test_keys_sync_no_keys(self, temp_dir):
        """Test sync with no local keys."""
        keys_file = temp_dir / "empty_keys.json"
        keys_file.write_text('{"keys": {}}')
        
        result = runner.invoke(
            app,
            ["keys", "sync", "--keys-file", str(keys_file)],
        )
        
        assert result.exit_code == 0
        assert "No local API keys found" in result.output

    def test_keys_sync_missing_key_ids(self, temp_dir):
        """Test sync with non-existent key IDs."""
        keys_file = temp_dir / "keys.json"
        
        # Create a key
        runner.invoke(
            app,
            ["keys", "create", "--name", "real-key", "--keys-file", str(keys_file)],
        )
        
        # Try to sync a non-existent key
        result = runner.invoke(
            app,
            ["keys", "sync", "--keys-file", str(keys_file), "--key-ids", "nonexistent"],
        )
        
        assert result.exit_code == 1
        assert "No matching keys found" in result.output

    def test_keys_sync_specific_keys(self, temp_dir, monkeypatch):
        """Test sync with specific key IDs."""
        from unittest.mock import MagicMock
        
        keys_file = temp_dir / "keys.json"
        
        # Create two keys
        runner.invoke(
            app,
            ["keys", "create", "--name", "key-1", "--keys-file", str(keys_file)],
        )
        runner.invoke(
            app,
            ["keys", "create", "--name", "key-2", "--keys-file", str(keys_file)],
        )
        
        # Get the key IDs
        import json
        data = json.loads(keys_file.read_text())
        key_ids = list(data["keys"].keys())
        
        # Mock the cloud client
        mock_instance = MagicMock()
        mock_instance.sync_keys.return_value = {"synced": 1, "skipped": 0}
        mock_client_class = MagicMock(return_value=mock_instance)
        
        monkeypatch.setattr("geronimo.gdc.client.GeronimoCloudClient", mock_client_class)
        
        # Sync only the first key
        result = runner.invoke(
            app,
            ["keys", "sync", "--keys-file", str(keys_file), "--key-ids", key_ids[0]],
        )
        
        assert result.exit_code == 0
        assert "Keys synced to Geronimo Cloud" in result.output
        
        # Verify only one key was synced
        call_args = mock_instance.sync_keys.call_args
        assert len(call_args[0][0]) == 1

    def test_keys_sync_not_authenticated(self, temp_dir, monkeypatch):
        """Test sync without authentication."""
        from unittest.mock import MagicMock
        
        keys_file = temp_dir / "keys.json"
        
        # Create a key
        runner.invoke(
            app,
            ["keys", "create", "--name", "auth-test", "--keys-file", str(keys_file)],
        )
        
        # Mock the cloud client to raise auth error
        mock_instance = MagicMock()
        mock_instance.sync_keys.side_effect = RuntimeError(
            "Not authenticated. Run 'geronimo auth login' first."
        )
        mock_client_class = MagicMock(return_value=mock_instance)
        
        monkeypatch.setattr("geronimo.gdc.client.GeronimoCloudClient", mock_client_class)
        
        result = runner.invoke(
            app,
            ["keys", "sync", "--keys-file", str(keys_file)],
        )
        
        assert result.exit_code == 1
        assert "Not authenticated" in result.output
        assert "geronimo auth login" in result.output


class TestCLIGenerate:
    """Tests for generate commands."""

    def test_generate_help(self):
        """Test generate --help lists dockerfile only."""
        result = runner.invoke(app, ["generate", "--help"])
        assert result.exit_code == 0
        assert "dockerfile" in result.output.lower()
        assert "terraform" not in result.output.lower()
        assert "pipeline" not in result.output.lower()
        assert not re.search(r'\ball\b', result.output, re.IGNORECASE)


class TestCLIDeploy:
    """Tests for deploy commands."""

    def test_deploy_up_help_omits_target_and_stack(self):
        """Test deploy up --help omits --target and --stack."""
        result = runner.invoke(app, ["deploy", "up", "--help"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "--target" not in output
        assert "--stack" not in output

    def test_deploy_destroy_help_omits_target_and_stack(self):
        """Test deploy destroy --help omits --target and --stack."""
        result = runner.invoke(app, ["deploy", "destroy", "--help"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "--target" not in output
        assert "--stack" not in output
        assert "--purge-db" in output

    def test_deploy_destroy_passes_purge_db_false_by_default(self):
        """Test deploy destroy defaults purge_db to False."""
        with patch("geronimo.gdc.target.GeronimoCloudTarget") as mock_target_cls:
            result = runner.invoke(app, ["deploy", "destroy", "--project", "my-proj", "--force"])
        assert result.exit_code == 0
        mock_target_cls.assert_called_once_with(project="my-proj")
        mock_target_cls.return_value.destroy.assert_called_once_with(purge_db=False)

    def test_deploy_destroy_passes_purge_db_flag(self):
        """Test deploy destroy --purge-db forwards purge_db=True and warns in prompt."""
        with patch("geronimo.gdc.target.GeronimoCloudTarget") as mock_target_cls:
            result = runner.invoke(
                app,
                ["deploy", "destroy", "--project", "my-proj", "--purge-db"],
                input="y\n",
            )
        assert result.exit_code == 0
        assert "permanently delete the database" in result.output
        mock_target_cls.assert_called_once_with(project="my-proj")
        mock_target_cls.return_value.destroy.assert_called_once_with(purge_db=True)

    def test_deploy_status_without_database(self):
        """Test deploy status omits Database section when absent."""
        with patch("geronimo.gdc.client.GeronimoCloudClient") as mock_client_cls:
            mock_client_cls.return_value.get_status.return_value = {
                "status": "running",
            }
            result = runner.invoke(app, ["deploy", "status", "--deployment-id", "dep-1"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "Status for dep-1: running" in output
        assert "Database:" not in output

    def test_deploy_status_with_database(self):
        """Test deploy status renders non-secret database status from GDC #54 schema."""
        with patch("geronimo.gdc.client.GeronimoCloudClient") as mock_client_cls:
            mock_client_cls.return_value.get_status.return_value = {
                "status": "running",
                "database": {
                    "transactional_status": "ready",
                    "provider": "cnpg",
                    "extensions": ["postgis", "pgvector"],
                    "analytical_bound": True,
                },
            }
            result = runner.invoke(app, ["deploy", "status", "--deployment-id", "dep-2"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "Status for dep-2: running" in output
        assert "Database:" in output
        assert "Transactional: ready" in output
        assert "Provider: cnpg" in output
        assert "Extensions: postgis, pgvector" in output
        assert "Analytical bound: yes" in output

    def test_deploy_status_with_minimal_database(self):
        """Test deploy status handles null provider, empty extensions, and unbound analytical DB."""
        with patch("geronimo.gdc.client.GeronimoCloudClient") as mock_client_cls:
            mock_client_cls.return_value.get_status.return_value = {
                "status": "running",
                "database": {
                    "transactional_status": "disabled",
                    "provider": None,
                    "extensions": [],
                    "analytical_bound": False,
                },
            }
            result = runner.invoke(app, ["deploy", "status", "--deployment-id", "dep-3"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "Database:" in output
        assert "Transactional: disabled" in output
        assert "Provider:" not in output
        assert "Extensions: none" in output
        assert "Analytical bound: no" in output
