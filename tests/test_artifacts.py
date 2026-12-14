"""Tests for geronimo.artifacts module."""

import json
from pathlib import Path

import pytest

from geronimo.artifacts import ArtifactStore


class TestArtifactStore:
    """Tests for ArtifactStore class."""

    def test_local_store_creation(self, temp_dir: Path):
        """Test creating a local artifact store."""
        store = ArtifactStore(
            project="test-project",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        assert store.project == "test-project"
        assert store.version == "1.0.0"

    def test_save_and_load_artifact(self, temp_dir: Path):
        """Test saving and loading an artifact."""
        store = ArtifactStore(
            project="test",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        
        # Save a simple object
        test_data = {"key": "value", "number": 42}
        store.save("test-artifact", test_data)
        
        # Load it back
        loaded = store.get("test-artifact")
        assert loaded == test_data

    def test_save_with_tags(self, temp_dir: Path):
        """Test saving artifact with tags."""
        store = ArtifactStore(
            project="test",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        
        store.save(
            "model",
            {"weights": [1, 2, 3]},
            artifact_type="model",
            tags={"accuracy": "0.95"},
        )
        
        # Verify artifact exists
        loaded = store.get("model")
        assert loaded["weights"] == [1, 2, 3]

    def test_list_artifacts(self, temp_dir: Path):
        """Test listing artifacts."""
        store = ArtifactStore(
            project="test",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        
        store.save("artifact1", {"a": 1})
        store.save("artifact2", {"b": 2})
        
        artifacts = store.list()
        assert len(artifacts) >= 2

    def test_artifact_versioning(self, temp_dir: Path):
        """Test different versions are separate."""
        store_v1 = ArtifactStore(
            project="test",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        store_v2 = ArtifactStore(
            project="test",
            version="2.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        
        store_v1.save("model", {"version": 1})
        store_v2.save("model", {"version": 2})
        
        assert store_v1.get("model")["version"] == 1
        assert store_v2.get("model")["version"] == 2

    def test_artifact_not_found(self, temp_dir: Path):
        """Test error when artifact not found."""
        store = ArtifactStore(
            project="test",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        
        with pytest.raises(KeyError):
            store.get("nonexistent")

    def test_s3_backend_rejected(self, tmp_path: Path, monkeypatch):
        """Test that 's3' backend is no longer supported."""
        import geronimo.artifacts as artifacts_mod
        from geronimo.config import user_config

        monkeypatch.setattr(user_config, "USER_CONFIG_DIR", tmp_path)
        monkeypatch.setattr(user_config, "USER_CONFIG_FILE", tmp_path / "config.yaml")

        assert "S3ArtifactBackend" not in artifacts_mod.__all__

        with pytest.raises(ValueError, match="Unknown backend type: s3"):
            ArtifactStore(project="p", version="1.0.0", backend="s3")

    def test_s3_bucket_param_removed(self, temp_dir: Path, monkeypatch):
        """Test that ArtifactStore no longer accepts or stores s3_bucket."""
        from geronimo.config import user_config

        monkeypatch.setattr(user_config, "USER_CONFIG_DIR", temp_dir)
        monkeypatch.setattr(user_config, "USER_CONFIG_FILE", temp_dir / "config.yaml")

        store = ArtifactStore(
            project="p",
            version="1.0.0",
            backend="local",
            base_path=str(temp_dir),
        )
        assert not hasattr(store, "s3_bucket")

        with pytest.raises(TypeError):
            ArtifactStore(
                project="p",
                version="1.0.0",
                backend="local",
                s3_bucket="my-bucket",
            )
