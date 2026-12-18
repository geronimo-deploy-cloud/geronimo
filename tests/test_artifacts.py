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

    def test_mlflow_backend_exported(self):
        """Test that MLFlowArtifactBackend is properly re-exported (not None)."""
        import geronimo.artifacts as artifacts_mod
        from geronimo.artifacts import MLFlowArtifactBackend
        from geronimo.artifacts.mlflow_backend import MLFlowArtifactBackend as DirectCls

        assert "MLFlowArtifactBackend" in artifacts_mod.__all__
        assert MLFlowArtifactBackend is DirectCls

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


class TestContainerEnvAndFlatLayout:
    """Tests for ARTIFACT_BACKEND, GERONIMO_ARTIFACT_DIR, and flat GDC layout."""

    def test_artifact_store_respects_env_vars_over_user_config(
        self, tmp_path: Path, monkeypatch
    ):
        """ARTIFACT_BACKEND and GERONIMO_ARTIFACT_DIR override ~/.geronimo/config.yaml."""
        import pickle
        from geronimo.config import user_config

        cfg_dir = tmp_path / "home_cfg"
        cfg_dir.mkdir()
        (cfg_dir / "config.yaml").write_text("artifacts:\n  backend: gdc\n")
        monkeypatch.setattr(user_config, "USER_CONFIG_DIR", cfg_dir)
        monkeypatch.setattr(user_config, "USER_CONFIG_FILE", cfg_dir / "config.yaml")

        model_dir = tmp_path / "mnt_model"
        model_dir.mkdir()
        with open(model_dir / "estimator", "wb") as f:
            pickle.dump({"weights": [1, 2, 3]}, f)

        monkeypatch.setenv("ARTIFACT_BACKEND", "local")
        monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(model_dir))

        store = ArtifactStore.load(project="iris-realtime", version="1.0.0")
        assert store.backend == "local"
        assert store.base_path == str(model_dir)
        assert store.get("estimator") == {"weights": [1, 2, 3]}

    def test_explicit_args_override_env_vars(self, tmp_path: Path, monkeypatch):
        """Explicit backend and base_path kwargs take precedence over env vars."""
        monkeypatch.setenv("ARTIFACT_BACKEND", "gdc")
        monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(tmp_path / "env_dir"))

        explicit_dir = tmp_path / "explicit_dir"
        store = ArtifactStore(
            project="p",
            version="1.0.0",
            backend="local",
            base_path=str(explicit_dir),
        )
        assert store.backend == "local"
        assert store.base_path == str(explicit_dir)

    def test_local_backend_flat_file_loading(self, tmp_path: Path, monkeypatch):
        """LocalArtifactBackend loads flat files (<name>, <name>.pkl, <name>.json, <name>.joblib)."""
        import joblib
        import pickle
        from geronimo.artifacts.local_backend import LocalArtifactBackend

        monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(tmp_path))

        with open(tmp_path / "estimator", "wb") as f:
            pickle.dump("est-obj", f)
        with open(tmp_path / "scaler.pkl", "wb") as f:
            pickle.dump("scaler-obj", f)
        # GDC deployer.py writes raw pickle bytes to features.json
        with open(tmp_path / "features.json", "wb") as f:
            pickle.dump("features-obj", f)
        # Real JSON file also deserializes cleanly
        (tmp_path / "config.json").write_text(json.dumps({"threshold": 0.5}))
        # Real compressed joblib file
        joblib.dump({"weights": [1, 2]}, tmp_path / "model.joblib", compress=3)

        backend = LocalArtifactBackend(project="iris-realtime", version="1.0.0")
        assert backend.load("estimator") == "est-obj"
        assert backend.load("scaler") == "scaler-obj"
        assert backend.load("features") == "features-obj"
        assert backend.load("config") == {"threshold": 0.5}
        assert backend.load("model") == {"weights": [1, 2]}
        assert len(backend.list()) == 5

    def test_list_matches_extensionless_and_pkl_in_artifact_path(self, tmp_path: Path):
        """LocalArtifactBackend.list() includes both .pkl and extensionless files in artifact_path."""
        import pickle
        from geronimo.artifacts.local_backend import LocalArtifactBackend

        backend = LocalArtifactBackend(
            project="proj", version="1.0.0", base_path=str(tmp_path)
        )
        backend.save("estimator", {"a": 1}, {})
        with open(backend.artifact_path / "features", "wb") as f:
            pickle.dump({"b": 2}, f)

        listed = backend.list()
        assert len(listed) == 2
        assert backend.load("features") == {"b": 2}

    def test_versioned_layout_takes_precedence_over_flat(self, tmp_path: Path):
        """Versioned {base_path}/{project}/{version}/{name}.pkl wins over flat {base_path}/{name}."""
        import pickle
        from geronimo.artifacts.local_backend import LocalArtifactBackend

        with open(tmp_path / "estimator", "wb") as f:
            pickle.dump("flat", f)

        backend = LocalArtifactBackend(
            project="proj", version="1.0.0", base_path=str(tmp_path)
        )
        backend.save("estimator", "versioned", {})
        assert backend.load("estimator") == "versioned"

    def test_directory_matching_name_raises_key_error(self, tmp_path: Path):
        """A subdirectory matching the artifact name in base_path does not count as a file."""
        from geronimo.artifacts.local_backend import LocalArtifactBackend

        (tmp_path / "my-project").mkdir()
        backend = LocalArtifactBackend(
            project="other", version="1.0.0", base_path=str(tmp_path)
        )
        with pytest.raises(KeyError, match="Artifact not found: my-project"):
            backend.load("my-project")

    def test_readonly_mount_does_not_fail_on_init_or_load(
        self, tmp_path: Path, monkeypatch
    ):
        """Loading from a read-only GERONIMO_ARTIFACT_DIR does not attempt mkdir."""
        import os
        import pickle

        model_dir = tmp_path / "ro_model"
        model_dir.mkdir()
        with open(model_dir / "estimator", "wb") as f:
            pickle.dump({"ok": True}, f)

        os.chmod(model_dir, 0o555)
        try:
            monkeypatch.setenv("ARTIFACT_BACKEND", "local")
            monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(model_dir))

            store = ArtifactStore.load(project="iris-realtime", version="1.0.0")
            assert store.get("estimator") == {"ok": True}
        finally:
            os.chmod(model_dir, 0o755)

    def test_iris_realtime_endpoint_loads_flat_mnt_model(
        self, tmp_path: Path, monkeypatch
    ):
        """Simulate GDC pod handoff: IrisRealtimeEndpoint loads flat /mnt/model artifacts."""
        import pickle
        import sys

        example_src = Path(__file__).resolve().parents[1] / "examples" / "iris-realtime" / "src"
        monkeypatch.syspath_prepend(str(example_src))

        from iris_realtime.sdk.endpoint import IrisRealtimeEndpoint
        from iris_realtime.sdk.model import IrisRealtimeModel

        model = IrisRealtimeModel()
        model.train()

        mnt_model = tmp_path / "mnt_model"
        mnt_model.mkdir()
        with open(mnt_model / "estimator", "wb") as f:
            pickle.dump(model.estimator, f)
        with open(mnt_model / "features", "wb") as f:
            pickle.dump(model.features, f)

        monkeypatch.setenv("ARTIFACT_BACKEND", "local")
        monkeypatch.setenv("GERONIMO_ARTIFACT_DIR", str(mnt_model))

        endpoint = IrisRealtimeEndpoint()
        endpoint.initialize()
        response = endpoint.handle(
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        )
        assert response == {"result": 0}
