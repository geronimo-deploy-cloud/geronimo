"""Tests for protocol implementations."""

import pytest
from typing import Any

from geronimo.artifacts.protocol import ArtifactBackend


# =============================================================================
# ArtifactBackend Protocol Tests
# =============================================================================

class MockArtifactBackend:
    """Mock implementation of ArtifactBackend for testing."""
    
    def __init__(self):
        self._storage: dict[str, tuple[Any, dict]] = {}
    
    def save(self, name: str, artifact: Any, metadata: dict) -> str:
        uri = f"mock://{name}"
        self._storage[uri] = (artifact, metadata)
        return uri
    
    def load(self, uri: str) -> Any:
        if uri not in self._storage:
            raise KeyError(f"Artifact not found: {uri}")
        return self._storage[uri][0]
    
    def list(self, prefix: str) -> list[str]:
        return [uri for uri in self._storage.keys() if uri.startswith(f"mock://{prefix}")]
    
    def delete(self, uri: str) -> None:
        if uri in self._storage:
            del self._storage[uri]


class TestArtifactBackendProtocol:
    """Tests for ArtifactBackend protocol."""
    
    def test_mock_implements_protocol(self):
        """Test that mock class implements the protocol."""
        backend = MockArtifactBackend()
        assert isinstance(backend, ArtifactBackend)
    
    def test_save_returns_uri(self):
        """Test that save returns a URI."""
        backend = MockArtifactBackend()
        uri = backend.save("model", {"weights": [1, 2, 3]}, {"version": "1.0"})
        
        assert uri == "mock://model"
        assert isinstance(uri, str)
    
    def test_load_retrieves_artifact(self):
        """Test that load retrieves saved artifact."""
        backend = MockArtifactBackend()
        original = {"weights": [1, 2, 3]}
        
        uri = backend.save("model", original, {})
        loaded = backend.load(uri)
        
        assert loaded == original
    
    def test_load_raises_for_missing(self):
        """Test that load raises KeyError for missing artifact."""
        backend = MockArtifactBackend()
        
        with pytest.raises(KeyError):
            backend.load("mock://nonexistent")
    
    def test_list_returns_matching_uris(self):
        """Test that list returns URIs matching prefix."""
        backend = MockArtifactBackend()
        backend.save("model_v1", {}, {})
        backend.save("model_v2", {}, {})
        backend.save("encoder", {}, {})
        
        models = backend.list("model")
        encoders = backend.list("encoder")
        
        assert len(models) == 2
        assert len(encoders) == 1
        assert "mock://model_v1" in models
        assert "mock://model_v2" in models
    
    def test_delete_removes_artifact(self):
        """Test that delete removes artifact."""
        backend = MockArtifactBackend()
        uri = backend.save("temp", {}, {})
        
        backend.delete(uri)
        
        with pytest.raises(KeyError):
            backend.load(uri)
    
    def test_delete_idempotent(self):
        """Test that deleting non-existent artifact doesn't raise."""
        backend = MockArtifactBackend()
        # Should not raise
        backend.delete("mock://nonexistent")


# =============================================================================
# Module Export Tests
# =============================================================================

class TestModuleExports:
    """Tests for module exports."""
    
    def test_artifacts_exports_protocol(self):
        """Test that artifacts module exports ArtifactBackend."""
        from geronimo.artifacts import ArtifactBackend as AB
        assert AB is not None
