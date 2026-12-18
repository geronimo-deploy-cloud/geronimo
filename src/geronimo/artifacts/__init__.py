"""Geronimo Artifact Store.

The artifacts module provides a unified interface for storing and retrieving
machine learning artifacts such as trained models, encoders, and other binary blobs.
It supports versioned storage to ensure reproducibility and traceability.

Key components:
- ArtifactStore: The main entry point for saving and loading artifacts.
- ArtifactBackend: Protocol that defines the storage backend interface.

Supported backends:
- LocalArtifactBackend: Stores artifacts on the local filesystem.
- GeronimoDeployCloudArtifactBackend: Managed artifact storage via Geronimo Deploy Cloud.
- MLFlowArtifactBackend: Optional integration for tracking artifacts with MLflow.
"""

from geronimo.artifacts.store import ArtifactStore
from geronimo.artifacts.protocol import ArtifactBackend
from geronimo.artifacts.local_backend import LocalArtifactBackend
from geronimo.artifacts.gdc_backend import GeronimoDeployCloudArtifactBackend

# Optional MLflow backend
try:
    from geronimo.artifacts.mlflow_backend import MLFlowArtifactBackend
except ImportError:
    MLFlowArtifactBackend = None  # type: ignore[assignment,misc]

__all__ = [
    "ArtifactStore",
    "ArtifactBackend",
    "LocalArtifactBackend",
    "GeronimoDeployCloudArtifactBackend",
    "MLFlowArtifactBackend",
]


__docformat__ = "google"
