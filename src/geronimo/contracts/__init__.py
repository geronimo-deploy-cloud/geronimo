"""Contracts for geronimo.yaml v2 workload manifests."""

from geronimo.contracts.loader import ManifestValidationError, load_manifest
from geronimo.contracts.manifest import (
    WORKLOAD_MANIFEST_ADAPTER,
    BaseWorkloadManifest,
    BatchManifest,
    HttpManifest,
    McpManifest,
    ResourceSpec,
    SpaManifest,
    WorkloadManifest,
)
from geronimo.contracts.schema_export import export_json_schema, generate_json_schema

__all__ = [
    "BaseWorkloadManifest",
    "BatchManifest",
    "HttpManifest",
    "ManifestValidationError",
    "McpManifest",
    "ResourceSpec",
    "SpaManifest",
    "WORKLOAD_MANIFEST_ADAPTER",
    "WorkloadManifest",
    "export_json_schema",
    "generate_json_schema",
    "load_manifest",
]
