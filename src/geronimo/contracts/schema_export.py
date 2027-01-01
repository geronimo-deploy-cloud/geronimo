"""JSON Schema export utilities for geronimo.yaml v2 manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from geronimo.contracts.manifest import WORKLOAD_MANIFEST_ADAPTER

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
DEFAULT_SCHEMA_PATH = Path("schemas/geronimo.v2.schema.json")


def generate_json_schema() -> dict[str, Any]:
    """Generate the JSON Schema dictionary for WorkloadManifest."""
    schema = WORKLOAD_MANIFEST_ADAPTER.json_schema()
    return {"$schema": JSON_SCHEMA_DRAFT, **schema}


def export_json_schema(output_path: Path = DEFAULT_SCHEMA_PATH) -> Path:
    """Write the geronimo.yaml v2 JSON Schema to disk.

    Args:
        output_path: Destination path for the schema file.

    Returns:
        The path that was written.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = generate_json_schema()
    content = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    path.write_text(content, encoding="utf-8")
    return path
