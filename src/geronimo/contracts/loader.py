"""YAML loader for geronimo.yaml v2 manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError
import yaml  # type: ignore[import-untyped]

from geronimo.contracts.manifest import WORKLOAD_MANIFEST_ADAPTER, WorkloadManifest


class ManifestValidationError(Exception):
    """Raised when a geronimo.yaml v2 manifest fails loading or validation."""

    def __init__(
        self,
        message: str,
        errors: list[dict[str, str]] | None = None,
    ) -> None:
        self.errors: list[dict[str, str]] = errors if errors is not None else []
        super().__init__(message)


def _format_validation_errors(
    error: ValidationError,
) -> list[dict[str, str]]:
    return [
        {
            "loc": ".".join(str(part) for part in item["loc"]),
            "msg": str(item["msg"]),
            "type": str(item["type"]),
        }
        for item in error.errors()
    ]


def load_manifest(path: str | Path) -> WorkloadManifest:
    """Load and validate a geronimo.yaml v2 manifest file.

    Args:
        path: Path to the YAML manifest file.

    Returns:
        Validated WorkloadManifest instance.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        ManifestValidationError: If YAML parsing or schema validation fails.
    """
    manifest_path = Path(path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    if not manifest_path.is_file():
        raise ManifestValidationError(
            f"Path is not a file: {manifest_path}",
            errors=[
                {
                    "loc": "",
                    "msg": f"Path is not a file: {manifest_path}",
                    "type": "path_not_file",
                }
            ],
        )

    try:
        with manifest_path.open(encoding="utf-8") as f:
            raw: Any = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ManifestValidationError(
            f"Invalid YAML syntax: {exc}",
            errors=[
                {
                    "loc": "",
                    "msg": f"Invalid YAML syntax: {exc}",
                    "type": "yaml_error",
                }
            ],
        ) from exc

    if raw is None:
        raise ManifestValidationError(
            "Manifest file is empty",
            errors=[
                {
                    "loc": "",
                    "msg": "Manifest file is empty",
                    "type": "empty_file",
                }
            ],
        )

    if not isinstance(raw, dict):
        raise ManifestValidationError(
            f"Manifest root must be a mapping, got {type(raw).__name__}",
            errors=[
                {
                    "loc": "",
                    "msg": f"Manifest root must be a mapping, got {type(raw).__name__}",
                    "type": "invalid_root",
                }
            ],
        )

    try:
        return WORKLOAD_MANIFEST_ADAPTER.validate_python(raw)
    except ValidationError as exc:
        formatted = _format_validation_errors(exc)
        details = "\n".join(f"  {item['loc']}: {item['msg']}" for item in formatted)
        raise ManifestValidationError(
            f"Manifest validation failed:\n{details}",
            errors=formatted,
        ) from exc
