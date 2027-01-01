"""Manifest static sensor for geronimo.yaml v2."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml  # type: ignore[import-untyped]

from geronimo.contracts import ManifestValidationError, WorkloadManifest, load_manifest
from geronimo.sensors.base import Violation

MANIFEST_FILENAME = "geronimo.yaml"

_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET|CREDENTIALS?)(?:$|_)",
    re.IGNORECASE,
)

_SECRET_VALUE_PREFIXES = (
    "sk-",
    "ghp_",
    "gho_",
    "github_pat_",
    "AKIA",
    "xoxb-",
    "xoxp-",
    "AIza",
    "glpat-",
    "pk_live_",
    "sk_live_",
    "-----BEGIN ",
)

_RESOURCE_FIELDS = frozenset({"cpu", "memory", "gpu", "min_replicas", "max_replicas"})


def _find_line(text: str, needle: str) -> int | None:
    """Return the 1-indexed line containing ``needle``, or None."""
    if not needle:
        return None
    for idx, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return idx
    return None


def _looks_like_secret_value(value: str) -> bool:
    """Return True if ``value`` looks like a literal secret prefix."""
    stripped = value.strip()
    if not stripped or stripped.startswith("$"):
        return False
    return any(stripped.startswith(prefix) for prefix in _SECRET_VALUE_PREFIXES)


def _is_secret_env_entry(key: str, value: str) -> bool:
    """Return True if an ``env`` entry appears to hold a plaintext secret."""
    stripped = value.strip()
    if not stripped or stripped.startswith("$"):
        return False
    if _SECRET_KEY_RE.search(key):
        return True
    return _looks_like_secret_value(stripped)


def _read_raw_yaml(manifest_path: Path) -> tuple[str, Any]:
    """Read raw YAML text and best-effort parsed object for diagnostics."""
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except OSError:
        return "", None
    try:
        return text, yaml.safe_load(text)
    except yaml.YAMLError:
        return text, None


def _infer_identity(raw: Any, workload_dir: Path) -> tuple[str, str]:
    """Extract best-effort (name, type) when manifest validation fails."""
    name = workload_dir.resolve().name or "unknown"
    workload_type = "unknown"
    if isinstance(raw, dict):
        raw_name = raw.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            name = raw_name.strip()
        raw_type = raw.get("type")
        if isinstance(raw_type, str) and raw_type.strip():
            workload_type = raw_type.strip()
    return name, workload_type


def _classify_validation_error(
    error_item: dict[str, str],
    raw: Any,
    raw_text: str,
) -> Violation:
    """Map a single ManifestValidationError item to a structured Violation."""
    loc = error_item.get("loc", "")
    msg = error_item.get("msg", "Invalid manifest field")
    err_type = error_item.get("type", "")

    if err_type == "yaml_error":
        return Violation(
            code="MANIFEST_INVALID_YAML",
            severity="error",
            file=MANIFEST_FILENAME,
            line=None,
            message=msg,
            remediation=(
                "Fix the YAML syntax error in geronimo.yaml (check indentation, "
                "colons, quotes, and tabs)."
            ),
            example='schema_version: "2"\ntype: http\nname: my-service\n',
        )

    loc_parts = [part for part in loc.split(".") if part]

    # Detect secrets list entries containing plaintext assignments like KEY=value
    if (
        "secrets" in loc_parts
        and isinstance(raw, dict)
        and isinstance(raw.get("secrets"), list)
    ):
        secrets_list = raw["secrets"]
        idx_str = loc_parts[-1]
        candidates: list[str]
        if idx_str.isdigit() and 0 <= int(idx_str) < len(secrets_list):
            item = secrets_list[int(idx_str)]
            candidates = [item] if isinstance(item, str) else []
        else:
            candidates = [
                item for item in secrets_list if isinstance(item, str) and "=" in item
            ]
        for entry in candidates:
            if "=" in entry:
                key_name = entry.split("=", 1)[0].strip() or "API_KEY"
                return Violation(
                    code="MANIFEST_SECRET_PLAINTEXT",
                    severity="error",
                    file=MANIFEST_FILENAME,
                    line=_find_line(raw_text, entry),
                    message=(
                        f"Secret entry '{key_name}=...' appears to include a plaintext "
                        "value instead of only the environment variable name."
                    ),
                    remediation=(
                        "List only the uppercase environment variable name under "
                        "'secrets' and inject its value via the deployment environment."
                    ),
                    example=f"secrets:\n  - {key_name}\n",
                )

    # Detect resource limit violations (including discriminated-union locs like http.resources.cpu)
    if "resources" in loc_parts and err_type != "extra_forbidden":
        res_idx = loc_parts.index("resources")
        after = loc_parts[res_idx + 1 :]
        if not after or after[0] in _RESOURCE_FIELDS:
            field_name = after[0] if after else "resources"
            return Violation(
                code="MANIFEST_RESOURCE_LIMIT",
                severity="error",
                file=MANIFEST_FILENAME,
                line=_find_line(raw_text, f"{field_name}:"),
                message=f"Resource constraint violation at '{loc}': {msg}",
                remediation=(
                    "Set resources within allowed limits: cpu 100m-4000m, "
                    "memory 128Mi-8192Mi, min_replicas/max_replicas 1-3, "
                    "and min_replicas <= max_replicas."
                ),
                example=(
                    "resources:\n"
                    "  cpu: 500m\n"
                    "  memory: 1Gi\n"
                    "  min_replicas: 1\n"
                    "  max_replicas: 3\n"
                ),
            )

    leaf = loc_parts[-1] if loc_parts else ""
    line = _find_line(raw_text, f"{leaf}:") if leaf and not leaf.isdigit() else None
    prefix = f"{loc}: " if loc else ""
    return Violation(
        code="MANIFEST_SCHEMA_ERROR",
        severity="error",
        file=MANIFEST_FILENAME,
        line=line,
        message=f"{prefix}{msg}",
        remediation=(
            f"Update '{loc or 'geronimo.yaml'}' to conform to the geronimo.yaml v2 "
            "workload schema."
        ),
        example=(
            'schema_version: "2"\n'
            "type: http\n"
            "name: my-service\n"
            "port: 8080\n"
        ),
    )


def _check_plaintext_secrets(
    manifest: WorkloadManifest,
    raw_text: str,
) -> list[Violation]:
    """Scan validated ``env`` entries for likely plaintext secrets."""
    violations: list[Violation] = []
    for key, value in manifest.env.items():
        if _is_secret_env_entry(key, value):
            violations.append(
                Violation(
                    code="MANIFEST_SECRET_PLAINTEXT",
                    severity="error",
                    file=MANIFEST_FILENAME,
                    line=_find_line(raw_text, f"{key}:"),
                    message=(
                        f"Environment variable '{key}' appears to contain a plaintext "
                        "secret in geronimo.yaml."
                    ),
                    remediation=(
                        f"Remove '{key}' from 'env' and declare only the variable name "
                        "under 'secrets'."
                    ),
                    example=f"secrets:\n  - {key}\n",
                )
            )
    return violations


def validate_manifest(
    workload_dir: Path,
) -> tuple[WorkloadManifest | None, list[Violation], int, str, str]:
    """Validate ``geronimo.yaml`` in ``workload_dir``.

    Returns:
        Tuple of ``(manifest_or_none, violations, passed_checks, workload_name, workload_type)``.
    """
    root = Path(workload_dir)
    manifest_path = root / MANIFEST_FILENAME

    try:
        manifest = load_manifest(manifest_path)
    except FileNotFoundError:
        return (
            None,
            [
                Violation(
                    code="MANIFEST_MISSING",
                    severity="error",
                    file=MANIFEST_FILENAME,
                    line=None,
                    message=f"{MANIFEST_FILENAME} not found in {root}.",
                    remediation=(
                        "Create a valid geronimo.yaml v2 manifest in the workload root "
                        "directory (or scaffold one with `geronimo init`)."
                    ),
                    example=(
                        'schema_version: "2"\n'
                        "type: http\n"
                        "name: my-service\n"
                        "port: 8080\n"
                    ),
                )
            ],
            0,
            root.resolve().name or "unknown",
            "unknown",
        )
    except ManifestValidationError as exc:
        raw_text, raw = _read_raw_yaml(manifest_path)
        name, workload_type = _infer_identity(raw, root)
        if exc.errors:
            violations = [
                _classify_validation_error(item, raw, raw_text)
                for item in exc.errors
            ]
        else:
            violations = [
                Violation(
                    code="MANIFEST_SCHEMA_ERROR",
                    severity="error",
                    file=MANIFEST_FILENAME,
                    line=None,
                    message=str(exc),
                    remediation=(
                        "Fix the schema errors in geronimo.yaml to match the v2 "
                        "workload contract."
                    ),
                    example='schema_version: "2"\ntype: http\nname: my-service\n',
                )
            ]
        return None, violations, 0, name, workload_type

    raw_text = ""
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError:
        pass

    secret_violations = _check_plaintext_secrets(manifest, raw_text)
    passed_checks = 1 if not secret_violations else 0
    # 1 check for schema load + 1 check for secret hygiene
    total_passed = 1 + passed_checks
    return manifest, secret_violations, total_passed, manifest.name, manifest.type
