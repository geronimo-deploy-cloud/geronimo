"""Pydantic v2 manifest contracts for geronimo.yaml v2."""

from __future__ import annotations

from decimal import Decimal
from pathlib import PurePosixPath
import re
from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

NAME_PATTERN = r"^[a-z][a-z0-9-]{0,61}[a-z0-9]$"
ENV_KEY_PATTERN = r"^[A-Z][A-Z0-9_]*$"
CPU_MILLICORE_PATTERN = r"^(\d+)m$"
CPU_CORE_PATTERN = r"^(\d+(?:\.\d+)?)$"
MEMORY_PATTERN = r"^(\d+)(Mi|Gi)$"

MIN_CPU_MILLICORES = Decimal(100)
MAX_CPU_MILLICORES = Decimal(4000)
MIN_MEMORY_MIB = 128
MAX_MEMORY_MIB = 8192

_ENV_KEY_RE = re.compile(r"[A-Z][A-Z0-9_]*")
_CPU_MILLICORE_RE = re.compile(r"(\d+)m")
_CPU_CORE_RE = re.compile(r"(\d+(?:\.\d+)?)")
_MEMORY_RE = re.compile(r"(\d+)(Mi|Gi)")


def _validate_env_key(key: str, field_name: str) -> str:
    if not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(
            f"{field_name} key {key!r} must match {ENV_KEY_PATTERN}"
        )
    return key


def _validate_url_path(value: str, field_name: str) -> str:
    if not value.startswith("/"):
        raise ValueError(f"{field_name} must start with '/'")
    return value


class ResourceSpec(BaseModel):
    """Compute and scaling resource specification for containerized workloads."""

    model_config = ConfigDict(extra="forbid")

    cpu: str = "500m"
    memory: str = "1Gi"
    gpu: Optional[str] = None
    min_replicas: int = Field(default=1, ge=1, le=3)
    max_replicas: int = Field(default=3, ge=1, le=3)

    @field_validator("cpu")
    @classmethod
    def validate_cpu(cls, value: str) -> str:
        millicores: Decimal
        if match := _CPU_MILLICORE_RE.fullmatch(value):
            millicores = Decimal(match.group(1))
        elif match := _CPU_CORE_RE.fullmatch(value):
            millicores = Decimal(match.group(1)) * Decimal(1000)
        else:
            raise ValueError(
                f"cpu {value!r} must match {CPU_MILLICORE_PATTERN} or {CPU_CORE_PATTERN}"
            )
        if not (MIN_CPU_MILLICORES <= millicores <= MAX_CPU_MILLICORES):
            raise ValueError(
                f"cpu {value!r} must be between 100m and 4000m (got {millicores.normalize()}m)"
            )
        return value

    @field_validator("memory")
    @classmethod
    def validate_memory(cls, value: str) -> str:
        match = _MEMORY_RE.fullmatch(value)
        if not match:
            raise ValueError(f"memory {value!r} must match {MEMORY_PATTERN}")
        amount = int(match.group(1))
        unit = match.group(2)
        mem_mi = amount if unit == "Mi" else amount * 1024
        if not (MIN_MEMORY_MIB <= mem_mi <= MAX_MEMORY_MIB):
            raise ValueError(
                f"memory {value!r} must be between 128Mi and 8192Mi (got {mem_mi}Mi)"
            )
        return value

    @model_validator(mode="after")
    def validate_replica_bounds(self) -> ResourceSpec:
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"min_replicas ({self.min_replicas}) must be <= max_replicas ({self.max_replicas})"
            )
        return self


class BaseWorkloadManifest(BaseModel):
    """Shared fields across all geronimo.yaml v2 workload manifests."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2"] = "2"
    name: str = Field(..., pattern=NAME_PATTERN)
    description: Optional[str] = None
    env: dict[str, str] = Field(default_factory=dict)
    secrets: list[str] = Field(default_factory=list)

    @field_validator("env")
    @classmethod
    def validate_env_keys(cls, value: dict[str, str]) -> dict[str, str]:
        for key in value:
            _validate_env_key(key, "env")
        return value

    @field_validator("secrets")
    @classmethod
    def validate_secret_keys(cls, value: list[str]) -> list[str]:
        for key in value:
            _validate_env_key(key, "secrets")
        return value


class HttpManifest(BaseWorkloadManifest):
    """HTTP service workload manifest."""

    type: Literal["http"] = "http"
    port: int = Field(default=8080, ge=1, le=65535)
    health_path: str = "/healthz"
    predict_path: str = "/predict"
    dockerfile: str = "Dockerfile"
    resources: ResourceSpec = Field(default_factory=ResourceSpec)

    @field_validator("health_path")
    @classmethod
    def validate_health_path(cls, value: str) -> str:
        return _validate_url_path(value, "health_path")

    @field_validator("predict_path")
    @classmethod
    def validate_predict_path(cls, value: str) -> str:
        return _validate_url_path(value, "predict_path")


class McpManifest(BaseWorkloadManifest):
    """MCP server workload manifest."""

    type: Literal["mcp"] = "mcp"
    port: int = Field(default=8080, ge=1, le=65535)
    health_path: str = "/healthz"
    mcp_path: str = "/mcp"
    transport: Literal["streamable-http", "sse"] = "streamable-http"
    dockerfile: str = "Dockerfile"
    resources: ResourceSpec = Field(default_factory=ResourceSpec)

    @field_validator("health_path")
    @classmethod
    def validate_health_path(cls, value: str) -> str:
        return _validate_url_path(value, "health_path")

    @field_validator("mcp_path")
    @classmethod
    def validate_mcp_path(cls, value: str) -> str:
        return _validate_url_path(value, "mcp_path")


class BatchManifest(BaseWorkloadManifest):
    """Batch job workload manifest."""

    type: Literal["batch"] = "batch"
    entrypoint: str
    schedule: Optional[str] = None
    timeout_seconds: int = Field(default=3600, ge=60, le=86400)
    dockerfile: str = "Dockerfile"
    resources: ResourceSpec = Field(default_factory=ResourceSpec)

    @field_validator("entrypoint")
    @classmethod
    def validate_entrypoint(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("entrypoint must be a non-empty string")
        return stripped

    @field_validator("schedule")
    @classmethod
    def validate_schedule(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if len(value.split()) != 5:
            raise ValueError(
                f"schedule {value!r} must have exactly 5 whitespace-separated cron fields"
            )
        return value


class SpaManifest(BaseWorkloadManifest):
    """Static single-page application workload manifest."""

    type: Literal["spa"] = "spa"
    build_command: str = "npm run build"
    build_dir: str = "dist"
    api_url_env_var: Optional[str] = None

    @field_validator("build_command")
    @classmethod
    def validate_build_command(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("build_command must be a non-empty string")
        return value

    @field_validator("build_dir")
    @classmethod
    def validate_build_dir(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("build_dir must be a non-empty relative path")
        normalized = value.replace("\\", "/")
        posix = PurePosixPath(normalized)
        if posix.is_absolute() or normalized.startswith("/"):
            raise ValueError(f"build_dir {value!r} must be a relative path")
        if ".." in posix.parts:
            raise ValueError(f"build_dir {value!r} must not contain '..'")
        return value

    @field_validator("api_url_env_var")
    @classmethod
    def validate_api_url_env_var(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_env_key(value, "api_url_env_var")


WorkloadManifest = Annotated[
    HttpManifest | McpManifest | BatchManifest | SpaManifest,
    Field(discriminator="type"),
]

WORKLOAD_MANIFEST_ADAPTER: TypeAdapter[WorkloadManifest] = TypeAdapter(
    WorkloadManifest
)
