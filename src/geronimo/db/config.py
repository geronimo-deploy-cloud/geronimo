"""Environment-driven database runtime settings."""

import os
import re
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from geronimo.db.exceptions import DatabaseConfigurationError

_VALID_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class DatabaseRuntimeSettings(BaseModel):
    """Runtime settings parsed from GDC-injected database environment variables."""

    engine: str = "postgres"
    ro_url: Optional[str] = None
    rw_url: Optional[str] = None
    query_timeout_ms: int = Field(default=5000, ge=100)
    pool_size: int = Field(default=10, ge=1)
    analytical_url: Optional[str] = None
    analytical_schema: Optional[str] = None

    @field_validator("analytical_schema")
    @classmethod
    def _validate_analytical_schema(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not _VALID_SCHEMA_RE.fullmatch(value):
            raise DatabaseConfigurationError(
                f"Invalid GERONIMO_ANALYTICAL_SCHEMA identifier: {value!r}. "
                "Must match ^[a-z_][a-z0-9_]{0,62}$."
            )
        return value

    @classmethod
    def from_env(cls) -> "DatabaseRuntimeSettings":
        """Build settings from ``GERONIMO_DB_*`` and ``GERONIMO_ANALYTICAL_*`` env vars."""
        kwargs: dict[str, Any] = {}

        if engine := os.environ.get("GERONIMO_DB_ENGINE"):
            kwargs["engine"] = engine
        if ro_url := os.environ.get("GERONIMO_DB_RO_URL"):
            kwargs["ro_url"] = ro_url
        if rw_url := os.environ.get("GERONIMO_DB_URL"):
            kwargs["rw_url"] = rw_url
        if query_timeout_ms := os.environ.get("GERONIMO_DB_QUERY_TIMEOUT_MS"):
            kwargs["query_timeout_ms"] = query_timeout_ms
        if pool_size := os.environ.get("GERONIMO_DB_POOL_SIZE"):
            kwargs["pool_size"] = pool_size
        if analytical_url := os.environ.get("GERONIMO_ANALYTICAL_DB_URL"):
            kwargs["analytical_url"] = analytical_url
        if analytical_schema := os.environ.get("GERONIMO_ANALYTICAL_SCHEMA"):
            kwargs["analytical_schema"] = analytical_schema

        return cls(**kwargs)
