"""Core data models and exceptions for Geronimo static sensors."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel


class SensorInfraError(Exception):
    """Raised when required host tooling for a sensor is missing."""


class Violation(BaseModel):
    """Structured violation emitted by a static validation sensor."""

    code: str
    severity: Literal["error", "warning"]
    file: str
    line: Optional[int] = None
    message: str
    remediation: str
    example: Optional[str] = None


class ValidationReport(BaseModel):
    """Aggregated result returned by ``geronimo validate``."""

    status: Literal["passed", "failed"]
    validation_hash: Optional[str]
    workload: str
    type: str
    passed: int
    failed: int
    violations: list[Violation]
