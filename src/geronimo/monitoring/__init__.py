"""Lightweight monitoring hooks for Geronimo serving endpoints."""

from typing import TYPE_CHECKING

from geronimo.monitoring.metrics import LatencyStats, MetricsCollector

if TYPE_CHECKING:
    from geronimo.monitoring.middleware import MonitoringMiddleware

__all__ = [
    "LatencyStats",
    "MetricsCollector",
    "MonitoringMiddleware",
]


def __getattr__(name: str):
    """Lazily import optional FastAPI/Starlette middleware."""
    if name == "MonitoringMiddleware":
        from geronimo.monitoring.middleware import MonitoringMiddleware

        return MonitoringMiddleware
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__docformat__ = "google"
