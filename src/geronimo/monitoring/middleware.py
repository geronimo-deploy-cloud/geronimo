"""FastAPI/Starlette middleware for recording request metrics."""

import time

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from geronimo.monitoring.metrics import MetricsCollector


class MonitoringMiddleware(BaseHTTPMiddleware):
    """Middleware that records request latency, count, and errors onto a MetricsCollector."""

    SKIP_PATHS = frozenset({"/health", "/healthz", "/ready", "/metrics"})

    def __init__(self, app: ASGIApp, collector: MetricsCollector) -> None:
        """Initialize middleware.

        Args:
            app: The ASGI application.
            collector: MetricsCollector instance to record metrics onto.
        """
        super().__init__(app)
        self.collector = collector

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Process the request and record metrics for non-health endpoints."""
        if request.url.path in self.SKIP_PATHS:
            return await call_next(request)

        start_time = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            self.collector.record_latency(duration_ms)
            self.collector.record_request()
            if status_code >= 500:
                self.collector.record_error()
