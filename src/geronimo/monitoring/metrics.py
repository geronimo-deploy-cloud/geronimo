"""In-memory metrics collection for model serving endpoints."""

from dataclasses import dataclass, field
from threading import Lock


@dataclass
class LatencyStats:
    """Aggregated latency statistics over recent requests."""

    max_samples: int = 1000
    count: int = 0
    total_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0
    values: list[float] = field(default_factory=list)

    def record(self, latency_ms: float) -> None:
        """Record a latency measurement in milliseconds."""
        self.count += 1
        self.total_ms += latency_ms
        self.min_ms = min(self.min_ms, latency_ms)
        self.max_ms = max(self.max_ms, latency_ms)
        self.values.append(latency_ms)
        if self.max_samples > 0 and len(self.values) > self.max_samples:
            self.values = self.values[-self.max_samples :]

    @property
    def mean(self) -> float:
        """Return mean latency in milliseconds."""
        return self.total_ms / self.count if self.count > 0 else 0.0

    def percentile(self, p: float) -> float:
        """Calculate the p-th percentile in milliseconds."""
        if not self.values:
            return 0.0
        sorted_values = sorted(self.values)
        idx = int(len(sorted_values) * p / 100)
        return sorted_values[min(idx, len(sorted_values) - 1)]

    @property
    def p50(self) -> float:
        """50th percentile (median) latency in milliseconds."""
        return self.percentile(50)

    @property
    def p99(self) -> float:
        """99th percentile latency in milliseconds."""
        return self.percentile(99)


class MetricsCollector:
    """Lightweight in-memory collector for endpoint request metrics.

    Tracks latency percentiles, total request count, and error count
    for exposure via ``GET /metrics``.
    """

    def __init__(self, project_name: str = "", max_samples: int = 1000) -> None:
        """Initialize the metrics collector.

        Args:
            project_name: Name of the project.
            max_samples: Maximum latency samples retained for percentile calculation.
        """
        self.project_name = project_name
        self._lock = Lock()
        self._latency = LatencyStats(max_samples=max_samples)
        self._request_count = 0
        self._error_count = 0

    def record_latency(self, latency_ms: float) -> None:
        """Record a request latency measurement in milliseconds."""
        with self._lock:
            self._latency.record(latency_ms)

    def record_request(self) -> None:
        """Increment the total request counter."""
        with self._lock:
            self._request_count += 1

    def record_error(self) -> None:
        """Increment the error counter."""
        with self._lock:
            self._error_count += 1

    def get_latency_p50(self) -> float:
        """Return the 50th percentile latency in milliseconds."""
        with self._lock:
            return self._latency.p50

    def get_latency_p99(self) -> float:
        """Return the 99th percentile latency in milliseconds."""
        with self._lock:
            return self._latency.p99

    def get_request_count(self) -> int:
        """Return the total number of recorded requests."""
        with self._lock:
            return self._request_count

    def get_error_count(self) -> int:
        """Return the total number of recorded errors."""
        with self._lock:
            return self._error_count
