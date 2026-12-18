"""Tests for geronimo.monitoring package."""

import importlib
import sys
from pathlib import Path

import pytest

from geronimo.constants import MODULES
from geronimo.generators.project import ProjectGenerator
from geronimo.monitoring import MetricsCollector, MonitoringMiddleware


class TestMonitoringExports:
    """Tests for module exports and constants."""

    def test_module_in_constants(self):
        assert "geronimo.monitoring" in MODULES

    def test_exports(self):
        assert MetricsCollector is not None
        assert MonitoringMiddleware is not None

    def test_metrics_collector_imports_without_fastapi(self, monkeypatch):
        """MetricsCollector remains importable even when fastapi/starlette are unavailable."""
        monkeypatch.setitem(sys.modules, "fastapi", None)
        monkeypatch.setitem(sys.modules, "starlette", None)
        for mod_name in list(sys.modules):
            if mod_name == "geronimo.monitoring" or mod_name.startswith("geronimo.monitoring."):
                monkeypatch.delitem(sys.modules, mod_name)

        mon = importlib.import_module("geronimo.monitoring")
        collector = mon.MetricsCollector(project_name="no-fastapi")
        assert collector.get_request_count() == 0
        with pytest.raises(ModuleNotFoundError):
            _ = mon.MonitoringMiddleware


class TestMetricsCollector:
    """Tests for MetricsCollector and LatencyStats."""

    def test_initial_values(self):
        collector = MetricsCollector(project_name="demo")
        assert collector.project_name == "demo"
        assert collector.get_latency_p50() == 0.0
        assert collector.get_latency_p99() == 0.0
        assert collector.get_request_count() == 0
        assert collector.get_error_count() == 0

    def test_record_metrics(self):
        collector = MetricsCollector(project_name="demo")
        for val in [10.0, 20.0, 30.0, 40.0, 100.0]:
            collector.record_latency(val)
            collector.record_request()
        collector.record_error()

        assert collector.get_request_count() == 5
        assert collector.get_error_count() == 1
        assert collector.get_latency_p50() == 30.0
        assert collector.get_latency_p99() == 100.0

    def test_max_samples_caps_retained_values(self):
        collector = MetricsCollector(max_samples=3)
        for val in [1000.0, 10.0, 20.0, 30.0]:
            collector.record_latency(val)

        assert collector.get_latency_p99() == 30.0


class TestMonitoringMiddleware:
    """Tests for MonitoringMiddleware with FastAPI TestClient."""

    @pytest.fixture
    def app_with_monitoring(self):
        pytest.importorskip("fastapi")
        from fastapi import FastAPI, HTTPException

        collector = MetricsCollector(project_name="test-app")
        app = FastAPI()
        app.add_middleware(MonitoringMiddleware, collector=collector)

        @app.get("/health")
        def health():
            return {"status": "ok"}

        @app.get("/healthz")
        def healthz():
            return {"status": "ok"}

        @app.get("/ready")
        def ready():
            return {"status": "ready"}

        @app.get("/metrics")
        def get_metrics():
            return {
                "latency_p50_ms": collector.get_latency_p50(),
                "latency_p99_ms": collector.get_latency_p99(),
                "request_count": collector.get_request_count(),
                "error_count": collector.get_error_count(),
            }

        @app.post("/predict")
        def predict():
            return {"prediction": 1}

        @app.get("/bad-request")
        def bad_request():
            raise HTTPException(status_code=400, detail="bad input")

        @app.get("/server-error")
        def server_error():
            raise HTTPException(status_code=500, detail="internal error")

        @app.get("/boom")
        def boom():
            raise RuntimeError("unhandled")

        return app, collector

    def test_skips_health_and_metrics_paths(self, app_with_monitoring):
        from fastapi.testclient import TestClient

        app, _ = app_with_monitoring
        client = TestClient(app)

        for path in ("/health", "/healthz", "/ready", "/metrics"):
            resp = client.get(path)
            assert resp.status_code == 200

        metrics = client.get("/metrics").json()
        assert metrics == {
            "latency_p50_ms": 0.0,
            "latency_p99_ms": 0.0,
            "request_count": 0,
            "error_count": 0,
        }

    def test_records_requests_and_errors(self, app_with_monitoring):
        from fastapi.testclient import TestClient

        app, _ = app_with_monitoring
        client = TestClient(app)

        assert client.post("/predict").status_code == 200
        assert client.get("/bad-request").status_code == 400
        assert client.get("/server-error").status_code == 500
        with pytest.raises(RuntimeError):
            client.get("/boom")

        metrics = client.get("/metrics").json()
        assert isinstance(metrics["latency_p50_ms"], float)
        assert isinstance(metrics["latency_p99_ms"], float)
        assert metrics["latency_p50_ms"] > 0.0
        assert metrics["latency_p99_ms"] >= metrics["latency_p50_ms"]
        assert metrics["request_count"] == 4
        assert metrics["error_count"] == 2

    def test_generated_app_metrics_endpoint(self, temp_dir: Path):
        """Verify generated realtime app.py imports geronimo.monitoring and serves /metrics."""
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        generator = ProjectGenerator(
            project_name="demo-mon",
            framework="sklearn",
            output_dir=str(temp_dir),
            template="realtime",
        )
        project_dir = generator.generate()
        app_file = project_dir / "src" / "demo_mon" / "app.py"
        app_source = app_file.read_text()

        assert "from geronimo.monitoring import MetricsCollector, MonitoringMiddleware" in app_source
        assert "METRICS_BACKEND" not in app_source

        importlib.invalidate_caches()
        src_dir = str(project_dir / "src")
        sys.path.insert(0, src_dir)
        try:
            module = importlib.import_module("demo_mon.app")

            with TestClient(module.app) as client:
                pred_resp = client.post("/predict", json={"features": {"x": 1.0}})
                assert pred_resp.status_code == 200

                metrics_resp = client.get("/metrics")
                assert metrics_resp.status_code == 200
                data = metrics_resp.json()
                assert isinstance(data["latency_p50_ms"], (int, float))
                assert isinstance(data["latency_p99_ms"], (int, float))
                assert data["request_count"] == 1
                assert data["error_count"] == 0
        finally:
            sys.path.remove(src_dir)
            for mod_name in list(sys.modules):
                if mod_name == "demo_mon" or mod_name.startswith("demo_mon."):
                    del sys.modules[mod_name]
