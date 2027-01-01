"""Starter tests for the {{name}} HTTP service."""

from fastapi.testclient import TestClient

from src.app import app


def test_healthz() -> None:
    with TestClient(app) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": [1.0, 3.0]})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 2.0
    assert body["model"] == "{{name}}"


def test_predict_invalid_returns_422() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"__geronimo_invalid__": True})
    assert response.status_code == 422
