"""Tests for authentication middleware."""

import pytest

# Skip entire module if FastAPI not installed
pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from geronimo.serving.auth.config import AuthConfig
from geronimo.serving.auth.keys import APIKeyManager
from geronimo.serving.auth.middleware import AuthMiddleware, get_current_api_key


@pytest.fixture
def auth_app(temp_dir):
    """Create FastAPI app with auth middleware."""
    keys_file = temp_dir / "keys.json"
    
    # Create a test key
    manager = APIKeyManager(str(keys_file))
    raw_key, _ = manager.create_key("test-key", scopes=["predict"])
    
    # Create app with middleware
    config = AuthConfig(
        enabled=True,
        method="api_key",
        keys_file=str(keys_file),
    )
    
    app = FastAPI()
    app.add_middleware(AuthMiddleware, config=config)
    
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics():
        return {"request_count": 0}
    
    @app.post("/predict")
    async def predict():
        api_key = get_current_api_key()
        return {
            "prediction": 42,
            "authenticated_as": api_key.name if api_key else None,
        }

    mcp_app = FastAPI()

    @mcp_app.post("/")
    async def mcp_root():
        api_key = get_current_api_key()
        return {
            "mcp": "ok",
            "authenticated_as": api_key.name if api_key else None,
        }

    @mcp_app.post("/tools")
    async def mcp_tools():
        api_key = get_current_api_key()
        return {
            "tools": ["predict"],
            "authenticated_as": api_key.name if api_key else None,
        }

    app.mount("/mcp", mcp_app)
    
    return app, raw_key


class TestAuthMiddleware:
    """Tests for AuthMiddleware."""

    def test_public_endpoint_no_auth(self, auth_app):
        """Test public endpoints bypass auth."""
        app, _ = auth_app
        client = TestClient(app)
        
        for path in ("/health", "/healthz", "/ready", "/metrics"):
            response = client.get(path)
            assert response.status_code == 200, f"Expected 200 for {path}"

    def test_protected_endpoint_with_valid_key(self, auth_app):
        """Test protected endpoints with valid gdc_ API key via X-API-Key."""
        app, raw_key = auth_app
        assert raw_key.startswith("gdc_")
        client = TestClient(app)
        
        response = client.post(
            "/predict",
            headers={"X-API-Key": raw_key},
        )
        assert response.status_code == 200
        assert response.json()["prediction"] == 42
        assert response.json()["authenticated_as"] == "test-key"

        mcp_response = client.post(
            "/mcp/",
            headers={"X-API-Key": raw_key},
        )
        assert mcp_response.status_code == 200
        assert mcp_response.json()["authenticated_as"] == "test-key"

        mcp_subpath_response = client.post(
            "/mcp/tools",
            headers={"X-API-Key": raw_key},
        )
        assert mcp_subpath_response.status_code == 200
        assert mcp_subpath_response.json()["authenticated_as"] == "test-key"

    def test_protected_endpoint_with_bearer_header(self, auth_app):
        """Test protected endpoints accept Authorization: Bearer <key> fallback."""
        app, raw_key = auth_app
        client = TestClient(app)

        response = client.post(
            "/predict",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert response.status_code == 200
        assert response.json()["prediction"] == 42
        assert response.json()["authenticated_as"] == "test-key"

        mcp_response = client.post(
            "/mcp/",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert mcp_response.status_code == 200
        assert mcp_response.json()["authenticated_as"] == "test-key"

        mcp_subpath_response = client.post(
            "/mcp/tools",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert mcp_subpath_response.status_code == 200
        assert mcp_subpath_response.json()["authenticated_as"] == "test-key"

    def test_protected_endpoint_missing_key(self, auth_app):
        """Test protected HTTP and MCP endpoints reject missing credentials with 401."""
        app, _ = auth_app
        client = TestClient(app)
        
        assert client.post("/predict").status_code == 401
        assert client.post("/mcp/").status_code == 401
        assert client.post("/mcp/tools").status_code == 401

    @pytest.mark.parametrize(
        "bad_headers",
        [
            {"X-API-Key": "gdc_invalid_key"},
            {"Authorization": "Bearer gdc_invalid_key"},
            {"X-API-Key": "grn_legacy_key"},
            {"Authorization": "Bearer grn_legacy_key"},
            {"Authorization": "Basic dXNlcjpwYXNz"},
        ],
    )
    def test_protected_endpoint_invalid_key(self, auth_app, bad_headers):
        """Test protected endpoints reject invalid gdc_ and legacy grn_ keys with 401."""
        app, _ = auth_app
        client = TestClient(app)

        assert client.post("/predict", headers=bad_headers).status_code == 401
        assert client.post("/mcp/", headers=bad_headers).status_code == 401

    def test_disabled_auth(self, temp_dir):
        """Test that disabled auth allows all requests."""
        config = AuthConfig(enabled=False)
        
        app = FastAPI()
        app.add_middleware(AuthMiddleware, config=config)
        
        @app.post("/predict")
        async def predict():
            return {"prediction": 42}
        
        client = TestClient(app)
        response = client.post("/predict")
        assert response.status_code == 200


class TestRequireAuth:
    """Tests for require_auth decorator."""

    def test_require_auth_with_scope(self, temp_dir):
        """Test scope-based authorization."""
        from geronimo.serving.auth.middleware import require_auth
        
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        raw_key, _ = manager.create_key("admin-key", scopes=["admin", "predict"])
        
        config = AuthConfig(
            enabled=True,
            method="api_key",
            keys_file=str(keys_file),
        )
        
        app = FastAPI()
        app.add_middleware(AuthMiddleware, config=config)
        
        @app.post("/admin")
        @require_auth(scope="admin")
        async def admin_endpoint():
            return {"admin": True}
        
        client = TestClient(app)
        
        # With admin scope key
        response = client.post("/admin", headers={"X-API-Key": raw_key})
        assert response.status_code == 200

    def test_require_auth_missing_scope(self, temp_dir):
        """Test forbidden when scope missing."""
        from geronimo.serving.auth.middleware import require_auth
        
        keys_file = temp_dir / "keys.json"
        manager = APIKeyManager(str(keys_file))
        raw_key, _ = manager.create_key("basic-key", scopes=["predict"])
        
        config = AuthConfig(
            enabled=True,
            method="api_key",
            keys_file=str(keys_file),
        )
        
        app = FastAPI()
        app.add_middleware(AuthMiddleware, config=config)
        
        @app.post("/admin")
        @require_auth(scope="admin")
        async def admin_endpoint():
            return {"admin": True}
        
        client = TestClient(app)
        
        # With key that doesn't have admin scope
        response = client.post("/admin", headers={"X-API-Key": raw_key})
        assert response.status_code == 403
        assert "admin" in response.json()["detail"]
