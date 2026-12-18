"""FastAPI application - thin wrapper around SDK endpoint.

This app integrates:
- SDK endpoint for predictions
- Monitoring middleware for latency/error tracking
- MCP server for AI agent integration (at /mcp)
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any

from geronimo.config.loader import load_config
from geronimo.monitoring import MetricsCollector, MonitoringMiddleware
from geronimo.serving.auth import AuthConfig
from geronimo.serving.auth.middleware import AuthMiddleware
from iris_realtime.sdk.endpoint import IrisRealtimeEndpoint


# =============================================================================
# Configuration - loaded from geronimo.yaml
# =============================================================================

def _find_config() -> Path:
    """Find geronimo.yaml in current or parent directories."""
    current = Path.cwd()
    for _ in range(5):  # Search up to 5 levels
        config_path = current / "geronimo.yaml"
        if config_path.exists():
            return config_path
        current = current.parent
    return Path("geronimo.yaml")

_config_path = _find_config()
_config = load_config(_config_path) if _config_path.exists() else None

PROJECT_NAME = _config.project.name if _config else "iris-realtime"

# MCP agent integration - reads from geronimo.yaml model.mcp_enabled
ENABLE_MCP = _config.model.mcp_enabled if _config else True

# Endpoint authentication - enabled when GERONIMO_AUTH_ENABLED=true or .geronimo/keys.json exists
KEYS_FILE = Path(".geronimo/keys.json")
AUTH_ENABLED = (
    os.getenv("GERONIMO_AUTH_ENABLED", "").lower() == "true"
    or KEYS_FILE.exists()
)


# =============================================================================
# Initialize components
# =============================================================================

# Initialize metrics collector
metrics = MetricsCollector(project_name=PROJECT_NAME)

# Lazy-load endpoint
_endpoint = None

# Optional FastMCP ASGI app (created before lifespan so its session manager starts with FastAPI)
mcp_app = None
if ENABLE_MCP:
    try:
        from iris_realtime.agent import mcp

        mcp_app = mcp.http_app(path="/")
    except ImportError:
        pass  # MCP dependencies not installed


def get_endpoint():
    global _endpoint
    if _endpoint is None:
        _endpoint = IrisRealtimeEndpoint()
        _endpoint.initialize()
    return _endpoint


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle - load model on startup."""
    # Startup: pre-load model for faster first request
    get_endpoint()
    if mcp_app is not None:
        async with mcp_app.lifespan(app):
            yield
    else:
        yield
    # Shutdown: cleanup if needed


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title=PROJECT_NAME,
    description="ML model serving API with monitoring",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware - customize origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monitoring middleware - tracks latency, errors, request counts
app.add_middleware(MonitoringMiddleware, collector=metrics)

# Authentication middleware - protects /predict and /mcp while keeping /health and /metrics public
if AUTH_ENABLED:
    app.add_middleware(
        AuthMiddleware,
        config=AuthConfig(
            enabled=True,
            method="api_key",
            keys_file=str(KEYS_FILE),
        ),
    )


# =============================================================================
# MCP Agent Integration (AI agents can call your model via /mcp)
# =============================================================================

class _MCPExactPathASGI:
    """Forward exact /mcp requests to mcp_app without a 307 trailing-slash redirect."""

    def __init__(self, target):
        self.target = target

    async def __call__(self, scope, receive, send):
        rewritten = dict(scope)
        root_path = scope.get("root_path", "")
        rewritten["app_root_path"] = scope.get("app_root_path", root_path)
        rewritten["root_path"] = root_path + "/mcp"
        rewritten["path"] = "/"
        rewritten["raw_path"] = b"/"
        await self.target(rewritten, receive, send)


if mcp_app is not None:
    from starlette.routing import Route

    app.router.routes.append(
        Route(
            "/mcp",
            endpoint=_MCPExactPathASGI(mcp_app),
            methods=None,
            include_in_schema=False,
        )
    )
    app.mount("/mcp", mcp_app)


# =============================================================================
# Request/Response Models
# =============================================================================

class PredictRequest(BaseModel):
    """Prediction request schema."""
    features: dict[str, Any]
    
    """json
    "example": "request".
    "request_body": {
        "features":
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
    }
    """


class PredictResponse(BaseModel):
    """Prediction response schema."""
    prediction: Any


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "mcp_enabled": ENABLE_MCP}


@app.get("/metrics")
def get_metrics():
    """Get current metrics summary.
    
    Returns latency percentiles, request counts, and error rates.
    """
    return {
        "latency_p50_ms": metrics.get_latency_p50(),
        "latency_p99_ms": metrics.get_latency_p99(),
        "request_count": metrics.get_request_count(),
        "error_count": metrics.get_error_count(),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Generate prediction from model.
    
    The endpoint handles:
    1. preprocess() - transform request to features
    2. model.predict() - generate prediction
    3. postprocess() - format response
    
    Latency and errors are automatically tracked by MonitoringMiddleware.
    """
    try:
        endpoint = get_endpoint()
        result = endpoint.handle(request.model_dump())
        return PredictResponse(prediction=result)
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# =============================================================================
# Example usage
# =============================================================================
# 
# curl http://localhost:8000/health
# curl -X POST http://localhost:8000/predict \
#      -H "Content-Type: application/json" \
#      -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
