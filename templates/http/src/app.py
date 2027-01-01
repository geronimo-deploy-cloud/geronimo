"""HTTP inference service entrypoint for {{name}}."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Typed request payload for /predict."""

    features: list[float] = Field(..., min_length=1, description="Numeric feature vector.")


class PredictResponse(BaseModel):
    """Typed response payload for /predict."""

    prediction: float
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and tear down service resources."""
    app.state.model_name = "{{name}}"
    yield


app = FastAPI(title="{{name}}", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness and readiness probe endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    """Return a prediction for the supplied feature vector."""
    score = sum(payload.features) / len(payload.features)
    return PredictResponse(prediction=score, model=app.state.model_name)
