"""Real-time ETA API. Never returns a 500 for a missing model/feature: falls back safely."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from eta_service.features.features import add_derived_features

log = logging.getLogger("serving")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
FALLBACK_SPEED_KMPH = 20.0

_bundle = None


def load_model():
    global _bundle
    try:
        _bundle = joblib.load(MODEL_PATH)
        log.info("Loaded model %s", _bundle["version"])
    except Exception:
        log.exception("Model load failed; serving fallback only")
        _bundle = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="ETA Service", version="v4", lifespan=lifespan)


class EtaRequest(BaseModel):
    city: str
    hour: int = Field(ge=0, le=23)
    distance_km: float = Field(gt=0, le=100)
    rain_mm: float = Field(ge=0, default=0.0)
    # In production these come from the online feature store (Redis); may be missing.
    speed_last: float | None = None
    speed_window_mean: float | None = None
    speed_trend: float | None = None
    ping_age_seconds: float | None = None


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str
    used_fallback: bool
    latency_ms: float


def _fallback(req: EtaRequest) -> float:
    return round(req.distance_km / FALLBACK_SPEED_KMPH * 60 + 1.5, 1)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.post("/predict", response_model=EtaResponse)
def predict(req: EtaRequest):
    t0 = time.perf_counter()
    used_fallback, version = True, "fallback"
    eta = _fallback(req)
    if _bundle is not None:
        try:
            row = add_derived_features(pd.DataFrame([req.model_dump()]))
            eta = float(_bundle["model"].predict(row[_bundle["features"]])[0])
            used_fallback, version = False, _bundle["version"]
        except Exception:
            log.exception("Prediction failed; using fallback")
    return EtaResponse(
        eta_minutes=round(max(eta, 1.0), 1), model_version=version,
        used_fallback=used_fallback,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )
