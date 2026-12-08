"""Prediction service. Loads the approved model from the registry and returns calibrated probabilities.

    MODEL_REGISTRY=model_registry uvicorn trading_bot.serve.api:app --port 8100
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from trading_bot.mlops.registry import Registry
from trading_bot.model.predict import Predictor

STATE: dict = {}


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("MODEL_REGISTRY") and "predictor" not in STATE:
        try:
            load()
        except RuntimeError:
            pass          # /health reports ok=false until a model is approved and /reload is called
    yield


app = FastAPI(title="crypto-bot model service", version="1.0", lifespan=lifespan)


class PredictIn(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=1, max_length=5000)
    reward_r: float = 2.0   # payoff of a TP in R, for the expected-value column


class PredictOut(BaseModel):
    version: int
    p_sl: list[float]
    p_tp: list[float]
    p_timeout: list[float]
    expected_r: list[float]


def load(registry_root: str | None = None) -> None:
    reg = Registry(registry_root or os.environ.get("MODEL_REGISTRY", "model_registry"))
    if reg.approved_dir is None:
        raise RuntimeError("no approved model in the registry")
    STATE.update(predictor=Predictor(reg.approved_dir), version=reg.index["approved"],
                 metrics=reg.get(reg.index["approved"])["metrics"])


@app.get("/health")
def health() -> dict:
    return {"ok": "predictor" in STATE, "version": STATE.get("version")}


@app.get("/model")
def model() -> dict:
    if "predictor" not in STATE:
        raise HTTPException(503, "no model loaded")
    return {"version": STATE["version"], "metrics": STATE["metrics"],
            "features": STATE["predictor"].feature_columns}


@app.post("/reload")
def reload() -> dict:
    load()
    return health()


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn, response: Response) -> PredictOut:
    if "predictor" not in STATE:
        raise HTTPException(503, "no model loaded")
    pr: Predictor = STATE["predictor"]
    X = pd.DataFrame(body.rows)
    missing = [c for c in pr.feature_columns if c not in X.columns]
    if missing:
        raise HTTPException(422, f"missing features: {missing[:10]}")
    t0 = time.perf_counter()
    p = pr.predict(X)
    response.headers["X-Inference-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    ev = p[:, 1] * body.reward_r - p[:, 0] * 1.0
    return PredictOut(version=STATE["version"], p_sl=p[:, 0].tolist(), p_tp=p[:, 1].tolist(),
                      p_timeout=p[:, 2].tolist(), expected_r=np.round(ev, 6).tolist())
