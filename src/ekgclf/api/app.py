from __future__ import annotations

import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ekgclf.inference import InferenceEngine

DEFAULT_CHECKPOINT = "checkpoints/best.pt"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    yield


app = FastAPI(lifespan=lifespan)


def get_engine() -> InferenceEngine:
    engine = getattr(app.state, "engine", None)
    if engine is None:
        engine = InferenceEngine(os.environ.get("MODEL_CHECKPOINT") or DEFAULT_CHECKPOINT)
        app.state.engine = engine
    return engine


class EKGRequest(BaseModel):
    signal: list[list[float]]  # [T][C]


class EKGResponse(BaseModel):
    probabilities: dict[str, float]
    abstain: bool


@app.post("/predict", response_model=EKGResponse)
def predict_endpoint(req: EKGRequest):
    try:
        x = np.asarray(req.signal, dtype=np.float32)[None]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if x.ndim != 3:
        raise HTTPException(status_code=422, detail="signal must be a [T][C] array")
    engine = get_engine()
    result = engine.predict(x)
    probs = result.probs[0]
    return EKGResponse(
        probabilities={name: float(probs[i]) for name, i in engine.labels_map.items()},
        abstain=bool(result.abstain[0]),
    )
