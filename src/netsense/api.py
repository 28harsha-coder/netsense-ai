"""REST API (FastAPI).

    uvicorn netsense.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs   # interactive Swagger UI

Endpoints
    GET  /health        liveness check (used by Docker / load balancers)
    POST /predict       classify one or more flows
    GET  /lab/status    GPU + host health snapshot
    POST /helpdesk      ask the lab docs a question (RAG)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__, gpu_monitor
from .config import ARTIFACT_DIR
from .data import add_derived_features
from .helpdesk import Helpdesk

app = FastAPI(title="NetSense AI", version=__version__,
              description="Network anomaly detection and lab operations API")


class Flow(BaseModel):
    duration_s: float = Field(..., ge=0, examples=[1.2])
    src_bytes: float = Field(..., ge=0, examples=[1800])
    dst_bytes: float = Field(..., ge=0, examples=[9500])
    packets: int = Field(..., ge=1, examples=[24])
    unique_dst_ports: int = Field(1, ge=1, examples=[1])
    syn_ratio: float = Field(0.05, ge=0, le=1, examples=[0.05])
    failed_logins: int = Field(0, ge=0, examples=[0])
    protocol: Literal["tcp", "udp", "icmp"] = "tcp"


class PredictRequest(BaseModel):
    flows: list[Flow] = Field(..., min_length=1, max_length=1000)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Simple API-key auth. Disabled when NETSENSE_API_KEY is not set (local dev)."""
    expected = os.getenv("NETSENSE_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@lru_cache
def load_models():
    clf_path, iso_path = ARTIFACT_DIR / "classifier.joblib", ARTIFACT_DIR / "isoforest.joblib"
    if not clf_path.exists() or not iso_path.exists():
        raise HTTPException(503, "Models not trained yet. Run: python -m netsense.train")
    return joblib.load(clf_path), joblib.load(iso_path)


@lru_cache
def get_helpdesk() -> Helpdesk:
    return Helpdesk()


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(req: PredictRequest):
    clf, iso = load_models()
    df = add_derived_features(pd.DataFrame([f.model_dump() for f in req.flows]))
    labels = clf.predict(df)
    confidence = clf.predict_proba(df).max(axis=1)
    iso_flags = iso.predict(df) == -1
    return {"results": [
        {
            "label": str(lbl),
            "confidence": round(float(conf), 3),
            "is_attack": lbl != "normal",
            "anomaly_flag": bool(flag),  # unsupervised second opinion
        }
        for lbl, conf, flag in zip(labels, confidence, iso_flags)
    ]}


@app.get("/lab/status", dependencies=[Depends(require_api_key)])
def lab_status():
    return gpu_monitor.snapshot()


@app.post("/helpdesk")
def helpdesk(q: Question):
    return get_helpdesk().answer(q.question)
