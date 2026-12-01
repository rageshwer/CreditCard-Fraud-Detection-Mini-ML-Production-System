from __future__ import annotations

import json
import logging
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import PredictionResponse, TransactionRequest
from src.data_pipeline import FEATURE_COLUMNS, add_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fraud-api")

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

app = FastAPI(title="Transaction Fraud Detection API", version="1.0.0")

_state = {
    "preprocessor": None,
    "model": None,
    "threshold": 0.5,
}


def _load_artifacts() -> None:
    prep_path = ARTIFACTS_DIR / "preprocessor.joblib"
    model_path = ARTIFACTS_DIR / "fraud_model.joblib"
    cfg_path = ARTIFACTS_DIR / "model_config.json"

    if prep_path.exists() and model_path.exists():
        _state["preprocessor"] = joblib.load(prep_path)
        _state["model"] = joblib.load(model_path)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        _state["threshold"] = float(cfg.get("decision_threshold", 0.5))


@app.on_event("startup")
def on_startup() -> None:
    _load_artifacts()


def _heuristic_fallback_prob(req: TransactionRequest) -> float:
    score = 0.02
    if req.amount > 2500:
        score += 0.25
    if req.txn_velocity_1h >= 6:
        score += 0.30
    if req.foreign_txn_flag == 1 and req.card_present_flag == 0:
        score += 0.25
    if req.distance_from_home_km > 500:
        score += 0.15
    return float(min(max(score, 0.0), 0.99))


def _risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "high"
    if prob >= 0.35:
        return "medium"
    return "low"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None and _state["preprocessor"] is not None,
        "decision_threshold": _state["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionRequest) -> PredictionResponse:
    t0 = time.perf_counter()
    if _state["model"] is None or _state["preprocessor"] is None:
        _load_artifacts()

    fallback_used = False
    try:
        if _state["model"] is None or _state["preprocessor"] is None:
            raise RuntimeError("Model artifacts unavailable")

        row_df = pd.DataFrame([payload.model_dump()])
        feat_df = add_features(row_df)
        X_transformed = _state["preprocessor"].transform(feat_df[FEATURE_COLUMNS])
        if np.isnan(X_transformed).any():
            raise ValueError("NaN detected after preprocessing")

        prob = float(_state["model"].predict_proba(X_transformed)[0, 1])
    except Exception as exc:
        logger.warning("Falling back to heuristic scorer for %s: %s", payload.transaction_id, exc)
        prob = _heuristic_fallback_prob(payload)
        fallback_used = True

    threshold = float(_state["threshold"])
    pred = int(prob >= threshold)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return PredictionResponse(
        transaction_id=payload.transaction_id,
        fraud_probability=round(prob, 6),
        is_fraud_pred=pred,
        threshold_used=threshold,
        risk_tier=_risk_tier(prob),
        fallback_used=fallback_used,
        latency_ms=latency_ms,
    )