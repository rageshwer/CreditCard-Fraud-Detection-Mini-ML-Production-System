"""
This is the fast-api serving script that loads the artifacts, handles fallback and serves the fraud prediction 
via /predict.
"""
#===============================================================================================================================
# Importing required libraries:
#===============================================================================================================================
from __future__ import annotations
import json
import logging
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from serving.schemas import PredictionResponse, TransactionRequest
from src.data_pipeline import FEATURE_COLUMNS, add_features
#===============================================================================================================================
# Setting up:
#===============================================================================================================================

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
#===============================================================================================================================
# Methods for loading, fallback and serving:
#===============================================================================================================================

def _load_artifacts() -> None:
    '''
    Loads the preprocessor, model and model_config from artifacts/ dir.
    '''
    prep_path = ARTIFACTS_DIR / "preprocessor.joblib"
    model_path = ARTIFACTS_DIR / "fraud_model.joblib"
    cfg_path = ARTIFACTS_DIR / "model_config.json"

    if prep_path.exists() and model_path.exists():
        _state["preprocessor"] = joblib.load(prep_path)
        _state["model"] = joblib.load(model_path)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        _state["threshold"] = float(cfg.get("decision_threshold", 0.5))

# Load the artifacts on startup
@app.on_event("startup")
def on_startup() -> None:
    _load_artifacts()


def _heuristic_fallback_prob(req: TransactionRequest) -> float:
    '''
    This is the fallback method that ascertains the availability of our fraud detection system. even if the model
    artifacts are not loaded or missing, this method uses a rule based approach to provide with a decision even 
    when the actual ML model is not available or is down.
    '''
    score = 0.02
    if req.amount > 2500.0:
        score += 0.25
    if req.velocity_last_24h >= 8:
        score += 0.25
    if req.foreign_transaction == 1 and req.location_mismatch == 1:
        score += 0.30
    if req.device_trust_score < 35.0:
        score += 0.20
    return float(min(max(score, 0.0), 0.99))


def _risk_tier(prob: float) -> str:
    '''
    Simple risk categorization method based on the prob threshold.
    '''
    if prob >= 0.75:
        return "high"
    if prob >= 0.35:
        return "medium"
    return "low"


@app.get("/health")
def health() -> dict:
    '''
    Used to check if the artifacts are loaded and ready to use or is there some kind of error in our
    system.
    '''
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None and _state["preprocessor"] is not None,
        "decision_threshold": _state["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionRequest) -> PredictionResponse:
    '''
    This is the actual method responsible for receiving the input test id and returning the appropriate 
    prediction (pydantic class PredictionResponse object).
    '''
    t0 = time.perf_counter()    # for latency calculation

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