from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=64)
    timestamp: Optional[str] = Field(default="2026-02-01T12:00:00")
    amount: float = Field(..., gt=0.0, le=1_000_000.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    txn_velocity_1h: int = Field(..., ge=0, le=500)
    distance_from_home_km: float = Field(..., ge=0.0, le=50_000.0)
    foreign_txn_flag: int = Field(..., ge=0, le=1)
    card_present_flag: int = Field(..., ge=0, le=1)
    merchant_category: str = Field(..., min_length=1, max_length=40)
    channel: str = Field(..., min_length=1, max_length=40)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud_pred: int = Field(..., ge=0, le=1)
    threshold_used: float
    risk_tier: Literal["low", "medium", "high"]
    fallback_used: bool = False
    latency_ms: float