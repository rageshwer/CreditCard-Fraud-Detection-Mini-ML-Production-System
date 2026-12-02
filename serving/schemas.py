"""
This is a helper script that holds the pydantic validation classes for verifying the schemas
during api calls.
"""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field

# Schema for the test id (row)  that needs to be checked for fraud/not fraud:
class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=64)
    amount: float = Field(..., gt=0.0, le=1_000_000.0)
    transaction_hour: int = Field(..., ge=0, le=23)
    velocity_last_24h: int = Field(..., ge=0, le=10_000)
    foreign_transaction: int = Field(..., ge=0, le=1)
    location_mismatch: int = Field(..., ge=0, le=1)
    device_trust_score: float = Field(..., ge=0.0, le=100.0)
    cardholder_age: int = Field(..., ge=18, le=120)
    merchant_category: str = Field(..., min_length=1, max_length=40)

# Schema for the response df to be sent:
class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud_pred: int = Field(..., ge=0, le=1)
    threshold_used: float
    risk_tier: Literal["low", "medium", "high"]
    fallback_used: bool = False
    latency_ms: float