from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app
from src.data_pipeline import prepare_datasets
from src.train import train_models


def _make_sample_csv(csv_path: Path, n_rows: int = 200) -> Path:
    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i:05d}" for i in range(n_rows)],
            "amount": np.round(rng.uniform(5.0, 2500.0, size=n_rows), 2),
            "transaction_hour": rng.integers(0, 24, size=n_rows),
            "merchant_category": rng.choice(["grocery", "electronics", "travel", "dining"], size=n_rows),
            "foreign_transaction": rng.integers(0, 2, size=n_rows),
            "location_mismatch": rng.integers(0, 2, size=n_rows),
            "device_trust_score": np.round(rng.uniform(10.0, 99.0, size=n_rows), 1),
            "velocity_last_24h": rng.integers(0, 15, size=n_rows),
            "cardholder_age": rng.integers(20, 70, size=n_rows),
            "is_fraud": rng.choice([0, 1], size=n_rows, p=[0.95, 0.05]),
        }
    )
    df.to_csv(csv_path, index=False)
    return csv_path


def test_end_to_end_training_and_api(tmp_path: Path):
    data_file = _make_sample_csv(tmp_path / "sample_fraud.csv")
    art_dir = tmp_path / "artifacts"
    prepare_datasets(data_file, art_dir)
    cfg = train_models(data_file, art_dir)
    assert 0.05 <= cfg["decision_threshold"] <= 0.90

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200

        valid_resp = client.post(
            "/predict",
            json={
                "transaction_id": "T_100",
                "amount": 85.0,
                "transaction_hour": 14,
                "velocity_last_24h": 2,
                "foreign_transaction": 0,
                "location_mismatch": 0,
                "device_trust_score": 88.5,
                "cardholder_age": 31,
                "merchant_category": "grocery",
            },
        )
        assert valid_resp.status_code == 200
        assert "fraud_probability" in valid_resp.json()

        bad_resp = client.post("/predict", json={"transaction_id": "T_BAD", "amount": -50.0})
        assert bad_resp.status_code == 422