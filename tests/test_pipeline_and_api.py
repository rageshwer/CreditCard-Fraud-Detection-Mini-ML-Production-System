from pathlib import Path
from fastapi.testclient import TestClient

from serving.app import app
from src.data_pipeline import prepare_datasets
from src.train import train_models


def test_end_to_end_training_and_api(tmp_path: Path):
    data_file = tmp_path / "txns.csv"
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
                "hour_of_day": 14,
                "txn_velocity_1h": 1,
                "distance_from_home_km": 4.5,
                "foreign_txn_flag": 0,
                "card_present_flag": 1,
                "merchant_category": "grocery",
                "channel": "chip",
            },
        )
        assert valid_resp.status_code == 200
        assert "fraud_probability" in valid_resp.json()

        bad_resp = client.post("/predict", json={"transaction_id": "T_BAD", "amount": -50.0})
        assert bad_resp.status_code == 422