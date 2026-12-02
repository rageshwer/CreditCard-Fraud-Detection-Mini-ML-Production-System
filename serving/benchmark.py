"""
This is the benchmarking script for both : batch processing (predict_batch.py throughput calculation) and 
online api call (latency calculation).
This uses the same held out data/test_set.csv for batch and a sample payload for api call to create a benchmark_summary.json 
for batch and online api call and stores them into artifacts/benchmark_summary.json
"""
#===============================================================================================================================
# Importing libraries:
#===============================================================================================================================
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from tests.predict_batch import run_batch_scoring
from serving.app import app
#===============================================================================================================================
# Methods for loading test set and benchmarking (batch and api):
#===============================================================================================================================
def _resolve_input_csv(data_dir: Path) -> Path:
    '''
    Loads the held out test_set.csv
    '''
    test_set = data_dir / "test_set.csv"
    if test_set.exists():
        return test_set
    candidates = [
        p for p in sorted(data_dir.glob("*.csv")) if not p.name.endswith("_predictions.csv")
    ]
    if not candidates:
        raise FileNotFoundError(f"No input CSV found in {data_dir}")
    return candidates[0]


def benchmark_api(n_warmup: int = 20, n_requests: int = 250) -> dict:
    '''
    Returns a dict containing p50, p95 and p99 latency measures for a sample payload.
    '''
    sample_payload = {
        "transaction_id": "BENCH_001",
        "timestamp": "2026-02-10T02:15:00",
        "amount": 1450.0,
        "transaction_hour": 2,
        "velocity_last_24h": 9,
        "foreign_transaction": 1,
        "location_mismatch": 1,
        "device_trust_score": 28.5,
        "cardholder_age": 34,
        "merchant_category": "electronics",
    }
    latencies_ms = []
    with TestClient(app) as client:
        for _ in range(n_warmup):
            client.post("/predict", json=sample_payload)

        for i in range(n_requests):
            payload = dict(sample_payload, transaction_id=f"BENCH_{i:04d}")
            t0 = time.perf_counter()
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "api_requests_measured": n_requests,
        "latency_ms_p50": round(float(np.percentile(arr, 50)), 3),
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 3),
        "latency_ms_p99": round(float(np.percentile(arr, 99)), 3),
    }


def benchmark_batch(input_csv: Path, out_csv: Path,artifacts_dir: Path) -> dict:
    '''
    As done in the predict_batch.py, we use the test_set.csv and store the output csv in the 
    data/benchmark_batch_out.csv
    '''
    out_path = out_csv / "benchmark_batch_out.csv"

    t0 = time.perf_counter()
    run_batch_scoring(input_csv, out_path, artifacts_dir)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    n_rows = len(pd.read_csv(input_csv))
    return {
        "batch_input_file": input_csv.name,
        "batch_rows": int(n_rows),
        "batch_elapsed_sec": round(elapsed, 4),
        "batch_throughput_records_per_sec": round(n_rows / elapsed, 2),
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    batch_input = _resolve_input_csv(base_dir / "data")
    summary = {
        "online_api": benchmark_api(),
        "batch_cli": benchmark_batch(batch_input, base_dir / "data", base_dir / "artifacts"),
    }
    (base_dir / "artifacts" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))