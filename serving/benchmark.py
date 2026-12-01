from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from serving.app import app
from predict_batch import run_batch_scoring


def benchmark_api(n_warmup: int = 20, n_requests: int = 250) -> dict:
    sample_payload = {
        "transaction_id": "BENCH_001",
        "timestamp": "2026-02-10T02:15:00",
        "amount": 1450.0,
        "hour_of_day": 2,
        "txn_velocity_1h": 5,
        "distance_from_home_km": 320.0,
        "foreign_txn_flag": 1,
        "card_present_flag": 0,
        "merchant_category": "electronics",
        "channel": "ecommerce",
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


def benchmark_batch(data_path: Path, artifacts_dir: Path) -> dict:
    out_path = artifacts_dir / "benchmark_batch_out.csv"
    t0 = time.perf_counter()
    run_batch_scoring(data_path, out_path, artifacts_dir)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    import pandas as pd
    n_rows = len(pd.read_csv(data_path))
    return {
        "batch_rows": int(n_rows),
        "batch_elapsed_sec": round(elapsed, 4),
        "batch_throughput_records_per_sec": round(n_rows / elapsed, 2),
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    summary = {
        "online_api": benchmark_api(),
        "batch_cli": benchmark_batch(base_dir / "data" / "transactions.csv", base_dir / "artifacts"),
    }
    (base_dir / "artifacts" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))