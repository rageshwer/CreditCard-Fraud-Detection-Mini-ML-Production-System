"""
This script executes the batch based prediction using the whole data pipeline and the model artifacts. This demonstrates
the End-of-day/hourly fraud review queues, retroactive transaction audits, risk-list updates, or offline scoring of large transaction 
files where immediate sub-second response at checkout isn't required and saves transaction_id, fraud_probability, is_fraud_pred, 
and threshold_used to an output CSV (data/test_predictions.csv) and logs execution status.

The throughput is calculated in serving/benchmark.py

The online path (API serving using /predict and its benchmarking where p95/p99 latency matters) is done in the test_pipeline_and_api.py 
and serving/benchmark.py
"""
#===============================================================================================================================
# Importing Libraries:
#===============================================================================================================================
from __future__ import annotations
import json
import logging
from pathlib import Path
import joblib
import pandas as pd
from src.data_pipeline import FEATURE_COLUMNS, ID_COLUMN, add_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("batch-scorer")
#===============================================================================================================================
# Methods and main function execution:
#===============================================================================================================================

def run_batch_scoring(input_csv: Path, output_csv: Path, artifacts_dir: Path) -> Path:
    '''
    This method takes input the batch test csv path, output path for batch predictions and artifacts dir.
    '''
    if not input_csv.exists():
        raise FileNotFoundError(f"Input file not found: {input_csv}")

    # Loading the artifacts:
    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    model = joblib.load(artifacts_dir / "fraud_model.joblib")
    config = json.loads((artifacts_dir / "model_config.json").read_text())
    threshold = float(config.get("decision_threshold", 0.5))

    raw_df = pd.read_csv(input_csv)
    feat_df = add_features(raw_df)
    X_proc = preprocessor.transform(feat_df[FEATURE_COLUMNS])

    probs = model.predict_proba(X_proc)[:, 1]
    preds = (probs >= threshold).astype(int)

    out_df = pd.DataFrame(
        {
            ID_COLUMN: raw_df[ID_COLUMN],
            "fraud_probability": probs.round(6),
            "is_fraud_pred": preds,
            "threshold_used": threshold,
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    logger.info("Scored %d rows -> %s (flagged=%d)", len(out_df), output_csv, int(preds.sum()))
    return output_csv


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    run_batch_scoring(base_dir / "data" / "test_set.csv", base_dir / "data" / "test_predictions.csv", base_dir / "artifacts")