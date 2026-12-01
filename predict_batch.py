from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import joblib
import pandas as pd

from src.data_pipeline import FEATURE_COLUMNS, ID_COLUMN, add_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("batch-scorer")


def run_batch_scoring(input_csv: Path, output_csv: Path, artifacts_dir: Path) -> Path:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input file not found: {input_csv}")

    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    model = joblib.load(artifacts_dir / "fraud_model.joblib")
    config = json.loads((artifacts_dir / "model_config.json").read_text())
    threshold = float(config.get("decision_threshold", 0.5))

    raw_df = pd.read_csv(input_csv)
    if ID_COLUMN not in raw_df.columns:
        raw_df[ID_COLUMN] = [f"BATCH_ROW_{i:06d}" for i in range(len(raw_df))]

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


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Batch fraud scoring CLI")
    parser.add_argument("--input", type=Path, default=base_dir / "data" / "transactions.csv")
    parser.add_argument("--output", type=Path, default=base_dir / "data" / "batch_predictions.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=base_dir / "artifacts")
    args = parser.parse_args()
    run_batch_scoring(args.input, args.output, args.artifacts_dir)


if __name__ == "__main__":
    main()