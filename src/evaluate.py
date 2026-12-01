from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_pipeline import prepare_datasets


def evaluate_on_test(data_path: Path, artifacts_dir: Path) -> dict:
    _, _, (X_test, y_test), _ = prepare_datasets(data_path, artifacts_dir)
    config = json.loads((artifacts_dir / "model_config.json").read_text())
    baseline = joblib.load(artifacts_dir / "baseline_model.joblib")
    model = joblib.load(artifacts_dir / "fraud_model.joblib")

    base_prob = baseline.predict_proba(X_test)[:, 1]
    base_pred = (base_prob >= config["baseline_threshold"]).astype(int)

    lgb_prob = model.predict_proba(X_test)[:, 1]
    lgb_pred = (lgb_prob >= config["decision_threshold"]).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, lgb_pred, labels=[0, 1]).ravel()

    report = {
        "test_samples": int(len(y_test)),
        "test_fraud_rate": float(np.mean(y_test)),
        "baseline": {
            "pr_auc": float(average_precision_score(y_test, base_prob)),
            "f1_macro": float(f1_score(y_test, base_pred, average="macro", zero_division=0)),
            "fraud_precision": float(precision_score(y_test, base_pred, zero_division=0)),
            "fraud_recall": float(recall_score(y_test, base_pred, zero_division=0)),
        },
        "primary_lightgbm": {
            "threshold_used": float(config["decision_threshold"]),
            "pr_auc": float(average_precision_score(y_test, lgb_prob)),
            "f1_macro": float(f1_score(y_test, lgb_pred, average="macro", zero_division=0)),
            "fraud_precision": float(precision_score(y_test, lgb_pred, zero_division=0)),
            "fraud_recall": float(recall_score(y_test, lgb_pred, zero_division=0)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }
    (artifacts_dir / "test_evaluation.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    print(json.dumps(evaluate_on_test(base_dir / "data" / "transactions.csv", base_dir / "artifacts"), indent=2))