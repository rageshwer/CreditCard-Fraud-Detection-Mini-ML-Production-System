"""
This script evaluates the trained models on the held out test set. The evaluation.json is stored in the artifacts/ dir.
"""
#===============================================================================================================================
# Importing required libraries:
#===============================================================================================================================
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
#===============================================================================================================================
# Method for evaluation:
#===============================================================================================================================
def evaluate_on_test(data_path: Path, artifacts_dir: Path) -> dict:
    '''
    This method also uses the prepare_datasets function from the pipeline.py to make this script self contained. This takes 
    input the dataset and the artifacts (config, baseline and primary model) and stores the evaluation.json in artifacts.
    '''
    _, _, (X_test, y_test), _ = prepare_datasets(data_path, artifacts_dir)
    config = json.loads((artifacts_dir / "model_config.json").read_text())
    baseline = joblib.load(artifacts_dir / "baseline_model.joblib")
    model = joblib.load(artifacts_dir / "fraud_model.joblib")

    # Baseline LogReg probabilities and prediction based on tuned threshold:
    base_prob = baseline.predict_proba(X_test)[:, 1]
    base_pred = (base_prob >= config["baseline_threshold"]).astype(int)

    # Primary LightGBM probabilities and prediction:
    lgb_prob = model.predict_proba(X_test)[:, 1]
    lgb_pred = (lgb_prob >= config["decision_threshold"]).astype(int)

    # Confusion matrix for lgbm:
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

#===============================================================================================================================
# Executing main:
#===============================================================================================================================
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    print(json.dumps(evaluate_on_test(base_dir / "data" / "cc_fraud.csv", base_dir / "artifacts"), indent=2))