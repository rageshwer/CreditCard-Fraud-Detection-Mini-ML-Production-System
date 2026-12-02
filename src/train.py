"""
This script trains and tunes the threshold for the ML models (Baseline LogReg and LightGBM), stores them into artifacts to be 
served later via FastAPI.
"""
#===============================================================================================================================
# Importing required libraries:
#===============================================================================================================================
from __future__ import annotations
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from src.data_pipeline import prepare_datasets
#===============================================================================================================================
# Methods for tuning and training log reg and lgbm:
#===============================================================================================================================
def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, dict[str, float]]:
    '''
    This methods taken input y_true and y_prob (model prediction) and finds the best possible threshold
    on which the y_prob can be converted to 1/0 so that the model achieves the highest f1 score.
    '''
    best_thresh = 0.5   # default threshold
    best_f1 = -1.0
    best_stats = {}

    for thresh in np.linspace(0.05, 0.90, 86):
        preds = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
            best_stats = {
                "threshold": float(thresh),
                "val_f1_fraud": float(f1),
                "val_precision_fraud": float(precision_score(y_true, preds, zero_division=0)),
                "val_recall_fraud": float(recall_score(y_true, preds, zero_division=0)),
                "val_pr_auc": float(average_precision_score(y_true, y_prob)),
            }
    return best_thresh, best_stats


def train_models(data_path: Path, artifacts_dir: Path) -> dict:
    '''
    This method loads, splits and processes the dataset using the prepare_datasets method from pipeline.py
    to make this script self contained. This function then trains a baseling LogReg and LightGBM, tunes their
    threshold and stores these models in artifacts/ dir.
    '''
    (X_train, y_train), (X_val, y_val), _, _ = prepare_datasets(data_path, artifacts_dir)

    # 1. Interpretable baseline: class-weighted Logistic Regression
    baseline_model = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    )
    baseline_model.fit(X_train, y_train)
    val_base_prob = baseline_model.predict_proba(X_val)[:, 1]
    base_thresh, base_val_metrics = tune_threshold(y_val, val_base_prob)

    # 2. Primary model: LightGBM with scale_pos_weight for severe imbalance
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    pos_weight = float(n_neg / n_pos)

    lgb_model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=10000,
        scale_pos_weight=pos_weight,
        random_state=42,
        verbose=-1,
    )
    lgb_model.fit(X_train, y_train)
    val_lgb_prob = lgb_model.predict_proba(X_val)[:, 1]
    lgb_thresh, lgb_val_metrics = tune_threshold(y_val, val_lgb_prob)

    joblib.dump(baseline_model, artifacts_dir / "baseline_model.joblib")
    joblib.dump(lgb_model, artifacts_dir / "fraud_model.joblib")

    # Storing the config for the primary lgbm model as model_config.json
    config = {
        "primary_model": "lightgbm",
        "decision_threshold": lgb_thresh,
        "baseline_threshold": base_thresh,
        "scale_pos_weight": pos_weight,
        "validation_metrics": {
            "baseline_logistic_regression": base_val_metrics,
            "primary_lightgbm": lgb_val_metrics,
        },
    }
    (artifacts_dir / "model_config.json").write_text(json.dumps(config, indent=2))
    return config

#===============================================================================================================================
# Executing script:
#===============================================================================================================================
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    result = train_models(base_dir / "data" / "cc_fraud.csv", base_dir / "artifacts")
    print(json.dumps(result, indent=2))