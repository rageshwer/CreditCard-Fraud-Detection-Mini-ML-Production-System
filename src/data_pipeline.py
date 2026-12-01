"""

"""
#====================================================================================================================
# Importing Libraries
#====================================================================================================================
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
#====================================================================================================================
# 
#====================================================================================================================
NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "hour_of_day",
    "txn_velocity_1h",
    "distance_from_home_km",
    "foreign_txn_flag",
    "card_present_flag",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "is_fraud"
ID_COLUMN = "transaction_id"
TIME_COLUMN = "timestamp"

#====================================================================================================================
#====================================================================================================================
def generate_synthetic_fraud_data(
    output_path: Path, n_rows: int = 15000, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    # Inter-arrival times in seconds (chronological order)
    step_seconds = rng.integers(5, 120, size=n_rows)
    timestamps = start_ts + pd.to_timedelta(np.cumsum(step_seconds), unit="s")

    categories = ["grocery", "electronics", "travel", "dining", "online_retail", "atm"]
    channels = ["chip", "contactless", "ecommerce", "swipe"]

    merchant_category = rng.choice(
        categories, size=n_rows, p=[0.24, 0.14, 0.12, 0.20, 0.22, 0.08]
    )
    channel = rng.choice(channels, size=n_rows, p=[0.35, 0.25, 0.30, 0.10])
    amount = np.round(rng.lognormal(mean=3.6, sigma=1.15, size=n_rows), 2)
    amount = np.clip(amount, 1.0, 15000.0)
    hour_of_day = timestamps.hour.to_numpy()
    txn_velocity_1h = rng.poisson(lam=1.8, size=n_rows) + (
        (hour_of_day < 5).astype(int) * rng.integers(0, 4, size=n_rows)
    )
    distance_from_home_km = np.round(
        rng.exponential(scale=14.0, size=n_rows), 2
    )
    foreign_txn_flag = (rng.random(n_rows) < 0.07).astype(int)
    card_present_flag = (channel != "ecommerce").astype(int)

    # Risk score designed to produce ~0.7% realistic fraud imbalance
    logit = (
        -6.8
        + 0.00045 * amount
        + 0.42 * txn_velocity_1h
        + 0.018 * distance_from_home_km
        + 1.15 * foreign_txn_flag
        - 0.75 * card_present_flag
        + np.where(merchant_category == "electronics", 0.55, 0.0)
        + np.where(merchant_category == "travel", 0.45, 0.0)
        + np.where(hour_of_day < 5, 0.65, 0.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(n_rows) < probs).astype(int)

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"TXN_{i:07d}" for i in range(n_rows)],
            TIME_COLUMN: timestamps,
            "amount": amount,
            "hour_of_day": hour_of_day,
            "txn_velocity_1h": txn_velocity_1h,
            "distance_from_home_km": distance_from_home_km,
            "foreign_txn_flag": foreign_txn_flag,
            "card_present_flag": card_present_flag,
            "merchant_category": merchant_category,
            "channel": channel,
            TARGET_COLUMN: is_fraud,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    safe_amount = np.clip(pd.to_numeric(out["amount"], errors="coerce"), a_min=0.0, a_max=None)
    out["amount"] = safe_amount
    out["log_amount"] = np.log1p(safe_amount)
    if TIME_COLUMN in out.columns:
        ts = pd.to_datetime(out[TIME_COLUMN], errors="coerce")
        out["hour_of_day"] = out["hour_of_day"].fillna(ts.dt.hour).fillna(12).astype(int)
    for col in ["txn_velocity_1h", "distance_from_home_km", "foreign_txn_flag", "card_present_flag"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("unknown").astype(str)
    return out


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values(TIME_COLUMN, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:val_end].copy(),
        ordered.iloc[val_end:].copy(),
    )


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_datasets(data_path: Path, artifacts_dir: Path):
    if not data_path.exists():
        df = generate_synthetic_fraud_data(data_path)
    else:
        df = pd.read_csv(data_path)

    df_feat = add_features(df)
    train_df, val_df, test_df = chronological_split(df_feat)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
    X_val = preprocessor.transform(val_df[FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])

    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    train_df.to_parquet(artifacts_dir / "train_processed.parquet", index=False)
    val_df.to_parquet(artifacts_dir / "val_processed.parquet", index=False)
    test_df.to_parquet(artifacts_dir / "test_processed.parquet", index=False)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), preprocessor


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    prepare_datasets(base_dir / "data" / "transactions.csv", base_dir / "artifacts")
    print("Data pipeline completed and artifacts saved.")