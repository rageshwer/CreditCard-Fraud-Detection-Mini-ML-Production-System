"""
This python script loads the CC Fraud dataset, splits it into train and test datasets, process and engineer any required
features. This stores the partitioned datasets and preprocessor in the artifacts/ dir for later use. 
"""
#===============================================================================================================================
# Importing required libraries:
#===============================================================================================================================
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
#===============================================================================================================================
# Categorizing the features present in the dataset:
#===============================================================================================================================
NUMERIC_FEATURES = [
    "amount",
    "log_amount",               # created later
    "transaction_hour",
    "velocity_last_24h",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "cardholder_age",
]
CATEGORICAL_FEATURES = ["merchant_category"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "is_fraud"
ID_COLUMN = "transaction_id"
TIME_COLUMN = "event_time"      # created later

#===============================================================================================================================
# Functions to load, split and process the dataset:
#===============================================================================================================================
def load_raw_dataset(data_path: Path) -> pd.DataFrame:
    '''
    This methods loads the dataset via the given path.
    '''
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Place the downloaded 10,000-row CSV there first.")

    df = pd.read_csv(data_path)
    return df


def build_chronological_order(df: pd.DataFrame) -> pd.DataFrame:
    '''
    This method creates a event_time column so that the dataset can be ordered according to the time the event/txn
    happened. This creates a chronological split between train and test data to avoid any future data leakage
    while training the model.
    Since the dataset does not provide with any date or timestamp column, if we order the data according to the 
    transaction_hour, then an early transaction from next day could come first. So, to avoid this the dataset is 
    ordered in the way the transactions were present.
    '''
    ordered = df.copy()
    ordered["_row_idx"] = np.arange(len(ordered))
    ordered = ordered.sort_values("_row_idx", kind="mergesort").drop(columns=["_row_idx"])
    return ordered.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    '''
    This method checks for the data type present in each column and type casts it into correct format.
    The log_amount column is created to compensate for the skewness in the txn amount. The merchant
    category column is cleaned with empty columns being filled with "unknown".
    '''
    out = df.copy()
    amount = pd.to_numeric(out.get("amount"), errors="coerce")
    # Clipping the amount lower value to 0, to avoid any -ve value noise.
    safe_amount = np.clip(amount, a_min=0.0, a_max=None)
    out["amount"] = safe_amount
    out["log_amount"] = np.log1p(safe_amount.fillna(0.0)).where(safe_amount.notna(), np.nan)

    for col in [
        "transaction_hour",
        "velocity_last_24h",
        "foreign_transaction",
        "location_mismatch",
        "device_trust_score",
        "cardholder_age",
    ]:
        out[col] = pd.to_numeric(out.get(col), errors="coerce")

    if "merchant_category" not in out.columns:
        out["merchant_category"] = "unknown"
    out["merchant_category"] = out["merchant_category"].fillna("unknown").astype(str).str.strip()
    out.loc[out["merchant_category"] == "", "merchant_category"] = "unknown"

    return out


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    '''
    This method splits the dataset into train and val split. The test set is the remaining 15% of the dataset 
    from the end of val set to end of dataset.
    '''
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )


def build_preprocessor() -> ColumnTransformer:
    '''
    This method handles the preprocessing steps : imputing, scaling and encoding(cat cols).
    '''
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),      # we use median imputer as it is robust to outliers and noise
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
    '''
    This is the final method that calls all above functions to create the final clean and processed datasets and 
    store them in artifacts/ dir.
    '''
    raw_df = load_raw_dataset(data_path)
    ordered_df = build_chronological_order(raw_df)
    feat_df = add_features(ordered_df)

    train_df, val_df, test_df = chronological_split(feat_df)

    # Fit preprocessing strictly on the training set to prevent data leakage
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
    X_val = preprocessor.transform(val_df[FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])

    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()

    # Dumping (saving) the preprocessor in artifacts dir:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")

    # Saving train, val and test datasets(parquet) in artifacts dir
    train_df.to_parquet(artifacts_dir / "train_processed.parquet", index=False)
    val_df.to_parquet(artifacts_dir / "val_processed.parquet", index=False)
    test_df.to_parquet(artifacts_dir / "test_processed.parquet", index=False)

    '''
    Here, we export the held out test set as csv for batch prediction testing. (Explained in prdict_batch.py)
    '''
    test_scoring_cols = [c for c in [ID_COLUMN] + FEATURE_COLUMNS if c in test_df.columns]
    test_df[test_scoring_cols].to_csv(data_path.parent / "test_set.csv", index=False)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), preprocessor

#===============================================================================================================================
# Executing the script:
#===============================================================================================================================
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    csv_file = base_dir / "data" / "cc_fraud.csv"

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), _ = prepare_datasets(csv_file, base_dir / "artifacts")
    print(
        f"Loaded {csv_file.name} | Train: {X_tr.shape} (fraud={y_tr.mean():.4f}), "
        f"Val: {X_va.shape} (fraud={y_va.mean():.4f}), Test: {X_te.shape} (fraud={y_te.mean():.4f})"
    )