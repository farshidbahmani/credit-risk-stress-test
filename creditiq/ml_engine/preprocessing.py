"""Missing values, outliers, encoding, scaling, train/test split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from creditiq.config import RANDOM_SEED

TARGET_COL = "default"
ID_COL = "loan_id"
LEAKAGE_COLS = {
    "pd",
    "recovery_rate",
    "undrawn_commitment",
    "credit_conversion_factor",
}

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "loan_amount",
    "outstanding_balance",
    "interest_rate",
    "debt_to_income",
    "credit_score",
    "previous_defaults",
    "late_payments",
    "loan_term",
]

CATEGORICAL_FEATURES = ["employment_status", "industry", "country"]


@dataclass
class ClassBalanceReport:
    """Summary of label imbalance in a dataset."""

    n_total: int
    n_positive: int
    n_negative: int
    positive_rate: float


def class_balance_report(y: pd.Series | np.ndarray) -> ClassBalanceReport:
    y_arr = np.asarray(y).astype(int)
    n_pos = int(y_arr.sum())
    n_total = len(y_arr)
    return ClassBalanceReport(
        n_total=n_total,
        n_positive=n_pos,
        n_negative=n_total - n_pos,
        positive_rate=n_pos / n_total if n_total else 0.0,
    )


def drop_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns that must not enter the ML feature set."""
    drop = [c for c in LEAKAGE_COLS if c in df.columns]
    return df.drop(columns=drop, errors="ignore")


def detect_outliers_iqr(
    series: pd.Series,
    factor: float = 1.5,
) -> pd.Series:
    """Boolean mask of IQR outliers (for reporting; imputation handles gaps)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (series < lower) | (series > upper)


def build_preprocessing_pipeline(
    numeric_features: List[str] | None = None,
    categorical_features: List[str] | None = None,
) -> ColumnTransformer:
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def prepare_xy(
    df: pd.DataFrame,
    *,
    include_target: bool = True,
) -> Tuple[pd.DataFrame, pd.Series | None]:
    """Feature matrix X and optional target y without leakage columns."""
    work = drop_leakage_columns(df)
    y = None
    if include_target:
        if TARGET_COL not in work.columns:
            raise ValueError(f"Missing target column {TARGET_COL!r}")
        y = work[TARGET_COL].astype(int)
    drop_cols = [c for c in (ID_COL, TARGET_COL) if c in work.columns]
    X = work.drop(columns=drop_cols)
    return X, y


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )