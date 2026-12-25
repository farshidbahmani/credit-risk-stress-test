import pandas as pd

from creditiq.ml_engine.data_loader import generate_synthetic_credit_dataset
from creditiq.ml_engine.preprocessing import (
    class_balance_report,
    drop_leakage_columns,
    prepare_xy,
    stratified_train_test_split,
)


def test_drop_leakage():
    df = generate_synthetic_credit_dataset(n_observations=100, random_seed=1)
    cleaned = drop_leakage_columns(df)
    assert "pd" not in cleaned.columns
    assert "default" in cleaned.columns


def test_prepare_xy():
    df = generate_synthetic_credit_dataset(n_observations=100, random_seed=1)
    X, y = prepare_xy(df)
    assert y is not None
    assert len(X) == len(y)
    assert "loan_id" not in X.columns
    assert "default" not in X.columns


def test_stratified_split():
    df = generate_synthetic_credit_dataset(n_observations=200, random_seed=1)
    X, y = prepare_xy(df)
    X_tr, X_te, y_tr, y_te = stratified_train_test_split(X, y)
    assert len(X_tr) + len(X_te) == len(X)
    assert class_balance_report(y_tr).n_total > 0