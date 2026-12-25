"""Train and compare logistic regression, random forest, and XGBoost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from creditiq.config import MODELS_DIR, RANDOM_SEED
from creditiq.ml_engine.evaluation import evaluate_predictions
from creditiq.ml_engine.feature_engineering import engineer_features
from creditiq.ml_engine.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessing_pipeline,
    class_balance_report,
    prepare_xy,
    stratified_train_test_split,
)

MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")


def _extend_feature_lists(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric = [c for c in NUMERIC_FEATURES if c in X.columns]
    numeric += [c for c in ("loan_to_income", "utilization", "late_payment_intensity") if c in X.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    return numeric, categorical


def _build_estimator(name: str) -> Any:
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            scale_pos_weight=1.0,
        )
    raise ValueError(f"Unknown model: {name}")


def train_all_models(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Train models, evaluate on hold-out set, save artifacts."""
    fe = engineer_features(df)
    X, y = prepare_xy(fe)
    if y is None:
        raise ValueError("Training requires target column")
    balance = class_balance_report(y)
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    numeric, categorical = _extend_feature_lists(X)
    results: Dict[str, Any] = {
        "class_balance": balance.__dict__,
        "models": {},
        "best_model": None,
    }
    best_auc = -1.0
    best_name = ""

    for name in MODEL_NAMES:
        if name == "xgboost" and balance.n_positive > 0:
            scale = float(balance.n_negative / max(balance.n_positive, 1))
            estimator = _build_estimator(name)
            estimator.set_params(scale_pos_weight=scale)
        else:
            estimator = _build_estimator(name)

        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessing_pipeline(numeric, categorical)),
                ("clf", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test.values, y_prob)

        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipe, model_path)

        results["models"][name] = {
            "metrics": metrics.to_dict(),
            "model_path": str(model_path),
        }
        if metrics.roc_auc > best_auc:
            best_auc = metrics.roc_auc
            best_name = name

    results["best_model"] = best_name
    meta_path = MODELS_DIR / "training_metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    joblib.dump({"best_model": best_name, "numeric": numeric, "categorical": categorical}, MODELS_DIR / "manifest.joblib")
    return results


def evaluate_trained_model(
    df: pd.DataFrame,
    *,
    model_name: str | None = None,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Evaluate a saved model using the same stratified hold-out split as training."""
    fe = engineer_features(df)
    X, y = prepare_xy(fe)
    if y is None:
        raise ValueError("Missing target")
    _, X_test, _, y_test = stratified_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    manifest = joblib.load(MODELS_DIR / "manifest.joblib")
    name = model_name or manifest["best_model"]
    pipe = joblib.load(MODELS_DIR / f"{name}.joblib")
    y_prob = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_predictions(y_test.values, y_prob)
    return {"model": name, "metrics": metrics.to_dict()}