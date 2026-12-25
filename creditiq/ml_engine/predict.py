"""PD prediction from trained models."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import joblib
import numpy as np
import pandas as pd

from creditiq.config import MODELS_DIR
from creditiq.ml_engine.feature_engineering import engineer_features
from creditiq.ml_engine.preprocessing import ID_COL, prepare_xy
from creditiq.risk_engine.pd import wrap_model_scores_as_pd
from creditiq.risk_engine.risk_classification import assign_risk_categories


def load_model(model_name: Optional[str] = None) -> tuple:
    manifest_path = MODELS_DIR / "manifest.joblib"
    if not manifest_path.exists():
        raise FileNotFoundError("No trained models found. Run train-model first.")
    manifest = joblib.load(manifest_path)
    name = model_name or manifest["best_model"]
    pipe = joblib.load(MODELS_DIR / f"{name}.joblib")
    return pipe, name


def predict_pd(
    df: pd.DataFrame,
    *,
    model_name: Optional[str] = None,
    calibrated: bool = True,
) -> pd.DataFrame:
    """
    Predict default probability (PD) for each row.

    Returns copy of input with ``pd_predicted`` and ``risk_category``.
    """
    pipe, used_model = load_model(model_name)
    fe = engineer_features(df)
    X, _ = prepare_xy(fe, include_target=False)
    probs = pipe.predict_proba(X)[:, 1]
    validated, _source = wrap_model_scores_as_pd(probs, calibrated=calibrated)

    out = df.copy()
    out["pd_predicted"] = validated
    out["model_used"] = used_model
    out["risk_category"] = [c.value for c in assign_risk_categories(validated)]
    return out


def predict_single_borrower(
    record: Union[dict, pd.Series],
    *,
    model_name: Optional[str] = None,
) -> float:
    row = pd.DataFrame([dict(record)])
    result = predict_pd(row, model_name=model_name)
    return float(result["pd_predicted"].iloc[0])


def export_predictions_csv(
    df: pd.DataFrame,
    output_path: Path | str,
    *,
    model_name: Optional[str] = None,
) -> Path:
    pred = predict_pd(df, model_name=model_name)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(path, index=False)
    return path