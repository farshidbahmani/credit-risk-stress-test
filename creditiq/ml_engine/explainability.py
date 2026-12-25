"""SHAP explanations for credit models."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from creditiq.config import MODELS_DIR, REPORTS_DIR
from creditiq.ml_engine.feature_engineering import engineer_features
from creditiq.ml_engine.predict import load_model
from creditiq.ml_engine.preprocessing import prepare_xy


def _transformed_feature_names(pipe, X: pd.DataFrame) -> list:
    prep = pipe.named_steps["prep"]
    names = prep.get_feature_names_out()
    return [str(n) for n in names]


def explain_model(
    df: pd.DataFrame,
    *,
    model_name: Optional[str] = None,
    sample_size: int = 500,
    loan_index: int = 0,
) -> dict:
    """
    Compute SHAP values and save global / local plots to reports/.

    Uses a background sample for Tree/linear explainers.
    """
    pipe, used_name = load_model(model_name)
    fe = engineer_features(df)
    X, _ = prepare_xy(fe, include_target=False)
    if len(X) > sample_size:
        X_bg = X.sample(n=sample_size, random_state=42)
    else:
        X_bg = X

    clf = pipe.named_steps["clf"]
    X_transformed = pipe.named_steps["prep"].transform(X_bg)
    feature_names = _transformed_feature_names(pipe, X_bg)

    explainer: shap.Explainer
    if hasattr(clf, "feature_importances_"):
        explainer = shap.TreeExplainer(clf, data=X_transformed, feature_perturbation="interventional")
    else:
        explainer = shap.LinearExplainer(clf, X_transformed, feature_names=feature_names)

    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = REPORTS_DIR / f"shap_{used_name}"

    plt.figure()
    shap.summary_plot(
        shap_values,
        features=X_transformed,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(f"{prefix}_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    idx = min(max(loan_index, 0), len(X_bg) - 1)
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = ev[1] if len(ev) > 1 else ev[0]
    explanation = shap.Explanation(
        values=shap_values[idx],
        base_values=ev,
        data=X_transformed[idx],
        feature_names=feature_names,
    )
    shap.plots.waterfall(explanation, show=False, max_display=15)
    plt.savefig(f"{prefix}_borrower_{idx}.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = sorted(
        zip(feature_names, mean_abs),
        key=lambda x: x[1],
        reverse=True,
    )[:20]

    return {
        "model": used_name,
        "global_importance": [{"feature": f, "mean_abs_shap": float(v)} for f, v in importance],
        "plots": {
            "summary": f"{prefix}_summary.png",
            "local_waterfall": f"{prefix}_borrower_{idx}.png",
        },
        "explained_row_index": idx,
    }