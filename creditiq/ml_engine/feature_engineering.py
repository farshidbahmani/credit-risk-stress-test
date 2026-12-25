"""Optional derived features for credit models."""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple, interpretable derived features.

    Applied before train/test split in the training pipeline only.
    """
    out = df.copy()
    if {"loan_amount", "annual_income"}.issubset(out.columns):
        out["loan_to_income"] = out["loan_amount"] / out["annual_income"].clip(lower=1)
    if {"outstanding_balance", "loan_amount"}.issubset(out.columns):
        out["utilization"] = out["outstanding_balance"] / out["loan_amount"].clip(lower=1)
    if {"late_payments", "loan_term"}.issubset(out.columns):
        out["late_payment_intensity"] = out["late_payments"] / out["loan_term"].clip(lower=1)
    return out