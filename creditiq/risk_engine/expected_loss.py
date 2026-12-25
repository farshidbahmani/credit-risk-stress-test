"""Expected Loss (EL = PD × LGD × EAD) at loan and portfolio level."""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from creditiq.risk_engine.ead import calculate_ead, validate_ead
from creditiq.risk_engine.lgd import validate_lgd
from creditiq.risk_engine.pd import validate_pd
from creditiq.risk_engine.risk_classification import RiskCategory, assign_risk_category


class ExpectedLossValidationError(ValueError):
    """Raised when EL inputs are invalid."""


def expected_loss(pd_value: float, lgd: float, ead: float) -> float:
    """
    Individual loan expected loss.

    EL = PD × LGD × EAD
    """
    pd_v = validate_pd(pd_value)
    lgd_v = validate_lgd(lgd)
    ead_v = validate_ead(ead)
    return float(pd_v * lgd_v * ead_v)


def portfolio_expected_loss(
    pd_values: Sequence[float],
    lgd_values: Sequence[float],
    ead_values: Sequence[float],
) -> float:
    """Sum of expected loss across loans."""
    if not (len(pd_values) == len(lgd_values) == len(ead_values)):
        raise ExpectedLossValidationError("pd, lgd, and ead sequences must have equal length")
    if len(pd_values) == 0:
        return 0.0
    total = 0.0
    for pd_i, lgd_i, ead_i in zip(pd_values, lgd_values, ead_values):
        total += expected_loss(pd_i, lgd_i, ead_i)
    return total


def average_expected_loss(
    pd_values: Sequence[float],
    lgd_values: Sequence[float],
    ead_values: Sequence[float],
) -> float:
    """Mean expected loss per loan."""
    n = len(pd_values)
    if n == 0:
        raise ExpectedLossValidationError("Cannot compute average EL on empty portfolio")
    return portfolio_expected_loss(pd_values, lgd_values, ead_values) / n


def _els_from_frame(df: pd.DataFrame) -> pd.Series:
    required = {"pd", "lgd", "ead"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing columns: {missing}")
    return df.apply(lambda row: expected_loss(row["pd"], row["lgd"], row["ead"]), axis=1)


def expected_loss_by_industry(df: pd.DataFrame, industry_col: str = "industry") -> pd.Series:
    """Aggregate EL by industry."""
    if industry_col not in df.columns:
        raise ValueError(f"Column {industry_col!r} not found")
    work = df.copy()
    work["_el"] = _els_from_frame(work)
    return work.groupby(industry_col)["_el"].sum().sort_values(ascending=False)


def expected_loss_by_country(df: pd.DataFrame, country_col: str = "country") -> pd.Series:
    """Aggregate EL by country."""
    if country_col not in df.columns:
        raise ValueError(f"Column {country_col!r} not found")
    work = df.copy()
    work["_el"] = _els_from_frame(work)
    return work.groupby(country_col)["_el"].sum().sort_values(ascending=False)


def expected_loss_by_risk_category(
    df: pd.DataFrame,
    pd_col: str = "pd",
) -> Mapping[RiskCategory, float]:
    """Aggregate EL by assigned risk category from PD."""
    if pd_col not in df.columns:
        raise ValueError(f"Column {pd_col!r} not found")
    work = df.copy()
    work["_el"] = _els_from_frame(work)
    work["_risk_cat"] = work[pd_col].apply(
        lambda x: assign_risk_category(validate_pd(float(x))).value
    )
    grouped = work.groupby("_risk_cat")["_el"].sum()
    return {RiskCategory(k): float(v) for k, v in grouped.items()}


def enrich_with_risk_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ead, lgd (if recoverable), and el columns from standard loan fields.

    Expects: pd, and either (lgd) or (recovery_rate), and either (ead) or
    (outstanding_balance, optional undrawn/limit/ccf).
    """
    out = df.copy()
    if "ead" not in out.columns:
        out["ead"] = out.apply(
            lambda r: calculate_ead(
                float(r["outstanding_balance"]),
                float(r.get("undrawn_commitment", 0.0)),
                float(r.get("credit_conversion_factor", 0.0)),
            ),
            axis=1,
        )
    if "lgd" not in out.columns:
        if "recovery_rate" not in out.columns:
            raise ValueError("DataFrame must contain 'lgd' or 'recovery_rate'")
        from creditiq.risk_engine.lgd import calculate_lgd_from_recovery

        out["lgd"] = out["recovery_rate"].apply(
            lambda rr: calculate_lgd_from_recovery(float(rr))
        )
    out["el"] = _els_from_frame(out)
    return out