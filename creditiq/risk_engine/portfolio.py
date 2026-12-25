"""Portfolio-level aggregates and concentration metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from creditiq.config import CONCENTRATION_WARNING_PCT, HIGH_RISK_PD_THRESHOLD
from creditiq.risk_engine.expected_loss import enrich_with_risk_metrics, expected_loss
from creditiq.risk_engine.pd import validate_pd
from creditiq.risk_engine.risk_classification import RiskCategory, assign_risk_categories


@dataclass(frozen=True)
class PortfolioLoan:
    """Single loan inputs for portfolio analysis."""

    loan_id: str
    pd: float
    lgd: float
    ead: float
    industry: Optional[str] = None
    country: Optional[str] = None


def loans_from_dataframe(df: pd.DataFrame) -> List[PortfolioLoan]:
    """Build loan records from a enriched or raw portfolio DataFrame."""
    work = enrich_with_risk_metrics(df) if "el" not in df.columns else df.copy()
    if "pd" not in work.columns:
        raise ValueError("DataFrame must contain 'pd'")
    loans: List[PortfolioLoan] = []
    for _, row in work.iterrows():
        loans.append(
            PortfolioLoan(
                loan_id=str(row.get("loan_id", row.name)),
                pd=validate_pd(float(row["pd"])),
                lgd=float(row["lgd"]),
                ead=float(row["ead"]),
                industry=str(row["industry"]) if "industry" in work.columns else None,
                country=str(row["country"]) if "country" in work.columns else None,
            )
        )
    return loans


def _concentration(series: pd.Series) -> Dict[str, Any]:
    """Share of total by category; flag if any exceeds warning threshold."""
    total = series.sum()
    if total <= 0:
        return {"shares": {}, "max_share": 0.0, "concentration_warning": False}
    shares = (series / total).to_dict()
    max_share = float(max(shares.values())) if shares else 0.0
    return {
        "shares": {str(k): float(v) for k, v in shares.items()},
        "max_share": max_share,
        "concentration_warning": max_share >= CONCENTRATION_WARNING_PCT,
    }


def analyze_portfolio(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute portfolio metrics: exposure, counts, averages, EL, concentrations,
    high-risk loans, and risk distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Must include pd; lgd/ead or fields to derive them; optional industry, country.
    """
    work = enrich_with_risk_metrics(df)
    n = len(work)
    pds = work["pd"].astype(float).values
    lgds = work["lgd"].astype(float).values
    eads = work["ead"].astype(float).values
    els = work["el"].astype(float).values

    high_risk_mask = pds >= HIGH_RISK_PD_THRESHOLD
    high_risk_ids = (
        work.loc[high_risk_mask, "loan_id"].astype(str).tolist()
        if "loan_id" in work.columns
        else work.index[high_risk_mask].astype(str).tolist()
    )

    categories = assign_risk_categories(pds)
    risk_dist = pd.Series([c.value for c in categories]).value_counts().to_dict()

    result: Dict[str, Any] = {
        "total_exposure": float(np.sum(eads)),
        "total_loans": n,
        "average_pd": float(np.mean(pds)) if n else 0.0,
        "average_lgd": float(np.mean(lgds)) if n else 0.0,
        "total_expected_loss": float(np.sum(els)),
        "average_expected_loss": float(np.mean(els)) if n else 0.0,
        "high_risk_loan_count": int(high_risk_mask.sum()),
        "high_risk_loan_ids": high_risk_ids,
        "high_risk_pd_threshold": HIGH_RISK_PD_THRESHOLD,
        "risk_distribution": risk_dist,
    }

    if "industry" in work.columns:
        exp_by_ind = work.groupby("industry")["ead"].sum()
        result["industry_concentration"] = _concentration(exp_by_ind)
        result["expected_loss_by_industry"] = (
            work.groupby("industry")["el"].sum().sort_values(ascending=False).to_dict()
        )

    if "country" in work.columns:
        exp_by_cty = work.groupby("country")["ead"].sum()
        result["country_concentration"] = _concentration(exp_by_cty)
        result["expected_loss_by_country"] = (
            work.groupby("country")["el"].sum().sort_values(ascending=False).to_dict()
        )

    return result