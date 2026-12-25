"""Apply macro scenarios to portfolio PDs and expected loss."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from creditiq.risk_engine.expected_loss import enrich_with_risk_metrics
from creditiq.risk_engine.pd import validate_pd_array
from creditiq.risk_engine.risk_classification import assign_risk_categories
from creditiq.stress_testing.macroeconomic import MacroSensitivity
from creditiq.stress_testing.scenarios import BASELINE_MACRO, StressScenario, PREDEFINED


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def stress_pd(
    pd_values: np.ndarray,
    scenario: StressScenario,
    *,
    baseline_macro=BASELINE_MACRO,
    sensitivity: MacroSensitivity | None = None,
) -> np.ndarray:
    """
    Shift borrower PDs via log-odds adjustment from macro scenario vs baseline.

    Stressed_PD = sigmoid(logit(PD) + delta_log_odds)
    """
    sens = sensitivity or MacroSensitivity()
    delta = sens.log_odds_shift(baseline_macro, scenario.macro)
    base = validate_pd_array(pd_values)
    if delta == 0.0:
        return base.copy()
    stressed = _sigmoid(_logit(base) + delta)
    return validate_pd_array(stressed)


def run_stress_test(
    df: pd.DataFrame,
    scenarios: List[StressScenario] | None = None,
    pd_col: str = "pd",
) -> Dict[str, Any]:
    """Run one or more scenarios; return stressed EL and risk shifts."""
    if pd_col not in df.columns:
        raise ValueError(f"Missing {pd_col}")
    scenarios = scenarios or list(PREDEFINED.values())

    work_df = df.copy()
    work_df["pd"] = pd.to_numeric(work_df[pd_col], errors="coerce")
    if work_df["pd"].isna().any():
        raise ValueError(f"Column {pd_col!r} contains non-numeric PD values")
    base_pds = validate_pd_array(work_df["pd"].astype(float).values)

    base_enriched = enrich_with_risk_metrics(work_df)
    base_el = float(base_enriched["el"].sum())
    base_risk = pd.Series(
        [c.value for c in assign_risk_categories(base_pds)]
    ).value_counts().to_dict()

    results: Dict[str, Any] = {
        "methodology_note": (
            "PDs are stressed using a documented log-odds shift from macro "
            "deviations vs baseline (see macroeconomic.MacroSensitivity). "
            "Illustrative only — not a regulatory model."
        ),
        "pd_column": pd_col,
        "baseline_portfolio_el": base_el,
        "baseline_risk_distribution": base_risk,
        "scenarios": {},
    }

    for scenario in scenarios:
        stressed_pd = stress_pd(base_pds, scenario)
        work = base_enriched.copy()
        work["pd"] = stressed_pd
        work = work.drop(columns=[c for c in ("el",) if c in work.columns])
        work = enrich_with_risk_metrics(work)
        stressed_el = float(work["el"].sum())
        risk_dist = pd.Series(
            [c.value for c in assign_risk_categories(stressed_pd)]
        ).value_counts().to_dict()

        industry_el = (
            work.groupby("industry")["el"].sum().sort_values(ascending=False).to_dict()
            if "industry" in work.columns
            else {}
        )

        results["scenarios"][scenario.name] = {
            "description": scenario.description,
            "macro": scenario.macro.model_dump(),
            "total_expected_loss": stressed_el,
            "el_change": stressed_el - base_el,
            "el_change_pct": (stressed_el - base_el) / base_el if base_el else 0.0,
            "risk_distribution": risk_dist,
            "expected_loss_by_industry": industry_el,
            "average_pd": float(stressed_pd.mean()),
        }

    return results