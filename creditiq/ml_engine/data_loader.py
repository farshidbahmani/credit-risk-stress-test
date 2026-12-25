"""Data loading and synthetic credit portfolio generation.

IMPORTANT: All synthetic data is artificially generated for experimentation and
must NOT be presented as real bank or customer data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from creditiq.config import (
    DEFAULT_SYNTHETIC_FILENAME,
    RANDOM_SEED,
    SYNTHETIC_DATA_DIR,
    SYNTHETIC_N_OBSERVATIONS,
)

INDUSTRIES = (
    "manufacturing",
    "retail",
    "technology",
    "healthcare",
    "construction",
    "agriculture",
    "energy",
    "financial_services",
)

COUNTRIES = ("US", "UK", "DE", "FR", "CA", "AU", "JP", "BR")

EMPLOYMENT_STATUSES = ("employed", "self_employed", "contract", "unemployed")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def generate_synthetic_credit_dataset(
    n_observations: int = SYNTHETIC_N_OBSERVATIONS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate a reproducible synthetic credit portfolio.

    Default outcomes are generated from a logistic data-generating process using
    borrower features. A separate ``pd`` column provides illustrative PD inputs
    for the risk engine (slightly smoothed probabilities for portfolio math).

    Parameters
    ----------
    n_observations : int
        Number of loans to simulate.
    random_seed : int
        RNG seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic loan-level records.
    """
    rng = np.random.default_rng(random_seed)
    n = n_observations

    loan_ids = [f"LN-{i:06d}" for i in range(n)]
    age = rng.integers(21, 70, size=n)
    annual_income = rng.lognormal(mean=10.8, sigma=0.45, size=n).clip(15_000, 350_000)
    employment_years = rng.integers(0, 40, size=n)
    loan_amount = (annual_income * rng.uniform(0.2, 2.5, size=n)).clip(5_000, 500_000)
    outstanding_balance = loan_amount * rng.uniform(0.3, 1.0, size=n)
    interest_rate = rng.uniform(0.03, 0.18, size=n)
    debt_to_income = (loan_amount / annual_income).clip(0.05, 3.0)
    credit_score = (700 - 80 * debt_to_income + rng.normal(0, 35, size=n)).clip(300, 850).astype(int)
    previous_defaults = rng.binomial(1, 0.08, size=n)
    late_payments = rng.poisson(0.6, size=n).clip(0, 12)
    loan_term = rng.choice([12, 24, 36, 48, 60, 84, 120], size=n)
    employment_status = rng.choice(EMPLOYMENT_STATUSES, size=n, p=[0.72, 0.12, 0.10, 0.06])
    industry = rng.choice(INDUSTRIES, size=n)
    country = rng.choice(COUNTRIES, size=n)

    # Data-generating logit for default (~ imbalanced)
    emp_factor = np.where(employment_status == "unemployed", 1.2, 0.0)
    emp_factor += np.where(employment_status == "contract", 0.35, 0.0)
    logit = (
        -4.2
        + 0.9 * previous_defaults
        + 0.15 * late_payments
        + 1.1 * (debt_to_income - 0.8).clip(0)
        - 0.004 * (credit_score - 650)
        + emp_factor
        + rng.normal(0, 0.35, size=n)
    )
    pd_true = _sigmoid(logit)
    default = rng.binomial(1, pd_true)

    # Risk-engine fields
    undrawn = np.maximum(0.0, loan_amount - outstanding_balance)
    ccf = np.where(undrawn > 0, rng.uniform(0.5, 0.85, size=n), 0.0)
    recovery_rate = rng.beta(5, 3, size=n) * 0.55 + 0.25  # ~ [0.25, 0.80]

    df = pd.DataFrame(
        {
            "loan_id": loan_ids,
            "age": age,
            "annual_income": np.round(annual_income, 2),
            "employment_years": employment_years,
            "loan_amount": np.round(loan_amount, 2),
            "outstanding_balance": np.round(outstanding_balance, 2),
            "undrawn_commitment": np.round(undrawn, 2),
            "credit_conversion_factor": np.round(ccf, 4),
            "interest_rate": np.round(interest_rate, 4),
            "debt_to_income": np.round(debt_to_income, 4),
            "credit_score": credit_score,
            "previous_defaults": previous_defaults,
            "late_payments": late_payments,
            "loan_term": loan_term,
            "employment_status": employment_status,
            "industry": industry,
            "country": country,
            "pd": np.round(pd_true, 6),
            "recovery_rate": np.round(recovery_rate, 4),
            "default": default,
        }
    )
    return df


def save_synthetic_dataset(
    df: pd.DataFrame | None = None,
    path: Path | None = None,
    **generate_kwargs: int,
) -> Path:
    """Generate (if needed) and write synthetic CSV to data/synthetic/."""
    if df is None:
        df = generate_synthetic_credit_dataset(**generate_kwargs)
    out_path = path or (SYNTHETIC_DATA_DIR / DEFAULT_SYNTHETIC_FILENAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def load_portfolio_csv(path: Path | str) -> pd.DataFrame:
    """Load a portfolio CSV for analysis."""
    return pd.read_csv(path)