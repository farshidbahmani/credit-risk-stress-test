import pandas as pd
import pytest

from creditiq.ml_engine.data_loader import generate_synthetic_credit_dataset
from creditiq.risk_engine.portfolio import analyze_portfolio


def test_analyze_synthetic_portfolio():
    df = generate_synthetic_credit_dataset(n_observations=200, random_seed=0)
    summary = analyze_portfolio(df)
    assert summary["total_loans"] == 200
    assert summary["total_exposure"] > 0
    assert summary["total_expected_loss"] > 0
    assert "industry_concentration" in summary
    assert "country_concentration" in summary


def test_enrich_from_recovery_and_balance():
    df = pd.DataFrame(
        {
            "loan_id": ["1"],
            "pd": [0.1],
            "recovery_rate": [0.4],
            "outstanding_balance": [100_000],
            "undrawn_commitment": [0],
            "credit_conversion_factor": [0],
            "industry": ["retail"],
            "country": ["US"],
        }
    )
    s = analyze_portfolio(df)
    assert s["average_lgd"] == 0.6
    assert s["total_expected_loss"] == pytest.approx(6000.0)