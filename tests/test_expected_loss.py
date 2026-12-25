import pandas as pd
import pytest

from creditiq.risk_engine.expected_loss import (
    average_expected_loss,
    expected_loss,
    expected_loss_by_industry,
    portfolio_expected_loss,
)


def test_expected_loss_formula():
    # PD 0.1 * LGD 0.45 * EAD 1000 = 45
    assert expected_loss(0.1, 0.45, 1000) == pytest.approx(45.0)


def test_portfolio_and_average_el():
    pd_v = [0.1, 0.2]
    lgd = [0.5, 0.5]
    ead = [1000, 1000]
    assert portfolio_expected_loss(pd_v, lgd, ead) == 150.0
    assert average_expected_loss(pd_v, lgd, ead) == 75.0


def test_el_by_industry():
    df = pd.DataFrame(
        {
            "pd": [0.1, 0.2],
            "lgd": [0.5, 0.5],
            "ead": [1000, 1000],
            "industry": ["A", "A"],
        }
    )
    by_ind = expected_loss_by_industry(df)
    assert by_ind["A"] == 150.0