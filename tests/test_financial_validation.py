import numpy as np
import pandas as pd
import pytest

from creditiq.risk_engine.ead import EADValidationError, calculate_ead, validate_ccf, validate_ead
from creditiq.risk_engine.expected_loss import (
    ExpectedLossValidationError,
    average_expected_loss,
    expected_loss,
    expected_loss_by_country,
    expected_loss_by_industry,
    portfolio_expected_loss,
)
from creditiq.risk_engine.lgd import LGDValidationError, calculate_lgd_from_recovery, validate_lgd, validate_recovery_rate
from creditiq.risk_engine.pd import PDValidationError, validate_pd
from creditiq.stress_testing.scenarios import adverse_scenario, baseline_scenario
from creditiq.stress_testing.stress_engine import run_stress_test, stress_pd


@pytest.mark.parametrize(
    "pd_val,lgd,ead,expected",
    [
        (0.0, 0.5, 10_000, 0.0),
        (1.0, 0.5, 10_000, 5_000.0),
        (0.1, 0.0, 10_000, 0.0),
        (0.1, 0.5, 0.0, 0.0),
    ],
)
def test_expected_loss_boundary_values(pd_val, lgd, ead, expected):
    assert expected_loss(pd_val, lgd, ead) == expected


@pytest.mark.parametrize(
    "bad_pd",
    [float("nan"), float("inf"), float("-inf"), -0.01, 1.01],
)
def test_validate_pd_rejects_invalid(bad_pd):
    with pytest.raises(PDValidationError):
        validate_pd(bad_pd)


@pytest.mark.parametrize(
    "bad_rr",
    [float("nan"), float("inf"), -0.1, 1.5],
)
def test_validate_recovery_rate_rejects_invalid(bad_rr):
    with pytest.raises(LGDValidationError):
        validate_recovery_rate(bad_rr)


@pytest.mark.parametrize(
    "bad_lgd",
    [float("nan"), float("inf"), -0.01, 1.01],
)
def test_validate_lgd_rejects_invalid(bad_lgd):
    with pytest.raises(LGDValidationError):
        validate_lgd(bad_lgd)


@pytest.mark.parametrize(
    "bad_ccf",
    [float("nan"), float("inf"), -0.01, 1.01],
)
def test_validate_ccf_rejects_invalid(bad_ccf):
    with pytest.raises(EADValidationError):
        validate_ccf(bad_ccf)


@pytest.mark.parametrize(
    "balance",
    [-1.0, float("nan"), float("inf")],
)
def test_calculate_ead_rejects_invalid_balance(balance):
    with pytest.raises(EADValidationError):
        calculate_ead(balance)


def test_validate_ead_rejects_negative_and_non_finite():
    with pytest.raises(EADValidationError):
        validate_ead(-1.0)
    with pytest.raises(EADValidationError):
        validate_ead(float("nan"))


@pytest.mark.parametrize(
    "pd_v,lgd,ead",
    [
        (float("nan"), 0.5, 1000),
        (0.1, float("inf"), 1000),
        (0.1, 0.5, float("inf")),
    ],
)
def test_expected_loss_non_finite_inputs(pd_v, lgd, ead):
    with pytest.raises((PDValidationError, LGDValidationError, EADValidationError)):
        expected_loss(pd_v, lgd, ead)


def test_portfolio_empty_returns_zero():
    assert portfolio_expected_loss([], [], []) == 0.0


def test_portfolio_mismatched_lengths():
    with pytest.raises(ExpectedLossValidationError):
        portfolio_expected_loss([0.1], [0.5], [1000, 2000])


def test_average_el_empty_portfolio():
    with pytest.raises(ExpectedLossValidationError):
        average_expected_loss([], [], [])


def test_el_aggregation_by_industry_and_country():
    df = pd.DataFrame(
        {
            "pd": [0.1, 0.2, 0.1],
            "lgd": [0.5, 0.5, 0.5],
            "ead": [1000, 1000, 2000],
            "industry": ["A", "B", "A"],
            "country": ["US", "UK", "US"],
        }
    )
    by_ind = expected_loss_by_industry(df)
    assert by_ind["A"] == pytest.approx(50 + 100)
    assert by_ind["B"] == pytest.approx(100)
    by_country = expected_loss_by_country(df)
    assert by_country["US"] == pytest.approx(150)
    assert by_country["UK"] == pytest.approx(100)


def test_stress_custom_pd_column():
    df = pd.DataFrame(
        {
            "pd": [0.01, 0.01],
            "model_pd": [0.10, 0.20],
            "lgd": [0.5, 0.5],
            "ead": [1000.0, 1000.0],
            "industry": ["A", "B"],
            "country": ["US", "UK"],
        }
    )
    res_default = run_stress_test(df, scenarios=[baseline_scenario()], pd_col="pd")
    res_model = run_stress_test(df, scenarios=[baseline_scenario()], pd_col="model_pd")
    assert res_default["baseline_portfolio_el"] == pytest.approx(10.0)
    assert res_model["baseline_portfolio_el"] == pytest.approx(150.0)
    assert res_model["pd_column"] == "model_pd"


def test_stress_baseline_scenario_unchanged_el():
    df = pd.DataFrame(
        {
            "pd": [0.05, 0.10],
            "lgd": [0.4, 0.4],
            "ead": [5000.0, 8000.0],
            "industry": ["A", "B"],
            "country": ["US", "UK"],
        }
    )
    res = run_stress_test(df, scenarios=[baseline_scenario()])
    baseline_el = res["baseline_portfolio_el"]
    scenario_el = res["scenarios"]["baseline"]["total_expected_loss"]
    assert scenario_el == pytest.approx(baseline_el)
    assert res["scenarios"]["baseline"]["el_change"] == pytest.approx(0.0)


def test_stress_pd_bounds_and_monotonic_el():
    pds = np.array([0.0001, 0.5, 0.9999])
    stressed = stress_pd(pds, adverse_scenario())
    assert np.all(stressed >= 0) and np.all(stressed <= 1)
    assert np.all(np.isfinite(stressed))

    lgd, ead = 0.45, 10_000.0
    el_base = sum(expected_loss(p, lgd, ead) for p in pds)
    el_stressed = sum(expected_loss(p, lgd, ead) for p in stressed)
    assert el_stressed >= el_base