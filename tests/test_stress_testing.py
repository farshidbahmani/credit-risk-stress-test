import numpy as np

from creditiq.ml_engine.data_loader import generate_synthetic_credit_dataset
from creditiq.stress_testing.macroeconomic import MacroFactors, MacroSensitivity
from creditiq.stress_testing.scenarios import adverse_scenario, baseline_scenario, severe_scenario
from creditiq.stress_testing.stress_engine import run_stress_test, stress_pd


def test_log_odds_stress_increases_pd_under_adverse():
    pds = np.array([0.05, 0.10])
    stressed = stress_pd(pds, adverse_scenario(), baseline_macro=baseline_scenario().macro)
    assert (stressed >= pds).all()
    severe = stress_pd(pds, severe_scenario(), baseline_macro=baseline_scenario().macro)
    assert (severe >= stressed).all()


def test_run_stress_test_el_ordering():
    df = generate_synthetic_credit_dataset(n_observations=300, random_seed=2)
    res = run_stress_test(df, scenarios=[baseline_scenario(), severe_scenario()])
    base_el = res["scenarios"]["baseline"]["total_expected_loss"]
    sev_el = res["scenarios"]["severe"]["total_expected_loss"]
    assert sev_el > base_el


def test_custom_macro_sensitivity():
    sens = MacroSensitivity(beta_unemployment=10.0)
    b = MacroFactors(unemployment_rate=0.05, gdp_growth=0.02, policy_rate=0.03)
    s = MacroFactors(unemployment_rate=0.10, gdp_growth=0.02, policy_rate=0.03)
    assert sens.log_odds_shift(b, s) > 0