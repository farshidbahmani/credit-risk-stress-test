import pytest

from creditiq.risk_engine.lgd import LGDValidationError, calculate_lgd_from_recovery


def test_lgd_fraction_mode():
    # recovery 40%, no cost -> LGD 60%
    assert calculate_lgd_from_recovery(0.4) == pytest.approx(0.6)


def test_lgd_with_recovery_cost_fraction():
    assert calculate_lgd_from_recovery(0.5, recovery_cost=0.05) == pytest.approx(0.55)


def test_lgd_with_absolute_cost():
    lgd = calculate_lgd_from_recovery(0.5, recovery_cost=10_000, exposure_at_default=100_000)
    # net recovery 50k - 10k = 40k -> LGD 0.6
    assert lgd == pytest.approx(0.6)


def test_lgd_invalid_recovery():
    with pytest.raises(LGDValidationError):
        calculate_lgd_from_recovery(1.5)