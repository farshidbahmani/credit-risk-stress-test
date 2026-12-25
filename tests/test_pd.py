import numpy as np
import pytest

from creditiq.risk_engine.pd import (
    PDSource,
    PDValidationError,
    validate_pd,
    validate_pd_array,
    wrap_model_scores_as_pd,
)


def test_validate_pd_accepts_bounds():
    assert validate_pd(0.0) == 0.0
    assert validate_pd(1.0) == 1.0
    assert validate_pd(0.05, source=PDSource.MODEL_CALIBRATED) == 0.05


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_validate_pd_rejects_invalid(bad):
    with pytest.raises(PDValidationError):
        validate_pd(bad)


def test_validate_pd_array():
    arr = validate_pd_array([0.1, 0.2, 0.3])
    assert np.allclose(arr, [0.1, 0.2, 0.3])


def test_wrap_model_scores():
    scores, source = wrap_model_scores_as_pd([0.12, 0.88], calibrated=False)
    assert source == PDSource.MODEL_SCORE
    assert len(scores) == 2