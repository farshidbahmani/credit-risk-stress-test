"""Loss Given Default (LGD) calculations and validation."""

from __future__ import annotations

import numpy as np

from creditiq.config import LGD_MAX, LGD_MIN, RECOVERY_RATE_MAX, RECOVERY_RATE_MIN


class LGDValidationError(ValueError):
    """Raised when LGD or recovery inputs are invalid."""


def validate_recovery_rate(recovery_rate: float) -> float:
    """Validate recovery rate in [0, 1]."""
    if not np.isfinite(recovery_rate):
        raise LGDValidationError(f"Recovery rate must be finite; got {recovery_rate!r}")
    if recovery_rate < RECOVERY_RATE_MIN or recovery_rate > RECOVERY_RATE_MAX:
        raise LGDValidationError(
            f"Recovery rate must be in [{RECOVERY_RATE_MIN}, {RECOVERY_RATE_MAX}]; "
            f"got {recovery_rate}"
        )
    return float(recovery_rate)


def validate_lgd(lgd: float) -> float:
    """Validate LGD in [0, 1]."""
    if not np.isfinite(lgd):
        raise LGDValidationError(f"LGD must be finite; got {lgd!r}")
    if lgd < LGD_MIN or lgd > LGD_MAX:
        raise LGDValidationError(f"LGD must be in [{LGD_MIN}, {LGD_MAX}]; got {lgd}")
    return float(lgd)


def calculate_lgd_from_recovery(
    recovery_rate: float,
    recovery_cost: float = 0.0,
    *,
    exposure_at_default: float | None = None,
) -> float:
    """
    Compute LGD from recovery assumptions.

    Without exposure context, recovery_cost is interpreted as a fraction of
    exposure (0–1) subtracted from the recovery rate:

        LGD = 1 - recovery_rate + recovery_cost_fraction

    When ``exposure_at_default`` is provided, ``recovery_cost`` is an absolute
    currency amount capped at exposure:

        effective_recovery = min(recovery_rate * EAD, EAD - recovery_cost)
        LGD = 1 - effective_recovery / EAD

    Parameters
    ----------
    recovery_rate : float
        Fraction of EAD recovered in default (gross of costs), in [0, 1].
    recovery_cost : float
        Either a fraction of EAD (default) or absolute cost when EAD is given.
    exposure_at_default : float | None
        EAD for absolute recovery cost mode.

    Returns
    -------
    float
        LGD in [0, 1].
    """
    validate_recovery_rate(recovery_rate)
    if not np.isfinite(recovery_cost):
        raise LGDValidationError(f"recovery_cost must be finite; got {recovery_cost!r}")
    if recovery_cost < 0:
        raise LGDValidationError(f"recovery_cost must be non-negative; got {recovery_cost}")

    if exposure_at_default is not None:
        if exposure_at_default <= 0:
            raise LGDValidationError("exposure_at_default must be positive when provided")
        gross_recovery = recovery_rate * exposure_at_default
        net_recovery = max(0.0, gross_recovery - recovery_cost)
        net_recovery = min(net_recovery, exposure_at_default)
        lgd = 1.0 - (net_recovery / exposure_at_default)
    else:
        if recovery_cost > 1.0:
            raise LGDValidationError(
                "recovery_cost as fraction must be in [0, 1] when EAD is not provided"
            )
        lgd = 1.0 - recovery_rate + recovery_cost

    return validate_lgd(min(max(lgd, LGD_MIN), LGD_MAX))