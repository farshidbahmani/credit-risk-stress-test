"""Exposure at Default (EAD) calculations."""

from __future__ import annotations

import numpy as np

from creditiq.config import CCF_MAX, CCF_MIN


class EADValidationError(ValueError):
    """Raised when EAD inputs are invalid."""


def validate_ccf(ccf: float) -> float:
    """Validate credit conversion factor in [0, 1]."""
    if not np.isfinite(ccf):
        raise EADValidationError(f"CCF must be finite; got {ccf!r}")
    if ccf < CCF_MIN or ccf > CCF_MAX:
        raise EADValidationError(f"CCF must be in [{CCF_MIN}, {CCF_MAX}]; got {ccf}")
    return float(ccf)


def validate_ead(ead: float) -> float:
    """Validate a non-negative, finite EAD amount."""
    if not np.isfinite(ead):
        raise EADValidationError(f"EAD must be finite; got {ead!r}")
    if ead < 0:
        raise EADValidationError(f"EAD must be non-negative; got {ead}")
    return float(ead)


def calculate_ead(
    outstanding_balance: float,
    undrawn_commitment: float = 0.0,
    credit_conversion_factor: float = 0.0,
) -> float:
    """
    Compute Exposure at Default.

    EAD = outstanding_balance + CCF × undrawn_commitment

    Parameters
    ----------
    outstanding_balance : float
        Drawn balance at default.
    undrawn_commitment : float
        Undrawn portion of a credit facility.
    credit_conversion_factor : float
        CCF applied to undrawn amount (e.g. 0.75 for revolving credit).

    Returns
    -------
    float
        Non-negative EAD.
    """
    for name, value in (
        ("outstanding_balance", outstanding_balance),
        ("undrawn_commitment", undrawn_commitment),
    ):
        if not np.isfinite(value):
            raise EADValidationError(f"{name} must be finite; got {value!r}")
        if value < 0:
            raise EADValidationError(f"{name} must be non-negative; got {value}")

    validate_ccf(credit_conversion_factor)
    ead = outstanding_balance + credit_conversion_factor * undrawn_commitment
    return validate_ead(ead)