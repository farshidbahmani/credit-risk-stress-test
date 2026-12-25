"""Exposure at Default (EAD) calculations."""

from __future__ import annotations

from creditiq.config import CCF_MAX, CCF_MIN


class EADValidationError(ValueError):
    """Raised when EAD inputs are invalid."""


def validate_ccf(ccf: float) -> float:
    """Validate credit conversion factor in [0, 1]."""
    if ccf < CCF_MIN or ccf > CCF_MAX:
        raise EADValidationError(f"CCF must be in [{CCF_MIN}, {CCF_MAX}]; got {ccf}")
    return float(ccf)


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
    if outstanding_balance < 0:
        raise EADValidationError(
            f"outstanding_balance must be non-negative; got {outstanding_balance}"
        )
    if undrawn_commitment < 0:
        raise EADValidationError(
            f"undrawn_commitment must be non-negative; got {undrawn_commitment}"
        )
    validate_ccf(credit_conversion_factor)
    ead = outstanding_balance + credit_conversion_factor * undrawn_commitment
    if ead < 0:
        raise EADValidationError(f"Computed EAD is negative: {ead}")
    return float(ead)