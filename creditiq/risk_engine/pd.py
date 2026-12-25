"""Probability of Default (PD) validation and score handling."""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Union

import numpy as np

from creditiq.config import PD_MAX, PD_MIN


class PDSource(str, Enum):
    """Origin of a PD value — affects interpretation, not the numeric range."""

    EXTERNAL = "external"
    """PD supplied by user or third party (calibrated probability)."""
    MODEL_CALIBRATED = "model_calibrated"
    """Calibrated probability from an internal model."""
    MODEL_SCORE = "model_score"
    """Raw or uncalibrated model output (still constrained to [0, 1] when used as PD)."""


class PDValidationError(ValueError):
    """Raised when PD values are outside acceptable bounds or non-finite."""


def validate_pd(
    pd_value: float,
    *,
    source: PDSource = PDSource.EXTERNAL,
) -> float:
    """
    Validate a single PD in [0, 1].

    Parameters
    ----------
    pd_value : float
        Probability of default.
    source : PDSource
        Metadata describing provenance (logged in strict workflows; no range change).

    Returns
    -------
    float
        Validated PD.

    Raises
    ------
    PDValidationError
        If value is non-finite or outside [PD_MIN, PD_MAX].
    """
    if not np.isfinite(pd_value):
        raise PDValidationError(f"PD must be finite; got {pd_value!r}")
    if pd_value < PD_MIN or pd_value > PD_MAX:
        raise PDValidationError(
            f"PD must be in [{PD_MIN}, {PD_MAX}]; got {pd_value} (source={source.value})"
        )
    return float(pd_value)


def validate_pd_array(
    values: Union[Iterable[float], np.ndarray],
    *,
    source: PDSource = PDSource.EXTERNAL,
) -> np.ndarray:
    """Validate an array of PDs; returns float ndarray."""
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    if arr.ndim != 1:
        raise PDValidationError(f"PD array must be 1-dimensional; got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise PDValidationError("PD array contains non-finite values")
    if np.any(arr < PD_MIN) or np.any(arr > PD_MAX):
        raise PDValidationError(
            f"All PD values must be in [{PD_MIN}, {PD_MAX}] (source={source.value})"
        )
    return arr


def wrap_model_scores_as_pd(
    scores: Union[Iterable[float], np.ndarray],
    *,
    calibrated: bool = True,
) -> tuple[np.ndarray, PDSource]:
    """
    Accept model outputs intended for use as PD in risk formulas.

    Distinguishes calibrated probabilities from raw scores. Both must still
    lie in [0, 1] when passed to the risk engine; uncalibrated scores outside
    this range must be calibrated before use.

    Parameters
    ----------
    scores : array-like
        Model outputs.
    calibrated : bool
        If True, treat as calibrated PD; else as model score (same validation).

    Returns
    -------
    tuple[np.ndarray, PDSource]
        Validated array and source enum.
    """
    source = PDSource.MODEL_CALIBRATED if calibrated else PDSource.MODEL_SCORE
    validated = validate_pd_array(scores, source=source)
    return validated, source