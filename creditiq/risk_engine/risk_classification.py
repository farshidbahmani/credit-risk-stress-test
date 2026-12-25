"""PD-based risk categorization."""

from __future__ import annotations

from enum import Enum
from typing import Iterable, List, Union

import numpy as np

from creditiq.risk_engine.pd import validate_pd


class RiskCategory(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


# PD upper bounds (exclusive of next tier) for categorization
_PD_THRESHOLDS: tuple[tuple[float, RiskCategory], ...] = (
    (0.02, RiskCategory.LOW),
    (0.05, RiskCategory.MEDIUM),
    (0.10, RiskCategory.HIGH),
    (1.01, RiskCategory.VERY_HIGH),
)


def assign_risk_category(pd_value: float) -> RiskCategory:
    """Map validated PD to a risk bucket."""
    pd_v = validate_pd(pd_value)
    for bound, category in _PD_THRESHOLDS:
        if pd_v < bound:
            return category
    return RiskCategory.VERY_HIGH


def assign_risk_categories(
    pd_values: Union[Iterable[float], np.ndarray],
) -> List[RiskCategory]:
    """Assign categories for many PDs."""
    arr = np.asarray(list(pd_values) if not isinstance(pd_values, np.ndarray) else pd_values)
    return [assign_risk_category(float(x)) for x in arr]