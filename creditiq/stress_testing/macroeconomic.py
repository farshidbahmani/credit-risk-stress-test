"""Macroeconomic factors and illustrative sensitivity coefficients.

These relationships are simplified teaching examples — NOT regulatory or
bank-calibrated models. Coefficients map macro shocks to log-odds PD adjustments.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class MacroFactors(BaseModel):
    """Macro scenario inputs (illustrative units)."""

    unemployment_rate: float = Field(..., ge=0, le=0.5, description="Unemployment (e.g. 0.05 = 5%)")
    gdp_growth: float = Field(..., ge=-0.2, le=0.15, description="Annual GDP growth rate")
    policy_rate: float = Field(..., ge=-0.01, le=0.3, description="Policy / benchmark rate")
    house_price_growth: float = Field(
        default=0.0,
        ge=-0.5,
        le=0.5,
        description="Optional collateral / HPI growth",
    )

    @field_validator("unemployment_rate", "gdp_growth", "policy_rate", "house_price_growth")
    @classmethod
    def finite(cls, v: float) -> float:
        if v != v:  # NaN
            raise ValueError("Macro factor must be finite")
        return float(v)


class MacroSensitivity(BaseModel):
    """
    Log-odds PD sensitivity per unit of macro deviation from baseline.

    delta_log_odds = beta_u * d_unemployment - beta_g * d_gdp + beta_r * d_rate - beta_h * d_hpi
    """

    beta_unemployment: float = 8.0
    beta_gdp_growth: float = 6.0
    beta_policy_rate: float = 3.0
    beta_house_price: float = 2.0

    def log_odds_shift(
        self,
        baseline: MacroFactors,
        stressed: MacroFactors,
    ) -> float:
        du = stressed.unemployment_rate - baseline.unemployment_rate
        dg = stressed.gdp_growth - baseline.gdp_growth
        dr = stressed.policy_rate - baseline.policy_rate
        dh = stressed.house_price_growth - baseline.house_price_growth
        return (
            self.beta_unemployment * du
            - self.beta_gdp_growth * dg
            + self.beta_policy_rate * dr
            - self.beta_house_price * dh
        )