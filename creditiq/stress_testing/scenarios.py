"""Predefined and custom stress scenarios."""

from __future__ import annotations

from typing import Dict

from pydantic import BaseModel

from creditiq.stress_testing.macroeconomic import MacroFactors


class StressScenario(BaseModel):
    name: str
    description: str
    macro: MacroFactors


BASELINE_MACRO = MacroFactors(
    unemployment_rate=0.05,
    gdp_growth=0.025,
    policy_rate=0.03,
    house_price_growth=0.03,
)


def baseline_scenario() -> StressScenario:
    return StressScenario(
        name="baseline",
        description="Stable growth, moderate unemployment, neutral rates.",
        macro=BASELINE_MACRO.model_copy(),
    )


def adverse_scenario() -> StressScenario:
    return StressScenario(
        name="adverse",
        description="Rising unemployment, weaker GDP, higher rates, softer collateral.",
        macro=MacroFactors(
            unemployment_rate=0.08,
            gdp_growth=-0.01,
            policy_rate=0.055,
            house_price_growth=-0.05,
        ),
    )


def severe_scenario() -> StressScenario:
    return StressScenario(
        name="severe",
        description="Sharp contraction, high unemployment, tight financial conditions.",
        macro=MacroFactors(
            unemployment_rate=0.12,
            gdp_growth=-0.05,
            policy_rate=0.07,
            house_price_growth=-0.15,
        ),
    )


PREDEFINED: Dict[str, StressScenario] = {
    "baseline": baseline_scenario(),
    "adverse": adverse_scenario(),
    "severe": severe_scenario(),
}


def custom_scenario(
    name: str,
    description: str,
    macro: MacroFactors,
) -> StressScenario:
    return StressScenario(name=name, description=description, macro=macro)


def get_scenario(name: str) -> StressScenario:
    key = name.lower().strip()
    if key not in PREDEFINED:
        raise KeyError(f"Unknown scenario {name!r}. Choose from: {list(PREDEFINED)}")
    return PREDEFINED[key]