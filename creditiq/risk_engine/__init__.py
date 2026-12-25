"""Fundamental credit risk calculations: PD, LGD, EAD, EL, portfolio metrics."""

from creditiq.risk_engine.ead import calculate_ead, validate_ccf, validate_ead
from creditiq.risk_engine.expected_loss import (
    ExpectedLossValidationError,
    average_expected_loss,
    expected_loss,
    expected_loss_by_country,
    expected_loss_by_industry,
    expected_loss_by_risk_category,
    portfolio_expected_loss,
)
from creditiq.risk_engine.lgd import calculate_lgd_from_recovery, validate_lgd
from creditiq.risk_engine.pd import (
    PDSource,
    validate_pd,
    validate_pd_array,
    wrap_model_scores_as_pd,
)
from creditiq.risk_engine.portfolio import (
    PortfolioLoan,
    analyze_portfolio,
    loans_from_dataframe,
)
from creditiq.risk_engine.risk_classification import (
    RiskCategory,
    assign_risk_category,
    assign_risk_categories,
)

__all__ = [
    "PDSource",
    "validate_pd",
    "validate_pd_array",
    "wrap_model_scores_as_pd",
    "calculate_lgd_from_recovery",
    "validate_lgd",
    "calculate_ead",
    "validate_ccf",
    "expected_loss",
    "portfolio_expected_loss",
    "average_expected_loss",
    "expected_loss_by_industry",
    "expected_loss_by_country",
    "expected_loss_by_risk_category",
    "PortfolioLoan",
    "analyze_portfolio",
    "loans_from_dataframe",
    "RiskCategory",
    "assign_risk_category",
    "assign_risk_categories",
]