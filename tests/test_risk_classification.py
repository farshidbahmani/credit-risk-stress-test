from creditiq.risk_engine.risk_classification import RiskCategory, assign_risk_category


def test_risk_buckets():
    assert assign_risk_category(0.01) == RiskCategory.LOW
    assert assign_risk_category(0.03) == RiskCategory.MEDIUM
    assert assign_risk_category(0.07) == RiskCategory.HIGH
    assert assign_risk_category(0.15) == RiskCategory.VERY_HIGH