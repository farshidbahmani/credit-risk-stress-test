from creditiq.risk_engine.ead import calculate_ead


def test_ead_outstanding_only():
    assert calculate_ead(100_000) == 100_000


def test_ead_with_ccf():
    # 80k drawn + 0.75 * 20k undrawn = 95k
    assert calculate_ead(80_000, 20_000, 0.75) == 95_000