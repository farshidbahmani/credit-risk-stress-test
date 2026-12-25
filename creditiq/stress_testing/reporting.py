"""Human-readable stress test comparisons."""

from __future__ import annotations

from typing import Any, Dict, List


def format_stress_comparison(results: Dict[str, Any]) -> str:
    lines: List[str] = [
        "=== CreditIQ Stress Test Comparison ===",
        results.get("methodology_note", ""),
        f"Baseline portfolio EL: {results['baseline_portfolio_el']:,.2f}",
        "",
    ]
    for name, sc in results.get("scenarios", {}).items():
        lines.append(f"Scenario: {name}")
        lines.append(f"  {sc['description']}")
        lines.append(f"  Stressed EL: {sc['total_expected_loss']:,.2f}")
        lines.append(
            f"  ΔEL: {sc['el_change']:,.2f} ({sc['el_change_pct']:.1%} vs baseline portfolio)"
        )
        lines.append(f"  Avg stressed PD: {sc['average_pd']:.4f}")
        lines.append(f"  Risk distribution: {sc['risk_distribution']}")
        lines.append("")
    return "\n".join(lines)