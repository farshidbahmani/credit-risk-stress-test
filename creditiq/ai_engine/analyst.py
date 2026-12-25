"""Credit risk analyst powered by configurable LLM providers."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from creditiq.ai_engine.provider_manager import get_provider
from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse

SYSTEM_PROMPT = """You are a senior credit risk analyst assistant for CreditIQ.

Rules (mandatory):
1. Never invent, estimate, or round financial numbers that are not explicitly provided.
2. Only explain and interpret the structured JSON data supplied by the user.
3. If a figure is missing, say it is not provided — do not fill gaps.
4. Distinguish model outputs from regulatory or official metrics when noted.
5. Use clear, professional language suitable for risk committees.
"""


def build_analysis_payload(
    *,
    portfolio_summary: Dict[str, Any] | None = None,
    model_metrics: Dict[str, Any] | None = None,
    shap_summary: Dict[str, Any] | None = None,
    stress_results: Dict[str, Any] | None = None,
    user_question: str | None = None,
) -> Dict[str, Any]:
    return {
        "portfolio_summary": portfolio_summary,
        "model_metrics": model_metrics,
        "shap_summary": shap_summary,
        "stress_results": stress_results,
        "user_question": user_question,
    }


class CreditRiskAnalyst:
    def __init__(self, provider: Optional[BaseLLMProvider] = None) -> None:
        self._provider = provider

    @property
    def provider(self) -> BaseLLMProvider:
        if self._provider is None:
            self._provider = get_provider()
        return self._provider

    def generate_report(
        self,
        payload: Dict[str, Any],
        *,
        report_type: str = "executive_summary",
    ) -> LLMResponse:
        user_prompt = (
            f"Report type: {report_type}\n\n"
            "Verified engine outputs (JSON):\n"
            f"{json.dumps(payload, indent=2)}\n\n"
            "Write a concise credit risk report referencing ONLY these numbers."
        )
        return self.provider.complete(SYSTEM_PROMPT, user_prompt)

    def answer_question(self, payload: Dict[str, Any], question: str) -> LLMResponse:
        payload = {**payload, "user_question": question}
        user_prompt = (
            "Answer the user's question using ONLY the JSON data below.\n\n"
            f"Question: {question}\n\n"
            f"Data:\n{json.dumps(payload, indent=2)}"
        )
        return self.provider.complete(SYSTEM_PROMPT, user_prompt)