import pytest

from creditiq.ai_engine.analyst import CreditRiskAnalyst, build_analysis_payload
from creditiq.ai_engine.provider_manager import ProviderConfigurationError, get_provider
from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class _FakeProvider(BaseLLMProvider):
    name = "fake"

    def __init__(self, **kwargs) -> None:
        super().__init__(model="fake-model", timeout=5)

    def is_configured(self) -> bool:
        return True

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(content="ok", provider="fake", model="fake-model")


def test_build_payload():
    p = build_analysis_payload(portfolio_summary={"total_loans": 1})
    assert p["portfolio_summary"]["total_loans"] == 1


def test_analyst_uses_injected_provider():
    analyst = CreditRiskAnalyst(provider=_FakeProvider())
    resp = analyst.generate_report({"portfolio_summary": {"total_expected_loss": 100}})
    assert resp.content == "ok"


def test_get_provider_unknown_name():
    with pytest.raises(ProviderConfigurationError):
        get_provider("not-a-real-provider")


def test_get_provider_missing_key(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderConfigurationError):
        get_provider("openai")