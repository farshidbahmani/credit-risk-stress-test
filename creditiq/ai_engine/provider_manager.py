"""Select and instantiate LLM providers from configuration."""

from __future__ import annotations

import os
from typing import Optional

from creditiq.ai_engine.providers import PROVIDER_REGISTRY, BaseLLMProvider, get_provider_class


class ProviderConfigurationError(RuntimeError):
    pass


def get_provider(
    name: Optional[str] = None,
    *,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
) -> BaseLLMProvider:
    provider_name = (name or os.getenv("AI_PROVIDER", "openai")).lower().strip()
    if provider_name not in PROVIDER_REGISTRY:
        raise ProviderConfigurationError(
            f"Unknown provider {provider_name!r}. Options: {list(PROVIDER_REGISTRY)}"
        )
    cls = get_provider_class(provider_name)
    t = float(timeout or os.getenv("AI_REQUEST_TIMEOUT", "120"))
    m = model or os.getenv("AI_MODEL") or None
    provider = cls(model=m, timeout=t) if m else cls(timeout=t)
    if not provider.is_configured():
        raise ProviderConfigurationError(
            f"Provider {provider_name!r} is not configured (missing API key or env)."
        )
    return provider