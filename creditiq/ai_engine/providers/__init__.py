"""LLM provider registry with lazy imports."""

from __future__ import annotations

from importlib import import_module
from typing import Dict, Type

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse

_PROVIDER_MODULES: Dict[str, tuple[str, str]] = {
    "openai": ("creditiq.ai_engine.providers.openai_provider", "OpenAIProvider"),
    "anthropic": ("creditiq.ai_engine.providers.anthropic_provider", "AnthropicProvider"),
    "gemini": ("creditiq.ai_engine.providers.gemini_provider", "GeminiProvider"),
    "nvidia": ("creditiq.ai_engine.providers.nvidia_provider", "NvidiaNimProvider"),
    "deepseek": ("creditiq.ai_engine.providers.deepseek_provider", "DeepSeekProvider"),
    "ollama": ("creditiq.ai_engine.providers.ollama_provider", "OllamaProvider"),
}


def get_provider_class(name: str) -> Type[BaseLLMProvider]:
    key = name.lower().strip()
    if key not in _PROVIDER_MODULES:
        raise KeyError(name)
    mod_name, cls_name = _PROVIDER_MODULES[key]
    mod = import_module(mod_name)
    return getattr(mod, cls_name)


PROVIDER_REGISTRY = _PROVIDER_MODULES  # names only; use get_provider_class()

__all__ = ["BaseLLMProvider", "LLMResponse", "get_provider_class", "PROVIDER_REGISTRY"]