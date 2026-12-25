"""Abstract LLM provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    raw: Optional[Dict[str, Any]] = None


class BaseLLMProvider(ABC):
    """Common contract for all generative AI backends."""

    name: str

    def __init__(self, *, model: str, timeout: float = 120.0) -> None:
        self.model = model
        self.timeout = timeout

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Run a chat-style completion."""

    def is_configured(self) -> bool:
        """True if required credentials / endpoints are present."""
        return True