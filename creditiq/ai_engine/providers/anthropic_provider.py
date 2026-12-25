from __future__ import annotations

import os

import anthropic

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"

    def __init__(self, *, model: str | None = None, timeout: float = 120.0) -> None:
        model = model or os.getenv("AI_MODEL", "claude-3-5-haiku-20241022")
        super().__init__(model=model, timeout=timeout)
        self._client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            timeout=timeout,
        )

    def is_configured(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0.2,
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(content=text, provider=self.name, model=self.model)