from __future__ import annotations

import os

from openai import OpenAI

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class OpenAIProvider(BaseLLMProvider):
    name = "openai"

    def __init__(self, *, model: str | None = None, timeout: float = 120.0) -> None:
        model = model or os.getenv("AI_MODEL", "gpt-4o-mini")
        super().__init__(model=model, timeout=timeout)
        self._client: OpenAI | None = None

    def is_configured(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def _client_or_raise(self) -> OpenAI:
        if not self.is_configured():
            raise RuntimeError("OpenAI API key is not configured")
        if self._client is None:
            self._client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                timeout=self.timeout,
            )
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        resp = self._client_or_raise().chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        return LLMResponse(content=content, provider=self.name, model=self.model)