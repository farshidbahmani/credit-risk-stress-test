from __future__ import annotations

import os

from openai import OpenAI

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class DeepSeekProvider(BaseLLMProvider):
    name = "deepseek"

    def __init__(self, *, model: str | None = None, timeout: float = 120.0) -> None:
        model = model or os.getenv("AI_MODEL", "deepseek-chat")
        super().__init__(model=model, timeout=timeout)
        self._client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            timeout=timeout,
        )

    def is_configured(self) -> bool:
        return bool(os.getenv("DEEPSEEK_API_KEY"))

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        return LLMResponse(content=content, provider=self.name, model=self.model)