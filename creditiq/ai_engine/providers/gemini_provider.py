from __future__ import annotations

import os

import google.generativeai as genai

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self, *, model: str | None = None, timeout: float = 120.0) -> None:
        model = model or os.getenv("AI_MODEL", "gemini-1.5-flash")
        super().__init__(model=model, timeout=timeout)
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

    def is_configured(self) -> bool:
        return bool(os.getenv("GOOGLE_API_KEY"))

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        model = genai.GenerativeModel(self.model, system_instruction=system_prompt)
        resp = model.generate_content(user_prompt)
        content = resp.text or ""
        return LLMResponse(content=content, provider=self.name, model=self.model)