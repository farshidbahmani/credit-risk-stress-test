from __future__ import annotations

import os

import httpx

from creditiq.ai_engine.providers.base import BaseLLMProvider, LLMResponse


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self, *, model: str | None = None, timeout: float = 120.0) -> None:
        model = model or os.getenv("AI_MODEL", "llama3.2")
        super().__init__(model=model, timeout=timeout)
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

    def is_configured(self) -> bool:
        return True

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data.get("message", {}).get("content", "")
        return LLMResponse(content=content, provider=self.name, model=self.model)