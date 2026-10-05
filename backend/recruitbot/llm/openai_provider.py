"""Optional cloud provider (spec Section 11). Constructed only by factory.build_provider when
OPENAI_API_KEY is set AND the request/session has allow_cloud=true."""

from __future__ import annotations

from typing import Any

from .base import LLMUnavailableError, RawCompletion


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, seed: int, timeout_s: float):
        from openai import OpenAI  # imported lazily: never loaded in local-only runs

        self.model = model
        self.seed = seed
        self._client = OpenAI(api_key=api_key, timeout=timeout_s)
        self._last_fingerprint: str | None = None

    def complete(self, prompt: str, temperature: float) -> RawCompletion:
        from openai import OpenAIError

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                seed=self.seed,
            )
        except OpenAIError as exc:
            raise LLMUnavailableError(f"openai call failed: {type(exc).__name__}") from exc
        self._last_fingerprint = resp.system_fingerprint
        return RawCompletion(
            text=resp.choices[0].message.content or "",
            model=resp.model,
            params={"temperature": temperature, "seed": self.seed},
            metadata={"system_fingerprint": resp.system_fingerprint},
        )

    def identity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "system_fingerprint": self._last_fingerprint}
