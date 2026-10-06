"""Local provider: direct HTTP to Ollama's /api/chat (spec Section 11)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .base import LLMUnavailableError, RawCompletion

log = logging.getLogger("recruitbot.llm.ollama")
SERVER_ERROR_RETRIES = 1  # one retry after an Ollama 5xx (runner crash); see complete()
RETRY_WAIT_S = 2.0


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str, model: str, seed: int, num_ctx: int, timeout_s: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.seed = seed
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s
        self._digest: str | None = None

    def _options(self, temperature: float) -> dict[str, Any]:
        return {"temperature": temperature, "seed": self.seed, "num_ctx": self.num_ctx}

    def complete(self, prompt: str, temperature: float) -> RawCompletion:
        options = self._options(temperature)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        }
        retries = 0
        while True:
            try:
                resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                body = resp.json()
                break
            except httpx.HTTPStatusError as exc:
                # A 5xx means Ollama's model runner failed (observed: the runner crashing while the model loads,
                # exit status 0xc0000409); Ollama restarts it on the next request, so retry once. Same seed and
                # temperature, so the retried call is equivalent. 4xx errors are never retried.
                if exc.response.status_code >= 500 and retries < SERVER_ERROR_RETRIES:
                    retries += 1
                    log.warning("ollama returned HTTP %d; retrying once", exc.response.status_code)
                    time.sleep(RETRY_WAIT_S)
                    continue
                raise LLMUnavailableError(f"ollama /api/chat failed: {type(exc).__name__}: {exc}") from exc
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMUnavailableError(f"ollama /api/chat failed: {type(exc).__name__}: {exc}") from exc
        try:
            text = body["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMUnavailableError(f"ollama returned an unexpected body: keys={list(body)}") from exc
        return RawCompletion(
            text=text,
            model=self.model,
            params={"options": options, "endpoint": "/api/chat"},
            metadata={"digest": self.model_digest(), "eval_count": body.get("eval_count"),
                      "prompt_eval_count": body.get("prompt_eval_count"), "server_error_retries": retries},
        )

    def model_digest(self) -> str | None:
        """Digest of the pulled model (same value `ollama show`/`ollama list` report)."""
        if self._digest is None:
            try:
                tags = httpx.get(f"{self.base_url}/api/tags", timeout=10).json()
            except (httpx.HTTPError, ValueError):
                return None
            for m in tags.get("models", []):
                if self.model in (m.get("name"), m.get("model")):
                    self._digest = m.get("digest")
        return self._digest

    def health(self) -> dict[str, Any]:
        try:
            version = httpx.get(f"{self.base_url}/api/version", timeout=5).json().get("version")
        except (httpx.HTTPError, ValueError) as exc:
            return {"reachable": False, "detail": f"{type(exc).__name__}"}
        digest = self.model_digest()
        return {"reachable": True, "version": version, "model": self.model,
                "model_pulled": digest is not None, "digest": digest}

    def identity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "digest": self.model_digest(),
                "base_url": self.base_url}
