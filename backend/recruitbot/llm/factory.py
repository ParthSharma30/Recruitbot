"""Provider selection. Local (Ollama) is the default; the cloud is used only on explicit opt-in (spec 1.9, 11, 14)."""

from __future__ import annotations

import os

from ..config import AppConfig
from .base import CloudNotPermittedError, LLMProvider
from .ollama import OllamaProvider


def cloud_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def build_provider(cfg: AppConfig, allow_cloud: bool) -> LLMProvider:
    if allow_cloud:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise CloudNotPermittedError("allow_cloud=true but OPENAI_API_KEY is not set")
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(key, cfg.llm.openai_model, cfg.llm.seed, cfg.llm.request_timeout_s)
    if cfg.llm.provider == "openai":
        raise CloudNotPermittedError(
            "config llm.provider=openai, but this request did not set allow_cloud=true; "
            "candidate data may not leave the machine without explicit opt-in"
        )
    return OllamaProvider(cfg.llm.ollama_base_url, cfg.llm.ollama_model, cfg.llm.seed,
                          cfg.llm.num_ctx, cfg.llm.request_timeout_s)
