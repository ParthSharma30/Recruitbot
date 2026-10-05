"""Lazily-loaded shared services for the API (models load on first use, then stay cached)."""

from __future__ import annotations

import threading
from typing import Any

from spacy.language import Language

from ..config import AppConfig
from ..embeddings import CachedEmbedder, Embedder, get_embedder
from ..llm.call_log import CallLogger
from ..llm.client import LLMClient
from ..llm.factory import build_provider, cloud_available
from ..llm.ollama import OllamaProvider
from ..llm.prompts import PromptRegistry
from ..nlp import get_nlp
from ..session_store import SessionRecord, SessionStore


class Services:
    def __init__(self, cfg: AppConfig, store: SessionStore):
        self.cfg = cfg
        self.store = store
        self.registry = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
        self._nlp: Language | None = None
        self._embedder: Embedder | None = None
        self._session_embedders: dict[str, CachedEmbedder] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ models

    @property
    def nlp(self) -> Language:
        with self._lock:
            if self._nlp is None:
                self._nlp = get_nlp(self.cfg)
            return self._nlp

    @property
    def base_embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = get_embedder(self.cfg.matcher.embedding_model, self.cfg.matcher.embedding_batch_size)
            return self._embedder

    def embedder(self, sid: str) -> CachedEmbedder:
        """Per-session embedding cache (spec 7.2)."""
        base = self.base_embedder
        with self._lock:
            if sid not in self._session_embedders:
                self._session_embedders[sid] = CachedEmbedder(base)
            return self._session_embedders[sid]

    def forget(self, sid: str) -> None:
        with self._lock:
            self._session_embedders.pop(sid, None)

    def models_loaded(self) -> dict[str, bool]:
        return {"spacy": self._nlp is not None, "embedding": self._embedder is not None}

    # ------------------------------------------------------------------ LLM

    def client(self, rec: SessionRecord) -> LLMClient:
        provider = build_provider(self.cfg, rec.allow_cloud)
        logger = CallLogger(self.store.calls_path(rec.session_id))
        return LLMClient(provider, self.registry, logger, self.cfg.llm.json_retry_attempts,
                         context={"session_id": rec.session_id})

    def ollama_health(self) -> dict[str, Any]:
        llm = self.cfg.llm
        return OllamaProvider(llm.ollama_base_url, llm.ollama_model, llm.seed, llm.num_ctx, 5).health()

    @staticmethod
    def cloud_available() -> bool:
        return cloud_available()
