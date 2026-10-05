"""Sentence embeddings (all-mpnet-base-v2, L2-normalized) with a per-session cache (spec 7.2)."""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n × d) float32 array of L2-normalized embeddings."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.manual_seed(0)
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.eval()
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        with self._lock:
            vecs = self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class CachedEmbedder:
    """Wraps an embedder with a text -> vector cache (one instance per session)."""

    def __init__(self, inner: Embedder):
        self.inner = inner
        self.model_name = inner.model_name
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            for text, vec in zip(missing, self.inner.encode(missing), strict=True):
                self._cache[text] = vec
        if not texts:
            return self.inner.encode([])
        return np.stack([self._cache[t] for t in texts])

    def __len__(self) -> int:
        return len(self._cache)


@lru_cache(maxsize=4)
def get_embedder(model_name: str, batch_size: int = 32) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name, batch_size)
