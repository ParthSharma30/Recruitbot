"""FAISS role in Stage 4 (spec 9.3): per-session IndexFlatIP over L2-normalized resume-bullet embeddings; the
top-k bullets most similar to a gap clause are passed to the follow-up prompt."""

from __future__ import annotations

import faiss
import numpy as np

from ..embeddings import Embedder


class BulletIndex:
    def __init__(self, bullets: list[str], embedder: Embedder):
        self.bullets = list(bullets)
        self.embedder = embedder
        self.index: faiss.IndexFlatIP | None = None
        if self.bullets:
            vecs = np.ascontiguousarray(embedder.encode(self.bullets), dtype=np.float32)
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)

    def top_k(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.index is None or k <= 0:
            return []
        q = np.ascontiguousarray(self.embedder.encode([query]), dtype=np.float32)
        scores, ids = self.index.search(q, min(k, len(self.bullets)))
        return [(self.bullets[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True) if i >= 0]
