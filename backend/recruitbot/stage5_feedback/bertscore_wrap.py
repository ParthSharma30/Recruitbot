"""BERTScore F1 between the answer and the reference answer (spec 10.3): roberta-large, lang=en,
rescale_with_baseline=False, idf=False. A cached ``BERTScorer`` with the same arguments computes the same value
as ``bert_score.score(...)`` without reloading the model on every call (equivalence is tested)."""

from __future__ import annotations

import threading
from functools import lru_cache

from ..config import BERTScoreConfig

_lock = threading.Lock()


@lru_cache(maxsize=2)
def _scorer(model_type: str, lang: str, rescale: bool, idf: bool):
    from bert_score import BERTScorer

    return BERTScorer(model_type=model_type, lang=lang, rescale_with_baseline=rescale, idf=idf, device="cpu")


def bertscore_f1(candidate: str, reference: str, cfg: BERTScoreConfig) -> float:
    scorer = _scorer(cfg.model_type, cfg.lang, cfg.rescale_with_baseline, cfg.idf)
    with _lock:
        _, _, f1 = scorer.score([candidate], [reference])
    return float(f1[0])


def bertscore_identity(cfg: BERTScoreConfig) -> dict:
    scorer = _scorer(cfg.model_type, cfg.lang, cfg.rescale_with_baseline, cfg.idf)
    return {"model_type": cfg.model_type, "num_layers": scorer.num_layers, "lang": cfg.lang,
            "rescale_with_baseline": cfg.rescale_with_baseline, "idf": cfg.idf, "hash": scorer.hash}
