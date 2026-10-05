"""Stage 5 orchestrator: one answer -> FeedbackResult (artifact f). All scores are formulas; the LLM only
extracts STAR spans, writes the explanation and generates the reference answer (spec 10)."""

from __future__ import annotations

import numpy as np

from ..config import AppConfig
from ..embeddings import Embedder
from ..lexicons import load_lines
from ..llm.client import LLMClient
from ..llm.prompts import PromptRegistry
from ..schemas import FeedbackResult, JDClause, Question, StarSpans
from ..stage3_ats.metrics_regex import count_metrics
from ..text_utils import word_tokens
from . import dimensions as D
from .bertscore_wrap import bertscore_f1
from .explain import explain
from .lexicon_match import PhraseCounter
from .reference import generate_reference
from .star import extract_star


def _fmt(v: float | None) -> str:
    return "unavailable" if v is None else f"{v:.1f}"


class FeedbackEngine:
    def __init__(self, cfg: AppConfig, embedder: Embedder, client: LLMClient | None, registry: PromptRegistry,
                 compute_bertscore: bool = True):
        self.cfg = cfg
        self.fc = cfg.feedback
        self.embedder = embedder
        self.client = client
        self.registry = registry
        self.compute_bertscore = compute_bertscore
        self.counter = PhraseCounter({
            "hedge": list(load_lines(str(cfg.path(self.fc.hedges_lexicon)))),
            "filler": list(load_lines(str(cfg.path(self.fc.fillers_lexicon)))),
        })
        self.scale_nouns = frozenset(load_lines(str(cfg.path(cfg.ats.lexicons.scale_nouns))))

    # ------------------------------------------------------------------ shared definitions

    def n_metric(self, text: str) -> int:
        a = self.cfg.ats
        return count_metrics(text, self.scale_nouns, a.scale_noun_window_tokens, tuple(a.year_range_excluded))

    def n_hedge_filler(self, text: str) -> tuple[int, int]:
        c = self.counter.count(text)
        return c.get("hedge", 0), c.get("filler", 0)

    def cosine(self, a: str, b: str) -> float:
        vecs = self.embedder.encode([a, b]).astype(np.float64)
        return float(vecs[0] @ vecs[1])

    # ------------------------------------------------------------------ main entry point

    def evaluate(self, question: Question, answer: str, answer_id: str,
                 target_clauses: list[JDClause]) -> FeedbackResult:
        fc = self.fc
        lo, hi = fc.score_clip
        n_tokens = len(word_tokens(answer))
        empty = n_tokens == 0

        if empty:
            spans, flags, star_valid = StarSpans(), {k: "empty" for k in D.STAR_KEYS}, True
        elif self.client is None:
            spans, flags, star_valid = StarSpans(), {k: "extraction_failed" for k in D.STAR_KEYS}, False
        else:
            spans, flags, star_valid = extract_star(self.client, question.text, answer,
                                                    self.cfg.llm.temperature_scoring)
        scs_value = D.scs(spans, fc.scs_weights) if star_valid else None
        raw_str = None if scs_value is None else D.d_str(scs_value)
        raw_rel = 0.0 if empty else D.d_rel(self.cosine(answer, question.text))
        n_metric = self.n_metric(answer)
        raw_spc = D.d_spc(n_metric, fc.metric_divisor)
        n_hedge, n_filler = self.n_hedge_filler(answer)
        raw_con = D.d_con(n_hedge, n_filler, n_tokens)

        c_str = None if raw_str is None else D.clip(raw_str, lo, hi)
        c_rel, c_spc, c_con = (D.clip(v, lo, hi) for v in (raw_rel, raw_spc, raw_con))
        comp = None if c_str is None else D.d_comp(c_str, c_rel, c_spc, c_con)

        reference, ref_status = generate_reference(
            self.client, question.text, question.pool, [c.text for c in target_clauses],
            self.cfg.llm.temperature_generation, self.n_metric,
            lambda t: [h.phrase for h in self.counter.find(t) if h.category == "hedge"], fc.reference_min_metrics)
        bscore = (bertscore_f1(answer, reference, fc.bertscore)
                  if (reference is not None and self.compute_bertscore) else None)

        found = [k for k in D.STAR_KEYS if getattr(spans, k)]
        variables = {"d_str": _fmt(c_str), "d_rel": _fmt(c_rel), "d_spc": _fmt(c_spc), "d_con": _fmt(c_con),
                     "d_comp": _fmt(comp), "n_metric": n_metric, "n_hedge": n_hedge, "n_filler": n_filler,
                     "n_tokens": n_tokens, "star_found": ", ".join(found) if star_valid and found else "none",
                     "star_missing": ", ".join(k for k in D.STAR_KEYS if k not in found) if star_valid
                     else "unknown (STAR extraction failed)",
                     "question": question.text, "answer": answer}
        explanation, source = explain(self.client, self.registry, variables, self.cfg.llm.temperature_scoring,
                                      tuple(fc.explanation_sentences))
        unclipped = {"D_rel": raw_rel, "D_spc": raw_spc, "D_con": raw_con}
        if raw_str is not None:
            unclipped["D_str"] = raw_str
        return FeedbackResult(
            answer_id=answer_id, question_id=question.id, pool=question.pool, star_spans=spans,
            star_validation_flags=flags, star_extraction_valid=star_valid, SCS=scs_value, D_str=c_str, D_rel=c_rel,
            D_spc=c_spc, D_con=c_con, D_comp=comp, unclipped=unclipped, n_metric=n_metric, n_hedge=n_hedge,
            n_filler=n_filler, n_tokens=n_tokens, answer_empty=empty, reference_answer=reference,
            reference_status=ref_status, bertscore_f1=bscore, explanation=explanation, explanation_source=source)
