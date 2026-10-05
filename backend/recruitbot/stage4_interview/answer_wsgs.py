"""ComputeWSGS(a_t, J restricted to q_t.target_clause_ids) (spec 9.4): the answer's sentences are the r_i, the
question's target clauses are the j_k with their ORIGINAL global weights w_k; formulas of spec 7.2."""

from __future__ import annotations

from dataclasses import dataclass

from spacy.language import Language

from ..embeddings import Embedder
from ..schemas import JDClause
from ..stage2_matcher.formulas import best_matches, gap_order, wsgs
from ..stage2_matcher.matcher import similarity_matrix


@dataclass
class AnswerGaps:
    sentences: list[str]
    clause_ks: list[int]
    s_hat: list[float]
    wsgs: list[float]

    @property
    def max_wsgs(self) -> float:
        return max(self.wsgs) if self.wsgs else 0.0

    @property
    def argmax_k(self) -> int | None:
        """argmax_k WSGS_k among positive values (ties -> smaller k); None when every WSGS_k is 0."""
        order = gap_order(self.clause_ks, self.wsgs)
        return self.clause_ks[order[0]] if order else None


def split_sentences(answer: str, nlp: Language) -> list[str]:
    return [s.text.strip() for s in nlp(answer).sents if s.text.strip()]


def compute_answer_wsgs(answer: str, targets: list[JDClause], nlp: Language, embedder: Embedder, tau: float,
                        clip_negative: bool) -> AnswerGaps:
    sentences = split_sentences(answer, nlp)
    if not sentences or not targets:
        return AnswerGaps(sentences, [c.index_k for c in targets], [], [])
    sim = similarity_matrix(embedder, sentences, [c.text for c in targets])
    s_hat, _ = best_matches(sim, clip_negative)
    values = [wsgs(c.weight_w_k, float(s), tau) for c, s in zip(targets, s_hat, strict=True)]
    return AnswerGaps(sentences, [c.index_k for c in targets], [float(s) for s in s_hat], values)
