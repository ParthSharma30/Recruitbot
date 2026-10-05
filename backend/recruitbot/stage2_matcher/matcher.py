"""Stage 2: semantic matching, M and WSGS (spec 7.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AppConfig
from ..embeddings import Embedder
from ..schemas import GapItem, JDClause, MatchResult, ParsedResume, ResumeUnit
from .formulas import best_matches, gap_order, match_score, match_score_weighted, wsgs
from .units import MatchValidationError, resume_units


@dataclass
class MatchInternals:
    """Values not shown to users (spec 7.2): M_weighted (ablation only) and the similarity matrix."""

    M_weighted: float
    similarity: np.ndarray  # (n_units × K)


def similarity_matrix(embedder: Embedder, unit_texts: list[str], clause_texts: list[str]) -> np.ndarray:
    R = embedder.encode(unit_texts).astype(np.float64)
    J = embedder.encode(clause_texts).astype(np.float64)
    return R @ J.T


def match_units(units: list[ResumeUnit], clauses: list[JDClause], embedder: Embedder,
                cfg: AppConfig) -> tuple[MatchResult, MatchInternals]:
    if not clauses:
        raise MatchValidationError("K == 0: no JD clauses")
    if not units:
        raise MatchValidationError("the resume has no experience bullets or skills lines to match")
    mc = cfg.matcher
    sim = similarity_matrix(embedder, [u.text for u in units], [c.text for c in clauses])
    s_hat, arg = best_matches(sim, mc.clip_negative_similarity)
    weights = [c.weight_w_k for c in clauses]
    wsgs_values = [wsgs(w, float(s), mc.tau) for w, s in zip(weights, s_hat, strict=True)]
    order = gap_order([c.index_k for c in clauses], wsgs_values)
    gaps = [GapItem(index_k=clauses[i].index_k, clause_text=clauses[i].text, s_hat=float(s_hat[i]),
                    w_k=weights[i], wsgs=wsgs_values[i], best_resume_unit_id=units[int(arg[i])].id,
                    best_resume_text=units[int(arg[i])].text) for i in order]
    result = MatchResult(M=match_score([float(s) for s in s_hat]), clauses=clauses,
                         s_hat=[float(s) for s in s_hat], best_resume_unit_id=[units[int(a)].id for a in arg],
                         wsgs=wsgs_values, gap_list=gaps, resume_units=units)
    return result, MatchInternals(M_weighted=match_score_weighted(weights, s_hat.tolist()), similarity=sim)


def match_resume(parsed: ParsedResume, clauses: list[JDClause], embedder: Embedder,
                 cfg: AppConfig) -> tuple[MatchResult, MatchInternals]:
    return match_units(resume_units(parsed, cfg), clauses, embedder, cfg)
