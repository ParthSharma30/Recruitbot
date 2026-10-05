"""Numeric feedback dimensions (spec 10.1, 10.2). Formulas only — never LLM judgment."""

from __future__ import annotations

from collections.abc import Mapping

from ..schemas import StarSpans

STAR_KEYS = ("situation", "task", "action", "result")


def scs(spans: StarSpans, weights: Mapping[str, float]) -> float:
    """SCS(a) = Σ_d φ_d · 1[s_d ≠ ∅], φ = (0.15, 0.20, 0.40, 0.25)."""
    return float(sum(weights[d] for d in STAR_KEYS if getattr(spans, d).strip()))


def d_str(scs_value: float) -> float:
    return 10.0 * scs_value


def d_rel(cosine: float) -> float:
    return 10.0 * cosine


def d_spc(n_metric: int, divisor: float) -> float:
    return 10.0 * min(1.0, n_metric / divisor)


def d_con(n_hedge: int, n_filler: int, n_tokens: int) -> float:
    """10·(1 − (n_hedge + n_filler)/n_tokens); n_tokens == 0 -> 1 (answer flagged empty by the caller)."""
    if n_tokens == 0:
        return 1.0
    return 10.0 * (1.0 - (n_hedge + n_filler) / n_tokens)


def clip(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def d_comp(d_str_c: float, d_rel_c: float, d_spc_c: float, d_con_c: float) -> float:
    """(D_str + D_rel + D_spc + D_con) / 4, on values already clipped to [1, 10]."""
    return (d_str_c + d_rel_c + d_spc_c + d_con_c) / 4.0
