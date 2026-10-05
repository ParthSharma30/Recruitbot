"""Exact formulas from the paper (spec 7.2, 7.3). Pure functions; no model or I/O."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

# Floating-point slack used only for the strict CRI threshold comparison (see readiness_label).
_EPS = 1e-12


def has_requirement_signal(text: str, signal_tokens: Sequence[str]) -> bool:
    """Case-insensitive whole-word match on exactly the configured tokens (must / required / essential)."""
    pattern = r"\b(?:" + "|".join(re.escape(t) for t in signal_tokens) + r")\b"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def clause_weight(k: int, has_signal: bool, alpha: float, lam: float, beta: float) -> float:
    """w_k = α·exp(−λ·(k−1)) + β·1[req signal]; k is 1-based."""
    if k < 1:
        raise ValueError("k is 1-based")
    return alpha * math.exp(-lam * (k - 1)) + (beta if has_signal else 0.0)


def wsgs(w_k: float, s_hat_k: float, tau: float) -> float:
    """WSGS_k = w_k · max(0, τ − ŝ_k)."""
    return w_k * max(0.0, tau - s_hat_k)


def best_matches(similarity: np.ndarray, clip_negative: bool) -> tuple[np.ndarray, np.ndarray]:
    """ŝ_k = max_i s_ik (clipped at 0 if configured) and argmax_i, for an (n_units × K) matrix.

    Values are also capped at 1.0: s_ik is a cosine of unit vectors, so anything above 1 is float error."""
    if similarity.ndim != 2 or similarity.shape[0] == 0 or similarity.shape[1] == 0:
        raise ValueError("similarity matrix must be non-empty (n_units × K)")
    arg = np.argmax(similarity, axis=0)
    s_hat = similarity[arg, np.arange(similarity.shape[1])].astype(np.float64)
    if clip_negative:
        s_hat = np.maximum(s_hat, 0.0)
    return np.minimum(s_hat, 1.0), arg


def match_score(s_hat: Sequence[float]) -> float:
    """M = (1/K) Σ_k ŝ_k."""
    if len(s_hat) == 0:
        raise ValueError("K == 0")
    return float(sum(s_hat) / len(s_hat))


def match_score_weighted(weights: Sequence[float], s_hat: Sequence[float]) -> float:
    """M_weighted = Σ_k w_k·ŝ_k / Σ_k w_k (ablation only, spec 7.2)."""
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("sum of weights must be positive")
    return float(sum(w * s for w, s in zip(weights, s_hat, strict=True)) / total)


def gap_order(indices_k: Sequence[int], wsgs_values: Sequence[float]) -> list[int]:
    """Positions with WSGS_k > 0, sorted by WSGS_k descending, ties by smaller k."""
    pos = [i for i, v in enumerate(wsgs_values) if v > 0]
    return sorted(pos, key=lambda i: (-wsgs_values[i], indices_k[i]))


def cri(M: float, A: float, gamma: float) -> float:
    """CRI = γ·M + (1−γ)·(A/100)."""
    return gamma * M + (1.0 - gamma) * (A / 100.0)


def readiness_label(cri_value: float, threshold: float) -> str:
    """'high' iff CRI > threshold (strict). A difference within 1e-12 counts as equal, so float noise such as
    0.55·0.75 + 0.45·0.75 = 0.7500000000000001 is not labelled 'high' (B-Matcher-3)."""
    return "high" if cri_value - threshold > _EPS else "not_high"
