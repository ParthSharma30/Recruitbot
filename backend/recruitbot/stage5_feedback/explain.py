"""Natural-language explanation of the computed scores (spec 10.4). The explanation may not state any number
that is not present in its inputs; on failure the call is retried, then a template explanation is used."""

from __future__ import annotations

import re
from typing import Any

from ..llm.client import LLMClient
from ..llm.prompts import PromptRegistry

PROMPT_ID = "feedback_explain"
FALLBACK_ID = "feedback_explain_fallback"
NUMBER_RE = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def numbers_in(text: str) -> list[float]:
    return [float(m.group(0)) for m in NUMBER_RE.finditer(text)]


def validate_explanation(text: str, allowed: set[float], sentence_range: tuple[int, int]) -> str:
    t = " ".join(text.split())
    if not t:
        raise ValueError("explanation is empty")
    sentences = [s for s in _SENTENCE_SPLIT.split(t) if s.strip()]
    lo, hi = sentence_range
    if not lo <= len(sentences) <= hi:
        raise ValueError(f"explanation must have {lo} to {hi} sentences, got {len(sentences)}")
    bad = [n for n in numbers_in(t) if not any(abs(n - a) < 1e-9 for a in allowed)]
    if bad:
        raise ValueError(f"explanation states number(s) not present in the inputs: {sorted(set(bad))}")
    return t


def explain(client: LLMClient | None, registry: PromptRegistry, variables: dict[str, Any], temperature: float,
            sentence_range: tuple[int, int]) -> tuple[str, str]:
    """Returns (explanation, source) with source "llm" or "template"."""
    if client is not None:
        _, rendered = registry.render(PROMPT_ID, variables)
        allowed = set(numbers_in(rendered))
        resp = client.generate(PROMPT_ID, variables, temperature,
                               validator=lambda text: validate_explanation(text, allowed, sentence_range),
                               purpose="feedback_explain")
        if resp.ok:
            return resp.parsed, "llm"
    _, fallback = registry.render(FALLBACK_ID, variables)
    return " ".join(fallback.split()), "template"
