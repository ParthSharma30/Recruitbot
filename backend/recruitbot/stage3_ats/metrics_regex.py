"""Shared metric detection (spec 8.2 "Shared definitions"; also used by D_spc in spec 10.2).

A metric is a match of: percent, currency, multiplier, or a plain quantity followed within N tokens by a
scale noun — excluding year-like 4-digit numbers in [1950, 2035], phone numbers and dates.
Patterns are applied case-insensitively (so "$5M" and "3X" match, B-ATS-2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..text_utils import DATE_RE, find_phones

PERCENT = re.compile(r"\d+(\.\d+)?\s?%")
CURRENCY = re.compile(
    r"[$₹€£]\s?\d[\d,]*(\.\d+)?\s?(?:(?:billion|million|crore|lakh|bn|cr|k|m|b)\b)?", re.IGNORECASE)
MULTIPLIER = re.compile(r"\b\d+(\.\d+)?x\b", re.IGNORECASE)
PLAIN = re.compile(r"\b\d[\d,]*(\.\d+)?\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z']*|\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class MetricMatch:
    kind: str  # percent | currency | multiplier | plain_quantity
    start: int
    end: int
    text: str


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < e and s < end for s, e in spans)


def excluded_spans(text: str, year_range: tuple[int, int]) -> list[tuple[int, int]]:
    """Phone numbers, month-year / MM/YYYY dates, and bare 4-digit years in ``year_range``."""
    spans = [(m.start(), m.end()) for m in find_phones(text)]
    for m in DATE_RE.finditer(text):
        if m.group("month") or m.group("mm"):
            spans.append((m.start(), m.end()))
    lo, hi = year_range
    for m in re.finditer(r"(?<![\d.,])\d{4}(?![\d.,]\d)", text):
        if lo <= int(m.group(0)) <= hi:
            spans.append((m.start(), m.end()))
    return spans


def find_metrics(text: str, scale_nouns: frozenset[str], window_tokens: int,
                 year_range: tuple[int, int]) -> list[MetricMatch]:
    blocked = excluded_spans(text, year_range)
    used: list[tuple[int, int]] = []
    out: list[MetricMatch] = []
    for kind, pattern in (("percent", PERCENT), ("currency", CURRENCY), ("multiplier", MULTIPLIER)):
        for m in pattern.finditer(text):
            span = (m.start(), m.end())
            if _overlaps(*span, blocked) or _overlaps(*span, used):
                continue
            used.append(span)
            out.append(MetricMatch(kind, m.start(), m.end(), m.group(0).strip()))
    for m in PLAIN.finditer(text):
        span = (m.start(), m.end())
        if _overlaps(*span, blocked) or _overlaps(*span, used):
            continue
        following = _WORD.findall(text[m.end():])[:window_tokens]
        if any(tok.lower() in scale_nouns for tok in following):
            used.append(span)
            out.append(MetricMatch("plain_quantity", m.start(), m.end(), m.group(0)))
    return sorted(out, key=lambda x: x.start)


def count_metrics(text: str, scale_nouns: frozenset[str], window_tokens: int,
                  year_range: tuple[int, int]) -> int:
    return len(find_metrics(text, scale_nouns, window_tokens, year_range))
