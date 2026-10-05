"""Authoring tool: writes data/lexicons/degree_patterns.jsonl (spaCy entity_ruler patterns, label DEGREE).

Covers B.Tech, B.E., B.Sc., BS, BA, BBA, M.Tech, M.Sc., MS, MA, MBA, MCA, Ph.D., Bachelor of ..., Master of ...,
Doctor of ..., Associate, Diploma (spec 6.3), in dotted and undotted forms, plus common Indian degrees.

Undotted forms that are also ordinary English words or units ("be", "ba", "ma", "ms", "me", "bs") are matched
only in upper case (ORTH), so "will be" or "200 ms" are not tagged as degrees. Their dotted forms
("B.E.", "M.S.") are matched case-insensitively and must contain a dot.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "lexicons" / "degree_patterns.jsonl"

# (parts, risky_undotted)
ABBREVIATIONS: list[tuple[list[str], bool]] = [
    (["b", "tech"], False), (["b", "e"], True), (["b", "sc"], False), (["b", "s"], True), (["b", "a"], True),
    (["b", "b", "a"], False), (["b", "com"], False), (["b", "c", "a"], False), (["b", "arch"], False),
    (["b", "pharm"], False), (["b", "des"], False), (["b", "ed"], False), (["ll", "b"], False),
    (["m", "b", "b", "s"], False), (["b", "d", "s"], False), (["m", "tech"], False), (["m", "e"], True),
    (["m", "sc"], False), (["m", "s"], True), (["m", "a"], True), (["m", "b", "a"], False),
    (["m", "c", "a"], False), (["m", "com"], False), (["m", "phil"], False), (["m", "pharm"], False),
    (["m", "des"], False), (["m", "ed"], False), (["ll", "m"], False), (["p", "g", "d", "m"], False),
    (["p", "g", "d", "b", "a"], False), (["ph", "d"], False), (["d", "phil"], False),
]

TITLE_WORD = {"IS_ALPHA": True, "IS_LOWER": False}
APOS_S = {"LOWER": {"IN": ["'s", "’s"]}, "OP": "?"}


def _single_token_patterns(parts: list[str], risky: bool) -> list[list[dict]]:
    out: list[list[dict]] = []
    escaped = [re.escape(p) for p in parts]
    if risky:
        # Dotted, case-insensitive, at least one internal dot: b.e / b.e.
        out.append([{"LOWER": {"REGEX": "^" + r"\.".join(escaped) + r"\.?$"}}])
        out.append([{"ORTH": "".join(parts).upper()}])
    else:
        # Every dot optional: btech, b.tech, b.tech., BTech
        out.append([{"LOWER": {"REGEX": "^" + r"\.?".join(escaped) + r"\.?$"}}])
    return out


def _two_token_patterns(parts: list[str]) -> list[list[dict]]:
    """'B. Tech', 'Ph. D.', 'Ph.D' (tokenized as Ph . D) — only for two-part abbreviations."""
    if len(parts) != 2:
        return []
    a, b = (re.escape(p) for p in parts)
    second = {"LOWER": {"REGEX": f"^{b}\\.?$"}}
    return [
        [{"LOWER": {"REGEX": f"^{a}\\.$"}}, second],
        [{"LOWER": a}, {"ORTH": "."}, second],
    ]


def _full_form_patterns() -> list[list[dict]]:
    pats: list[list[dict]] = []
    for heads in (["bachelor", "bachelors"], ["master", "masters"], ["associate", "associates"]):
        head = {"LOWER": {"IN": heads}}
        pats.append([head, APOS_S, {"LOWER": {"IN": ["of", "in"]}}, {**TITLE_WORD, "OP": "+"}])
        pats.append([head, APOS_S, {"LOWER": "degree"}])
    pats.append([{"LOWER": "doctor"}, {"LOWER": "of"}, {**TITLE_WORD, "OP": "+"}])
    pats.append([{"LOWER": "doctorate"}])
    pats.append([{"LOWER": {"IN": ["post", "pg"]}}, {"LOWER": "graduate", "OP": "?"}, {"LOWER": "diploma"}])
    pats.append([{"LOWER": "postgraduate"}, {"LOWER": "diploma"}])
    pats.append([{"LOWER": "diploma"}, {"LOWER": "in"}, {**TITLE_WORD, "OP": "+"}])
    pats.append([{"LOWER": "diploma"}])
    return pats


def build() -> list[dict]:
    patterns: list[list[dict]] = []
    for parts, risky in ABBREVIATIONS:
        patterns += _single_token_patterns(parts, risky)
        patterns += _two_token_patterns(parts)
    patterns += _full_form_patterns()
    return [{"label": "DEGREE", "pattern": p, "id": f"degree_{i:03d}"} for i, p in enumerate(patterns)]


def main() -> None:
    rows = build()
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(rows)} patterns to {OUT}")


if __name__ == "__main__":
    main()
