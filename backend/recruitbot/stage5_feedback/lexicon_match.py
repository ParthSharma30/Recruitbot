"""Hedge and filler counting (spec 10.2): case-insensitive, whole word/phrase, longest match first,
non-overlapping — so "i'm not sure" counts once and "not sure" is not counted inside it."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9']+")


def lex_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'").replace("‘", "'"))


@dataclass(frozen=True)
class LexiconHit:
    category: str
    phrase: str
    start_token: int


class PhraseCounter:
    def __init__(self, lexicons: dict[str, list[str]]):
        phrases: list[tuple[tuple[str, ...], str, str]] = []
        seen: dict[tuple[str, ...], str] = {}
        for category, entries in lexicons.items():
            for entry in entries:
                toks = tuple(lex_tokens(entry))
                if not toks:
                    continue
                if toks in seen and seen[toks] != category:
                    raise ValueError(f"phrase {entry!r} is in both {seen[toks]} and {category}")
                seen[toks] = category
                phrases.append((toks, category, entry))
        # longest first; ties broken alphabetically for determinism
        self.phrases = sorted(phrases, key=lambda p: (-len(p[0]), p[0]))

    def find(self, text: str) -> list[LexiconHit]:
        toks = lex_tokens(text)
        used = [False] * len(toks)
        hits: list[LexiconHit] = []
        for phrase, category, entry in self.phrases:
            n = len(phrase)
            for i in range(len(toks) - n + 1):
                if tuple(toks[i:i + n]) == phrase and not any(used[i:i + n]):
                    for j in range(i, i + n):
                        used[j] = True
                    hits.append(LexiconHit(category, entry, i))
        return sorted(hits, key=lambda h: h.start_token)

    def count(self, text: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for h in self.find(text):
            out[h.category] = out.get(h.category, 0) + 1
        return out
