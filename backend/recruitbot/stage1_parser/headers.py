"""Structural pass (spec 6.2): TSR-based header detection and section segmentation."""

from __future__ import annotations

from dataclasses import dataclass

from ..lexicons import load_headers
from ..schemas import Section
from ..text_utils import is_glyph_bullet, tsr, tsr_tokens


@dataclass(frozen=True)
class HeaderMatch:
    score: float  # sigma(l)
    header: str  # best-matching dictionary string h
    canonical: str


class HeaderDictionary:
    def __init__(self, entries: tuple[tuple[str, str], ...]):
        if not entries:
            raise ValueError("empty header dictionary")
        self.entries = entries

    @classmethod
    def from_yaml(cls, path: str) -> HeaderDictionary:
        return cls(load_headers(path))

    def __len__(self) -> int:
        return len(self.entries)

    def sigma(self, line: str) -> HeaderMatch:
        """sigma(l) = max_{h in H} TSR(l, h). Ties go to the first entry in dictionary order."""
        best = HeaderMatch(-1.0, "", "")
        for header, canonical in self.entries:
            score = tsr(line, header)
            if score > best.score:
                best = HeaderMatch(score, header, canonical)
        return best


def is_header_eligible(line: str, max_tokens: int) -> bool:
    """At most ``max_tokens`` tokens, not a bullet, no '@', no digit-only token (spec 6.2)."""
    tokens = tsr_tokens(line)
    if not tokens or len(tokens) > max_tokens:
        return False
    if is_glyph_bullet(line) or "@" in line:
        return False
    return not any(t.isdigit() for t in tokens)


class HeaderDetector:
    def __init__(self, dictionary: HeaderDictionary, threshold: float, max_tokens: int):
        self.dictionary = dictionary
        self.threshold = threshold
        self.max_tokens = max_tokens

    def match(self, line: str) -> HeaderMatch | None:
        if not is_header_eligible(line, self.max_tokens):
            return None
        m = self.dictionary.sigma(line)
        return m if m.score >= self.threshold else None

    def segment(self, lines: list[str]) -> list[Section]:
        """A header line starts a section that runs until the next header; text before the first header
        is the implicit 'contact' section."""
        headers = [(i, m) for i, line in enumerate(lines) if (m := self.match(line)) is not None]
        sections: list[Section] = []
        first = headers[0][0] if headers else len(lines)
        if first > 0:
            sections.append(Section(canonical_name="contact", raw_header="", header_score=0.0, start_line=0,
                                    end_line=first - 1, text="\n".join(lines[:first])))
        for n, (i, m) in enumerate(headers):
            end = headers[n + 1][0] - 1 if n + 1 < len(headers) else len(lines) - 1
            sections.append(Section(canonical_name=m.canonical, raw_header=lines[i], header_score=m.score,
                                    start_line=i, end_line=end, text="\n".join(lines[i + 1 : end + 1])))
        return sections
