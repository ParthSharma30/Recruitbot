"""Shared, model-free text helpers used by several stages.

Tokenizers:
- ``tsr_tokens``: spec 6.2, ``[a-z0-9&+#]+`` after lower-casing (TSR and header eligibility).
- ``word_tokens``: spec 10.2, ``[A-Za-z0-9']+`` (n_tokens). Also used wherever the spec says "tokens" for
  plain counts (bullet >= 5 tokens, JD clause >= 4 tokens, L3 sentence length, page/word counts) — see
  docs/PAPER_DEVIATIONS.md, B-Text-1.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_TSR_TOKEN = re.compile(r"[a-z0-9&+#]+")
_WORD_TOKEN = re.compile(r"[A-Za-z0-9']+")

# spec 6.4: • · - – — * ▪ ● ○ ◦ ➢ ► ✓  or  \d+[.)]   (a numeric marker must not be followed by a digit,
# so "3.5 GPA" is not a bullet; see B-Parser-2)
BULLET_GLYPHS = "•·-–—*▪●○◦➢►✓"
_BULLET_RE = re.compile(r"^\s*(?:[" + re.escape(BULLET_GLYPHS) + r"]|\d+[.)](?!\d))\s*")

MONTHS_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"]
MONTHS_FULL = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
               "october", "november", "december"]
_MONTH_ALT = "|".join(sorted(set(MONTHS_ABBR + MONTHS_FULL), key=len, reverse=True))
_YEAR = r"(?:19|20)\d{2}"

# A date mention (used for entry headers, F2 classification and metric exclusion).
DATE_RE = re.compile(
    rf"\b(?:(?P<month>{_MONTH_ALT})\.?,?\s*(?P<myear>{_YEAR})"
    rf"|(?P<mm>0?[1-9]|1[0-2])\s*/\s*(?P<mmyear>{_YEAR})"
    rf"|(?P<year>{_YEAR}))\b",
    re.IGNORECASE,
)
PRESENT_RE = re.compile(r"\b(?:present|current|now|till date|to date|ongoing)\b", re.IGNORECASE)
_DATE_ONLY_FILLER = re.compile(r"^(?:to|from|till|until|since|and|-|–|—)$", re.IGNORECASE)


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def tsr_tokens(text: str) -> list[str]:
    return _TSR_TOKEN.findall(text.lower())


def tsr(a: str, b: str) -> float:
    """Spec 6.2: TSR(a,b) = 2·|T_a ∩ T_b| / (|T_a| + |T_b|) × 100 on token multisets (Dice coefficient)."""
    ta, tb = Counter(tsr_tokens(a)), Counter(tsr_tokens(b))
    denom = sum(ta.values()) + sum(tb.values())
    if denom == 0:
        return 0.0
    inter = sum((ta & tb).values())
    return 2.0 * inter / denom * 100.0


def word_tokens(text: str) -> list[str]:
    return _WORD_TOKEN.findall(text)


def count_words(text: str) -> int:
    return len(word_tokens(text))


def is_glyph_bullet(line: str) -> bool:
    return bool(_BULLET_RE.match(line))


def strip_bullet(line: str) -> str:
    return _BULLET_RE.sub("", line, count=1).strip()


def find_dates(text: str) -> list[re.Match[str]]:
    """Month-year, MM/YYYY and bare-year mentions (not 'Present')."""
    return list(DATE_RE.finditer(text))


def has_date(text: str) -> bool:
    return DATE_RE.search(text) is not None


def is_date_only(text: str) -> bool:
    """True if every word token is part of a date, 'Present'-like word, or range filler."""
    remainder = PRESENT_RE.sub(" ", DATE_RE.sub(" ", text))
    tokens = [t for t in re.split(r"[\s,|()\[\]]+", remainder) if t]
    return bool(text.strip()) and all(_DATE_ONLY_FILLER.match(t) for t in tokens)


def collapse_ws(text: str) -> str:
    return " ".join(text.split())


# Contact details -------------------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_PHONE_CANDIDATE = re.compile(r"(?<![\w/])\+?\(?\d[\d\s().-]{7,20}\d(?![\w/])")
LINK_RE = re.compile(r"(?:https?://|www\.)[^\s,;|]+|\b(?:linkedin\.com|github\.com|gitlab\.com)/[^\s,;|]+",
                     re.IGNORECASE)


def find_phones(text: str) -> list[re.Match[str]]:
    """Phone-number candidates with 10–15 digits (so year ranges such as '2019 - 2021' are not phones)."""
    out = []
    for m in _PHONE_CANDIDATE.finditer(text):
        digits = sum(ch.isdigit() for ch in m.group(0))
        if 10 <= digits <= 15:
            out.append(m)
    return out
