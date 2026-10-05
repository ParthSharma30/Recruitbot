"""Keyword sets K_JD and K_res for κ (spec 8.1) and synonym normalization for K2."""

from __future__ import annotations

import re
from collections.abc import Iterable

from spacy.tokens import Doc, Span

from ..text_utils import collapse_ws


def skill_term(span: Span) -> str:
    """A SKILL entity-ruler match as a keyword: lower-cased surface text, whitespace collapsed."""
    return collapse_ws(span.text.lower())


def chunk_term(chunk: Span, generic: frozenset[str]) -> list[str]:
    """Noun-chunk tokens after lemmatizing, lower-casing, and removing stopwords, punctuation, tokens without
    a letter, and generic terms."""
    out = []
    for tok in chunk:
        if tok.is_stop or tok.is_punct or tok.is_space or not any(ch.isalpha() for ch in tok.text):
            continue
        lemma = tok.lemma_.lower().strip()
        if not lemma or lemma in generic or tok.lower_ in generic:
            continue
        out.append(lemma)
    return out


def keyword_set(skill_docs: Iterable[Doc], chunk_docs: Iterable[Doc], generic: frozenset[str],
                token_range: tuple[int, int]) -> set[str]:
    """Union of SKILL matches (from ``skill_docs``) and 1–3-token noun chunks (from ``chunk_docs``),
    de-duplicated."""
    lo, hi = token_range
    terms: set[str] = set()
    for doc in skill_docs:
        terms.update(skill_term(e) for e in doc.ents if e.label_ == "SKILL")
    for doc in chunk_docs:
        for chunk in doc.noun_chunks:
            toks = chunk_term(chunk, generic)
            if lo <= len(toks) <= hi:
                terms.add(" ".join(toks))
    terms.discard("")
    return terms


def apply_synonyms(term: str, synonyms: dict[str, str]) -> str:
    """Whole-term lookup first; otherwise map each token (B-ATS-3)."""
    if term in synonyms:
        return synonyms[term]
    return " ".join(synonyms.get(tok, tok) for tok in term.split())


def kappa(k_jd: set[str], k_res: set[str]) -> tuple[float, set[str]]:
    """κ = |K_JD ∩ K_res| / |K_JD|. Raises ValueError when K_JD is empty (κ undefined)."""
    if not k_jd:
        raise ValueError("K_JD is empty: kappa is undefined for this job description")
    matched = k_jd & k_res
    return len(matched) / len(k_jd), matched


def term_in_text(term: str, text_lower: str, token_seqs: Iterable[list[str]]) -> bool:
    """True if the term occurs in a text: as a whole-word substring of the lower-cased text (covers skill
    terms such as "ci/cd" or "c++"), or contiguously in its lemma/surface token sequences (covers lemmatized
    noun-chunk terms)."""
    pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    if re.search(pattern, text_lower):
        return True
    return term_in_tokens(term, token_seqs)


def term_in_tokens(term: str, token_seqs: Iterable[list[str]]) -> bool:
    """True if the term's tokens occur contiguously in any of the token sequences."""
    parts = term.split()
    n = len(parts)
    if n == 0:
        return False
    for seq in token_seqs:
        for i in range(len(seq) - n + 1):
            if seq[i:i + n] == parts:
                return True
    return False


def doc_token_sequences(doc: Doc) -> list[list[str]]:
    """Lower-cased surface and lemma token sequences (punctuation and whitespace removed), so both skill
    terms (surface) and noun-chunk terms (lemmas) can be located."""
    toks = [t for t in doc if not (t.is_punct or t.is_space)]
    return [[t.lower_ for t in toks], [t.lemma_.lower() for t in toks]]
