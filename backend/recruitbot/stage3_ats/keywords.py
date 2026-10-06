"""Keyword sets K_JD and K_res for κ (spec 8.1) and synonym normalization for K2. K_res is built from
``keyword_source_text`` (no contact section, no names, no contact details; Phase P13.2)."""

from __future__ import annotations

import re
from collections.abc import Iterable

from spacy.language import Language
from spacy.tokens import Doc, Span

from ..schemas import ParsedResume
from ..text_utils import EMAIL_RE, LINK_RE, collapse_ws, find_phones

_NAME_LINE = re.compile(r"[^\W\d_]+(?:[.'\-][^\W\d_]*)*\.?(?:\s+[^\W\d_]+(?:[.'\-][^\W\d_]*)*\.?){0,3}")


def candidate_name_tokens(parsed: ParsedResume) -> list[str]:
    """Tokens (>= 2 letters) of the candidate's own name: the PERSON entities of the contact section, or — if the
    NER found none there — the first non-empty contact line when it looks like a name (1–4 words of letters only,
    no digits, '@' or '/')."""
    names = [e.text for e in parsed.entities if e.label == "PERSON" and e.section == "contact"]
    if not names:
        contact = next((s for s in parsed.sections if s.canonical_name == "contact"), None)
        if contact is not None:
            first = next((ln.strip() for ln in parsed.lines[contact.start_line:contact.end_line + 1] if ln.strip()), "")
            if _NAME_LINE.fullmatch(first):
                names = [first]
    toks = {t for n in names for t in re.findall(r"[^\W\d_]{2,}", n)}
    return sorted(toks, key=lambda t: (-len(t), t.lower()))


def remove_name_tokens(text: str, name_tokens: Iterable[str]) -> str:
    """Remove whole-word, case-insensitive occurrences of the candidate's name tokens; collapse whitespace."""
    for tok in name_tokens:
        text = re.sub(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", " ", text, flags=re.IGNORECASE)
    return collapse_ws(text)


def keyword_source_text(parsed: ParsedResume, nlp: Language | None = None) -> str:
    """The text K_res is built from (Phase P13.2), so that a candidate's name or contact details can never change
    κ or K1–K4. In this order:

    1. drop the contact section;
    2. remove the candidate's name tokens (from the contact-section PERSON entities) wherever they re-occur, and
       e-mail addresses, links and phone numbers — exact string operations, so two resumes that differ only in the
       name are identical after this step;
    3. with ``nlp``: remove the text of the PERSON entities that spaCy finds in *that* name-free text (other
       people's names, e.g. a mentor), except on section-header lines. Running the NER only after step 2 matters:
       spaCy is context-sensitive, and on the original text the candidate's name changes which other words are
       tagged PERSON (e.g. the header "SUMMARY" right before "Pooja Singh").

    Removed text leaves nothing behind; whitespace is collapsed and empty lines are dropped."""
    contact_lines = {i for s in parsed.sections if s.canonical_name == "contact"
                     for i in range(s.start_line, s.end_line + 1)}
    header_lines = {s.start_line for s in parsed.sections if s.canonical_name != "contact" and s.raw_header}
    names = candidate_name_tokens(parsed)
    lines: list[tuple[str, bool]] = []
    for i, line in enumerate(parsed.lines):
        if i in contact_lines:
            continue
        for m in [*EMAIL_RE.finditer(line), *LINK_RE.finditer(line), *find_phones(line)]:
            line = line.replace(m.group(0), " ")
        line = remove_name_tokens(line, names)
        if line:
            lines.append((line, i in header_lines))
    if nlp is None:
        return "\n".join(t for t, _ in lines)
    text = "\n".join(t for t, _ in lines)
    starts, pos = [], 0
    for t, _ in lines:
        starts.append(pos)
        pos += len(t) + 1
    person = [(e.start_char, e.end_char) for e in nlp(text).ents if e.label_ == "PERSON"]
    out = []
    for (t, is_header), lo in zip(lines, starts, strict=True):
        hi = lo + len(t)
        if not is_header:
            keep, cur = [], lo
            for s, e in person:
                if e <= lo or s >= hi:
                    continue
                keep.append(text[cur:max(s, lo)])
                cur = max(cur, min(e, hi))
            keep.append(text[cur:hi])
            t = collapse_ws(" ".join(keep))
        if t:
            out.append(t)
    return "\n".join(out)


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
