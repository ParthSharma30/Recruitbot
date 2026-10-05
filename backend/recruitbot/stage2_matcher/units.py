"""Resume units r_i and JD clauses j_k (spec 7.1)."""

from __future__ import annotations

import re
from functools import lru_cache

from spacy.language import Language

from ..config import AppConfig
from ..lexicons import load_lines
from ..schemas import JDClause, ParsedResume, ResumeUnit
from ..text_utils import collapse_ws, count_words, is_glyph_bullet, nfkc, strip_bullet
from .formulas import clause_weight, has_requirement_signal


class MatchValidationError(ValueError):
    """Raised when matching is undefined for the input (K == 0, or no resume units)."""


def resume_units(parsed: ParsedResume, cfg: AppConfig) -> list[ResumeUnit]:
    mc = cfg.matcher
    units: list[ResumeUnit] = []
    if "experience_bullets" in mc.resume_units:
        units += [ResumeUnit(id=b.id, kind="experience_bullet", text=b.text)
                  for b in parsed.bullets if b.section == "experience" and b.text.strip()]
    if "skills_lines" in mc.resume_units:
        n = 0
        for sec in parsed.sections:
            if sec.canonical_name != "skills":
                continue
            for line in sec.text.split("\n"):
                line = strip_bullet(line) if is_glyph_bullet(line) else line.strip()
                if not line:
                    continue
                items = [i.strip() for i in line.split(",") if i.strip()]
                if len(items) > mc.skills_line_split_threshold:
                    chunks = [", ".join(items[j:j + mc.skills_line_chunk_size])
                              for j in range(0, len(items), mc.skills_line_chunk_size)]
                else:
                    chunks = [line]
                for chunk in chunks:
                    n += 1
                    units.append(ResumeUnit(id=f"s{n}", kind="skills_line", text=chunk))
    if mc.include_projects:
        units += [ResumeUnit(id=b.id, kind="project_bullet", text=b.text)
                  for b in parsed.bullets if b.section == "projects" and b.text.strip()]
    return units


@lru_cache(maxsize=4)
def _boilerplate(path: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in load_lines(path))


def _is_heading(line: str, max_tokens: int) -> bool:
    return count_words(line) <= max_tokens and not line.rstrip().endswith((".", ",", ";", "?", "!"))


def _segments(jd_text: str, heading_max_tokens: int) -> list[tuple[str, bool]]:
    """(text, is_bullet) segments in JD order. Bullet lines are segments; consecutive non-bullet lines form
    paragraphs, split at heading-like lines (B-Matcher-1)."""
    segments: list[tuple[str, bool]] = []
    para: list[str] = []

    def flush():
        if para:
            segments.append((" ".join(para), False))
            para.clear()

    for raw in nfkc(jd_text).splitlines():
        line = collapse_ws(raw)
        if not line:
            flush()
        elif is_glyph_bullet(line):
            flush()
            segments.append((strip_bullet(line), True))
        elif _is_heading(line, heading_max_tokens):
            flush()
            segments.append((line, False))
        else:
            para.append(line)
    flush()
    return segments


def jd_clauses(jd_text: str, nlp: Language, cfg: AppConfig) -> list[JDClause]:
    mc = cfg.matcher
    patterns = _boilerplate(str(cfg.path(mc.jd_boilerplate_patterns)))
    candidates: list[str] = []
    segs = _segments(jd_text, mc.heading_max_tokens)
    para_texts = [t for t, is_bullet in segs if not is_bullet]
    para_docs = dict(zip(para_texts, nlp.pipe(para_texts), strict=True)) if para_texts else {}
    for text, is_bullet in segs:
        if is_bullet:
            candidates.append(text)
        else:
            candidates += [s.text.strip() for s in para_docs[text].sents if s.text.strip()]
    kept = [c for c in candidates
            if count_words(c) >= mc.min_clause_tokens and not any(p.search(c) for p in patterns)]
    if not kept:
        raise MatchValidationError("the job description has no usable clauses (K == 0) after removing short "
                                   "and boilerplate lines")
    out = []
    for k, text in enumerate(kept, start=1):
        signal = has_requirement_signal(text, mc.req_signal_tokens)
        out.append(JDClause(index_k=k, text=text, is_requirement_signal=signal,
                            weight_w_k=clause_weight(k, signal, mc.alpha, mc.lambda_, mc.beta)))
    return out
