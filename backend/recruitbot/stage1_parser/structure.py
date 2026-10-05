"""Bullet detection (spec 6.4) and experience entries (spec 6.3)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import Bullet, Entity, ExperienceEntry, Section
from ..text_utils import (
    DATE_RE,
    PRESENT_RE,
    collapse_ws,
    count_words,
    find_dates,
    is_date_only,
    is_glyph_bullet,
    strip_bullet,
)
from .entities import line_of

ENTRY_SECTIONS = ("experience", "projects")
_PART_SPLIT = re.compile(r"\s+[–—-]\s+|\s*[|•·,;@]\s*|\(|\)")
_EDGE_JUNK = re.compile(r"^[\s–—\-:/]+|[\s–—\-:/]+$")
_DANGLING_WORDS = re.compile(r"^(?:at|to|from|till|until|since|in)\s+|\s+(?:at|to|from|till|until|since|in)$",
                             re.IGNORECASE)


@dataclass
class LineInfo:
    kind: str  # "header" | "bullet" | "entry_header" | "other"
    section: str


def _clean_title(text: str) -> str:
    """Join the non-empty parts left after removing dates/companies/locations, e.g.
    'Software Engineer |  |   –  ' -> 'Software Engineer'."""
    parts = []
    for part in _PART_SPLIT.split(collapse_ws(text)):
        part = _EDGE_JUNK.sub("", part)
        part = _DANGLING_WORDS.sub("", part).strip()
        if part and part.lower() not in {"at", "to", "from", "till", "until", "since", "in"}:
            parts.append(part)
    return ", ".join(parts)


def _remove_spans(line: str, spans: list[tuple[int, int]]) -> str:
    chars = list(line)
    for start, end in spans:
        for i in range(max(0, start), min(len(chars), end)):
            chars[i] = " "
    return "".join(chars)


def build_structure(lines: list[str], sections: list[Section], entities: list[Entity], starts: list[int],
                    min_bullet_tokens: int) -> tuple[list[Bullet], list[ExperienceEntry], list[LineInfo]]:
    info = [LineInfo("other", "") for _ in lines]
    for sec in sections:
        body_start = sec.start_line if not sec.raw_header else sec.start_line + 1
        if sec.raw_header:
            info[sec.start_line] = LineInfo("header", sec.canonical_name)
        for i in range(body_start, sec.end_line + 1):
            info[i].section = sec.canonical_name

    ents_by_line: dict[int, list[Entity]] = {}
    for ent in entities:
        ents_by_line.setdefault(line_of(ent.start_char, starts), []).append(ent)

    def has_date_entity(i: int) -> bool:
        return any(e.label == "DATE" for e in ents_by_line.get(i, []))

    # 1) classify lines
    for i, line in enumerate(lines):
        li = info[i]
        if li.kind == "header":
            continue
        if is_glyph_bullet(line):
            li.kind = "bullet"
        elif li.section in ENTRY_SECTIONS:
            if find_dates(line) or has_date_entity(i):
                li.kind = "entry_header"
            elif count_words(line) >= min_bullet_tokens and not is_date_only(line):
                li.kind = "bullet"

    # 2) bullets and experience entries
    bullets: list[Bullet] = []
    entries: list[ExperienceEntry] = []
    current: ExperienceEntry | None = None
    prev_section = None
    for i, line in enumerate(lines):
        li = info[i]
        if li.section != prev_section:
            current = None
            prev_section = li.section
        if li.kind == "entry_header" and li.section == "experience":
            current = _make_entry(i, lines, info, ents_by_line, starts, len(entries))
            entries.append(current)
        elif li.kind == "bullet":
            entry_id = current.id if (current is not None and li.section == "experience") else None
            b = Bullet(id=f"b{len(bullets) + 1}", section=li.section, text=strip_bullet(line), entry_id=entry_id)
            bullets.append(b)
            if current is not None and entry_id is not None:
                current.bullet_ids.append(b.id)
    return bullets, entries, info


def _make_entry(i: int, lines: list[str], info: list[LineInfo], ents_by_line: dict[int, list[Entity]],
                starts: list[int], n: int) -> ExperienceEntry:
    line = lines[i]

    def local_spans(j: int, labels: set[str]) -> list[tuple[int, int, str]]:
        return [(e.start_char - starts[j], e.end_char - starts[j], e.text)
                for e in ents_by_line.get(j, []) if e.label in labels]

    dates = [m.group(0) for m in DATE_RE.finditer(line)] + [m.group(0) for m in PRESENT_RE.finditer(line)]
    dates = sorted(dates, key=line.find)

    # company: first ORG in the header line, else the next line, else the previous line (B-Parser-3)
    neighbours = [j for j in (i + 1, i - 1)
                  if 0 <= j < len(lines) and info[j].section == "experience" and info[j].kind == "other"]
    company, company_line = None, None
    for j in [i, *neighbours]:
        orgs = local_spans(j, {"ORG"})
        if orgs:
            company, company_line = orgs[0][2], j
            break

    def residual(j: int) -> str:
        spans = [(m.start(), m.end()) for m in DATE_RE.finditer(lines[j])]
        spans += [(m.start(), m.end()) for m in PRESENT_RE.finditer(lines[j])]
        spans += [(s, e) for s, e, _ in local_spans(j, {"DATE", "GPE"})]
        if company is not None and company_line == j:
            spans += [(s, e) for s, e, t in local_spans(j, {"ORG"}) if t == company][:1]
        return _clean_title(_remove_spans(lines[j], spans))

    title = residual(i)
    if not title:
        for j in neighbours:
            title = residual(j)
            if title:
                break
    return ExperienceEntry(id=f"e{n + 1}", title=title, company=company, dates=dates, bullet_ids=[], header_line=i)
