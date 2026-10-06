"""Stage 1 orchestrator: bytes -> ParsedResume (artifact R)."""

from __future__ import annotations

import hashlib

from spacy.language import Language

from ..config import AppConfig
from ..lexicons import load_lines
from ..nlp import get_nlp
from ..schemas import Contact, ParsedResume
from ..text_utils import EMAIL_RE, LINK_RE, count_words, find_phones
from .entities import extract_entities, line_starts
from .extract import Extracted, extract
from .headers import HeaderDetector, HeaderDictionary
from .normalize import normalize_lines
from .structure import build_structure


def extract_contact(text: str) -> Contact:
    email = EMAIL_RE.search(text)
    phones = find_phones(text)
    links: list[str] = []
    for m in LINK_RE.finditer(text):
        link = m.group(0).rstrip(".")
        if link not in links:
            links.append(link)
    return Contact(email=email.group(0) if email else None,
                   phone=" ".join(phones[0].group(0).split()) if phones else None, links=links)


class ResumeParser:
    def __init__(self, cfg: AppConfig, nlp: Language | None = None):
        self.cfg = cfg
        self.nlp = nlp if nlp is not None else get_nlp(cfg)
        pc = cfg.parser
        self.detector = HeaderDetector(HeaderDictionary.from_yaml(str(cfg.path(pc.header_dictionary))),
                                       pc.header_threshold, pc.header_max_tokens)
        self.gazetteer = frozenset(load_lines(str(cfg.path(pc.company_gazetteer))))

    def parse(self, data: bytes, filename: str) -> ParsedResume:
        """Parse an uploaded PDF/DOCX file."""
        return self._from_extracted(extract(data, filename, self.cfg.parser), hashlib.sha256(data).hexdigest())

    def parse_text(self, text: str, like: ParsedResume | None = None, file_type: str = "pdf",
                   page_count: int = 1) -> ParsedResume:
        """Parse already-extracted text through the same code path as ``parse`` (used by the fairness audit,
        addendum 12.1). File-level facts that text cannot carry (file type, page count, fonts) are taken from
        ``like`` — the resume the text came from — so only the text differs between a base resume and its
        counterfactual variant."""
        lines = text.split("\n")
        if like is not None:
            ex = Extracted(like.file_type, lines, like.page_count, like.page_count_estimated, list(like.fonts), [])
        else:
            ex = Extracted(file_type, lines, page_count, False, [], [])
        return self._from_extracted(ex, hashlib.sha256(text.encode("utf-8")).hexdigest())

    def _from_extracted(self, ex: Extracted, doc_id: str) -> ParsedResume:
        pc = self.cfg.parser
        lines = normalize_lines(ex.lines, is_header=lambda line: self.detector.match(line) is not None)
        text = "\n".join(lines)
        char_count = sum(1 for ch in text if not ch.isspace())
        warnings = list(ex.warnings)
        valid = True
        if ex.file_type == "pdf" and char_count < pc.min_text_chars_for_valid_pdf:
            valid = False
            warnings.append(f"scanned or unreadable PDF: {char_count} extractable characters "
                            f"(< {pc.min_text_chars_for_valid_pdf}); OCR is not performed")

        sections = self.detector.segment(lines)
        line_section = [""] * len(lines)
        for sec in sections:
            for i in range(sec.start_line, sec.end_line + 1):
                line_section[i] = sec.canonical_name
        starts = line_starts(lines)
        doc = self.nlp(text)
        entities = extract_entities(doc, starts, line_section, self.gazetteer)
        bullets, entries, _ = build_structure(lines, sections, entities, starts, pc.bullet_min_tokens_in_entries)
        contact = extract_contact(text)

        names = {s.canonical_name for s in sections}
        if "experience" not in names:
            warnings.append("no experience section detected")
        if "education" not in names:
            warnings.append("no education section detected")
        if contact.email is None and contact.phone is None:
            warnings.append("no contact details (email or phone) detected")

        return ParsedResume(
            doc_id=doc_id,
            file_type=ex.file_type,  # type: ignore[arg-type]
            page_count=ex.page_count,
            page_count_estimated=ex.page_count_estimated,
            extracted_char_count=char_count,
            word_count=count_words(text),
            file_format_valid=valid,
            lines=lines,
            text=text,
            sections=sections,
            entities=entities,
            bullets=bullets,
            experience_entries=entries,
            contact=contact,
            fonts=ex.fonts,
            warnings=warnings,
        )
