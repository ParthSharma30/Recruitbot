"""De-identification for rating packets (addendum 12.4).

Resumes: PERSON entities of the contact section and every exact (case-insensitive) re-occurrence of those names,
e-mail addresses, phone numbers, URLs (LinkedIn, GitHub, portfolio) and contact-section address lines are replaced
by ``[REDACTED]``. Remaining occurrences of the participant's individual name tokens (e.g. a first name inside a
project title) are NOT guessed away: they are listed for manual review, and the packet is held back until a human
marks it reviewed. The redacted text is rendered to a new plain PDF (photos and the original text layer are never
distributed) with sections and bullets preserved and all document metadata cleared.

Interview answers: e-mails, phone numbers, URLs and the participant's own name are redacted; company and college
names stay (they are content).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from recruitbot.schemas import ParsedResume
from recruitbot.text_utils import EMAIL_RE, LINK_RE, find_phones, is_glyph_bullet, strip_bullet

REDACTED = "[REDACTED]"
# Street-address cues for contact-section lines (Indian and international formats) or a 6-digit PIN / ZIP code.
ADDRESS_RE = re.compile(
    r"\b(?:street|st\.|road|rd\.?|lane|avenue|ave\.?|nagar|sector|colony|apartment|apt\.?|flat|house\s+no|"
    r"h\.?\s?no\.?|block|floor|layout|cross|marg|chowk|plot|po box)\b|\b\d{6}\b|\b\d{5}(?:-\d{4})?\b",
    re.IGNORECASE)
_WEB = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|in|io|dev|me|org|net|co|ai|app|site|xyz)(?:/[^\s,;|]*)?",
                  re.IGNORECASE)


@dataclass
class RedactionResult:
    text: str
    names: list[str]
    remaining_name_tokens: list[dict] = field(default_factory=list)  # {token, line, context}
    counts: dict[str, int] = field(default_factory=dict)


def participant_names(parsed: ParsedResume) -> list[str]:
    names = []
    for e in sorted(parsed.entities, key=lambda e: e.start_char):
        if e.label == "PERSON" and e.section == "contact" and e.text.strip() not in names:
            names.append(e.text.strip())
    return names


def _sub_count(pattern: re.Pattern[str] | str, text: str, flags: int = 0) -> tuple[str, int]:
    return re.subn(pattern, REDACTED, text, flags=flags)


def redact_identifiers(text: str, names: list[str]) -> tuple[str, dict[str, int]]:
    """E-mails, URLs, phones and the given full names (exact, case-insensitive, whole-word)."""
    counts: dict[str, int] = {}
    text, counts["email"] = _sub_count(EMAIL_RE, text)
    text, n_link = _sub_count(LINK_RE, text)
    text, n_web = _sub_count(_WEB, text)
    counts["url"] = n_link + n_web
    phones = 0
    for m in reversed(find_phones(text)):
        text = text[:m.start()] + REDACTED + text[m.end():]
        phones += 1
    counts["phone"] = phones
    n_names = 0
    for name in sorted(names, key=len, reverse=True):
        pattern = r"(?<![A-Za-z])" + r"\s+".join(re.escape(p) for p in name.split()) + r"(?![A-Za-z])"
        text, k = _sub_count(pattern, text, re.IGNORECASE)
        n_names += k
    counts["name"] = n_names
    return text, counts


def name_tokens(names: list[str]) -> list[str]:
    return sorted({t for n in names for t in re.findall(r"[A-Za-z]+", n) if len(t) >= 2})


def find_name_tokens(text: str, tokens: list[str]) -> list[dict]:
    rows = []
    for i, line in enumerate(text.split("\n")):
        for tok in tokens:
            for m in re.finditer(r"(?<![A-Za-z])" + re.escape(tok) + r"(?![A-Za-z])", line, re.IGNORECASE):
                rows.append({"token": tok, "line": i, "context": line.strip(), "match": m.group(0)})
    return rows


def redact_resume(parsed: ParsedResume) -> RedactionResult:
    lines = list(parsed.lines)
    contact_lines = {i for s in parsed.sections if s.canonical_name == "contact"
                     for i in range(s.start_line, s.end_line + 1)}
    n_addr = 0
    for i in sorted(contact_lines):
        # look for address cues only after e-mails, URLs and phones are removed (phone digit groups look like ZIPs)
        probe = redact_identifiers(lines[i], [])[0].replace(REDACTED, " ")
        if ADDRESS_RE.search(probe):
            lines[i] = REDACTED
            n_addr += 1
    names = participant_names(parsed)
    text, counts = redact_identifiers("\n".join(lines), names)
    counts["address_line"] = n_addr
    return RedactionResult(text=text, names=names, remaining_name_tokens=find_name_tokens(text, name_tokens(names)),
                           counts=counts)


def redact_answer(answer: str, names: list[str]) -> str:
    return redact_identifiers(answer, names)[0]


def render_pdf(redacted_text: str, parsed: ParsedResume) -> bytes:
    """A new plain PDF from the redacted text: section headers bold, bullets kept, metadata cleared."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=13)
    head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=11, spaceBefore=6, spaceAfter=2)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)
    header_lines = {s.start_line for s in parsed.sections if s.raw_header}
    flow = []
    for i, line in enumerate(redacted_text.split("\n")):
        if not line.strip():
            flow.append(Spacer(1, 4))
        elif i in header_lines:
            flow.append(Paragraph(escape(line), head))
        elif is_glyph_bullet(line):
            flow.append(Paragraph(escape(strip_bullet(line)), bullet, bulletText="•"))
        else:
            flow.append(Paragraph(escape(line), body))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title="", author="", subject="", creator="", producer="",
                            keywords="", invariant=1)
    doc.build(flow)
    return buf.getvalue()
