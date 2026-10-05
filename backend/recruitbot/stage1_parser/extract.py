"""Text extraction (spec 6.1): PDF via pdfplumber, DOCX via python-docx. No OCR."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field

import docx
import pdfplumber
from docx.document import Document as DocxDocument
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

from ..config import ParserConfig
from ..text_utils import BULLET_GLYPHS, count_words

_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_STYLE_SUFFIX = re.compile(
    r"(?:[-,](?:Bold|Italic|BoldItalic|Oblique|BoldOblique|Regular|Roman|Light|LightItalic|Medium|"
    r"MediumItalic|Semibold|SemiBold|SemiboldItalic|Black|Heavy|Thin|Condensed|Book|It|Bd|BdIt))+$"
)
_MT_SUFFIX = re.compile(r"(?:PSMT|MT|PS)$")
# pdfminer emits "(cid:N)" for glyphs without a Unicode mapping. At the start of a line this is almost always
# a bullet or icon glyph, so it is rendered as "•"; elsewhere it is removed (B-Parser-4).
_CID_LEADING = re.compile(r"^\s*\(cid:\d+\)\s*")
_CID_ANY = re.compile(r"\(cid:\d+\)")


class UnsupportedFileError(ValueError):
    pass


@dataclass
class Extracted:
    file_type: str
    lines: list[str]  # raw lines in reading order (before normalization)
    page_count: int
    page_count_estimated: bool
    fonts: list[str]
    warnings: list[str] = field(default_factory=list)


def font_family(fontname: str) -> str:
    """'ABCDEF+Calibri-Bold' -> 'Calibri'; 'Arial-BoldMT' -> 'Arial'; 'TimesNewRomanPSMT' -> 'TimesNewRoman'."""
    name = _SUBSET_PREFIX.sub("", fontname.strip())
    for _ in range(3):
        before = name
        name = _MT_SUFFIX.sub("", name)
        name = _STYLE_SUFFIX.sub("", name)
        if name == before:
            break
    return name.strip(" -,")


# ------------------------------------------------------------------------------------------------ PDF


def _cluster_lines(words: list[dict], y_tol: float) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w["x0"])
    lines.sort(key=lambda ln: min(w["top"] for w in ln))
    return lines


def _line_text(line: list[dict]) -> str:
    return " ".join(w["text"] for w in line)


def _find_gap(words: list[dict], lines: list[list[dict]], width: float, cfg: ParserConfig):
    """Return (gap_start, gap_end) of a vertical empty band separating two text columns, or None."""
    if len(words) < 20 or width <= 0:
        return None
    n_bins = int(math.ceil(width))
    cover = [0] * (n_bins + 1)
    for line in lines:
        hit: set[int] = set()
        for w in line:
            hit.update(range(max(0, int(w["x0"])), min(n_bins, int(math.ceil(w["x1"]))) + 1))
        for b in hit:
            cover[b] += 1
    allowed = max(2, int(0.10 * len(lines)))  # a few full-width lines (name, contact) may cross the gap
    lo, hi = int(0.25 * width), int(0.75 * width)
    best, run_start = None, None
    for x in range(lo, hi + 1):
        if cover[x] <= allowed:
            run_start = x if run_start is None else run_start
            if best is None or (x - run_start) > (best[1] - best[0]):
                best = (run_start, x)
        else:
            run_start = None
    if best is None or (best[1] - best[0]) < cfg.column_gap_min_pts:
        return None
    gs, ge = best
    left = [w for w in words if w["x1"] <= gs]
    right = [w for w in words if w["x0"] >= ge]
    if min(len(left), len(right)) < cfg.column_min_share * len(words):
        return None
    lt, lb = min(w["top"] for w in left), max(w["bottom"] for w in left)
    rt, rb = min(w["top"] for w in right), max(w["bottom"] for w in right)
    overlap = max(0.0, min(lb, rb) - max(lt, rt))
    if overlap < cfg.column_min_vertical_overlap * min(lb - lt, rb - rt):
        return None
    return gs, ge


def _page_lines(page, cfg: ParserConfig) -> tuple[list[str], bool]:
    words = page.extract_words(x_tolerance=cfg.pdf_x_tolerance, y_tolerance=cfg.pdf_y_tolerance,
                               keep_blank_chars=False, use_text_flow=False)
    lines = _cluster_lines(words, cfg.pdf_y_tolerance)
    gap = _find_gap(words, lines, float(page.width), cfg)
    if gap is None:
        return [_line_text(ln) for ln in lines], False
    gs, ge = gap
    spanning = [ln for ln in lines if any(w["x0"] < ge and w["x1"] > gs for w in ln)]
    span_ids = {id(ln) for ln in spanning}
    rest = [w for ln in lines if id(ln) not in span_ids for w in ln]
    left = _cluster_lines([w for w in rest if w["x1"] <= gs], cfg.pdf_y_tolerance)
    right = _cluster_lines([w for w in rest if w["x0"] >= ge], cfg.pdf_y_tolerance)
    col_top = min([ln[0]["top"] for ln in left + right], default=0.0)
    head = [ln for ln in spanning if ln[0]["top"] < col_top]
    tail = [ln for ln in spanning if ln[0]["top"] >= col_top]
    ordered = head + left + right + tail
    return [_line_text(ln) for ln in ordered], True


def extract_pdf(data: bytes, cfg: ParserConfig) -> Extracted:
    lines: list[str] = []
    fonts: list[str] = []
    warnings: list[str] = []
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception as exc:  # pdfminer raises several unrelated types for corrupt files
        raise UnsupportedFileError(f"could not open PDF: {type(exc).__name__}") from exc
    with pdf:
        page_count = len(pdf.pages)
        two_col_pages = []
        for i, page in enumerate(pdf.pages, start=1):
            page_lines, two_col = _page_lines(page, cfg)
            lines.extend(page_lines)
            if two_col:
                two_col_pages.append(i)
            for ch in page.chars:
                fam = font_family(ch.get("fontname") or "")
                if fam and fam not in fonts:
                    fonts.append(fam)
    unmapped = sum(len(_CID_ANY.findall(line)) for line in lines)
    if unmapped:
        warnings.append(f"{unmapped} PDF glyph(s) had no Unicode mapping; a leading one is read as a bullet")
        lines = [_CID_ANY.sub("", _CID_LEADING.sub("• ", line)) for line in lines]
    if two_col_pages:
        warnings.append(f"two-column layout detected on page(s) {two_col_pages}: read left column, then right")
    return Extracted("pdf", lines, page_count, False, fonts, warnings)


# ----------------------------------------------------------------------------------------------- DOCX


def _iter_blocks(parent):
    """Paragraphs and tables in document order (python-docx recipe)."""
    if isinstance(parent, DocxDocument):
        elm = parent.element.body
    elif isinstance(parent, _Cell):
        elm = parent._tc
    else:  # pragma: no cover - defensive
        raise TypeError(type(parent))
    for child in elm.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, parent)
        elif tag == "tbl":
            yield Table(child, parent)


def _style_font(style) -> str | None:
    while style is not None:
        if style.font is not None and style.font.name:
            return style.font.name
        style = style.base_style
    return None


def _is_list_paragraph(p: Paragraph) -> bool:
    ppr = p._p.pPr
    if ppr is not None and ppr.numPr is not None:
        return True
    name = (p.style.name if p.style is not None else "") or ""
    return name.lower().startswith("list")


def _paragraph_lines(p: Paragraph, fonts: list[str]) -> list[str]:
    for run in p.runs:
        name = run.font.name or _style_font(p.style)
        if name:
            fam = font_family(name)
            if fam and fam not in fonts:
                fonts.append(fam)
    text = p.text
    out = []
    for i, part in enumerate(text.split("\n")):  # soft line breaks
        if i == 0 and _is_list_paragraph(p) and part.strip() and part.lstrip()[:1] not in BULLET_GLYPHS:
            part = "• " + part  # the list marker is rendered by Word, not stored in the text
        out.append(part)
    return out


def _walk(parent, lines: list[str], fonts: list[str]) -> None:
    for block in _iter_blocks(parent):
        if isinstance(block, Paragraph):
            lines.extend(_paragraph_lines(block, fonts))
        else:
            for row in block.rows:
                seen: set[int] = set()
                for cell in row.cells:
                    if id(cell._tc) in seen:  # merged cells repeat
                        continue
                    seen.add(id(cell._tc))
                    _walk(cell, lines, fonts)


def extract_docx(data: bytes, cfg: ParserConfig) -> Extracted:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types for corrupt files
        raise UnsupportedFileError(f"could not open DOCX: {type(exc).__name__}") from exc
    lines: list[str] = []
    fonts: list[str] = []
    _walk(document, lines, fonts)
    words = sum(count_words(line) for line in lines)
    pages = math.ceil(words / cfg.docx_words_per_page)
    warnings = [f"page count is an estimate for DOCX: ceil({words} words / {cfg.docx_words_per_page}) = {pages}"]
    return Extracted("docx", lines, pages, True, fonts, warnings)


def extract(data: bytes, filename: str, cfg: ParserConfig) -> Extracted:
    name = filename.lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        return extract_pdf(data, cfg)
    if name.endswith(".docx"):
        return extract_docx(data, cfg)
    raise UnsupportedFileError("only .pdf and .docx files are supported")
