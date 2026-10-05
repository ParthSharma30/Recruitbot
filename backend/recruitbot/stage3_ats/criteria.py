"""The 18 ATS criteria, exactly as defined in spec 8.2.

Each criterion is a pure function of ``ATSInputs`` returning (raw_value, x, evidence). The scorer attaches
id/name/category/type/weight. ``evidence`` is the observable explanation of the computed value.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import textstat

from ..config import ATSConfig, ParserConfig
from ..schemas import ParsedResume
from ..text_utils import DATE_RE, EMAIL_RE, MONTHS_ABBR, MONTHS_FULL, count_words, find_phones, tsr
from .keywords import apply_synonyms, kappa, term_in_text
from .metrics_regex import MetricMatch

Result = tuple[float | None, float, str]


@dataclass
class BulletFeatures:
    text: str
    metrics: list[MetricMatch]
    first_lemma: str  # lemma of the first token (lower-cased)
    lowers: set[str]  # lower-cased token texts
    lemmas: set[str]  # lower-cased token lemmas
    passive: bool  # contains a token with dep auxpass or nsubjpass
    token_seqs: list[list[str]] = field(default_factory=list)  # for K4 term location


@dataclass
class ATSInputs:
    parsed: ParsedResume
    bullets: list[BulletFeatures]  # experience + project bullets
    job_title: str | None
    resume_titles: list[str]
    K_JD: set[str]
    K_res: set[str]
    synonyms: dict[str, str]
    action_verbs: frozenset[str]
    impact_verbs: frozenset[str]


def _ratio(n: int, d: int) -> float:
    return n / d if d else 0.0


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


# ---------------------------------------------------------------------------------------------- formatting


def f1_section_order(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    p = inp.parsed
    head = "\n".join(p.lines[: pc.contact_lines_window])
    checks: list[tuple[str, bool]] = [
        (f"email or phone in the first {pc.contact_lines_window} lines",
         bool(EMAIL_RE.search(head) or find_phones(head))),
        ("experience section present", any(s.canonical_name == "experience" for s in p.sections)),
        ("education section present", any(s.canonical_name == "education" for s in p.sections)),
    ]
    summary = [s.start_line for s in p.sections if s.canonical_name in ("summary", "objective")]
    if summary:
        later = [s.start_line for s in p.sections if s.canonical_name in ("experience", "education")]
        checks.append(("summary/objective precedes experience and education",
                       all(min(summary) < x for x in later)))
    passed = sum(ok for _, ok in checks)
    detail = "; ".join(f"{name}: {'yes' if ok else 'no'}" for name, ok in checks)
    return float(passed), passed / len(checks), f"{passed} of {len(checks)} checks passed ({detail})"


def classify_dates(text: str) -> list[str]:
    """Each date mention -> 'Mon YYYY' | 'Month YYYY' | 'MM/YYYY' | 'YYYY'. 'Present' is ignored.
    'May' is both an abbreviation and a full name; it is assigned to whichever of the two is otherwise more
    frequent (ties -> 'Mon YYYY')."""
    labels: list[str] = []
    ambiguous = 0
    full = set(MONTHS_FULL) - set(MONTHS_ABBR)
    for m in DATE_RE.finditer(text):
        if m.group("month"):
            month = m.group("month").lower().rstrip(".")
            if month == "may":
                ambiguous += 1
            elif month in full:
                labels.append("Month YYYY")
            else:
                labels.append("Mon YYYY")
        elif m.group("mm"):
            labels.append("MM/YYYY")
        else:
            labels.append("YYYY")
    if ambiguous:
        counts = Counter(labels)
        target = "Month YYYY" if counts["Month YYYY"] > counts["Mon YYYY"] else "Mon YYYY"
        labels += [target] * ambiguous
    return labels


def f2_date_consistency(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    labels = classify_dates(inp.parsed.text)
    if len(labels) < 2:
        return None, 1.0, f"note: only {len(labels)} classifiable date(s); fewer than 2, so x = 1"
    fmt, n = Counter(labels).most_common(1)[0]
    return n / len(labels), n / len(labels), f"{n} of {len(labels)} dates use the dominant format '{fmt}'"


def f3_file_format(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    p = inp.parsed
    if p.file_type == "docx":
        return 1.0, 1.0, "DOCX file"
    ok = p.extracted_char_count >= pc.min_text_chars_for_valid_pdf
    return (1.0 if ok else 0.0), (1.0 if ok else 0.0), (
        f"PDF with {p.extracted_char_count} extractable characters "
        f"({'>=' if ok else '<'} {pc.min_text_chars_for_valid_pdf})")


def f4_page_length(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    p = inp.parsed
    if p.word_count < cfg.min_words:
        return float(p.word_count), 0.0, f"{p.word_count} words (< {cfg.min_words})"
    if p.file_type == "pdf":
        pages = p.page_count
        lo, hi = cfg.pdf_pages_full
        hlo, hhi = cfg.pdf_pages_half
        x = 1.0 if lo <= pages <= hi else 0.5 if hlo <= pages <= hhi else 0.0
        return float(pages), x, f"{pages} PDF page(s)"
    words = p.word_count
    lo, hi = cfg.docx_words_full
    hlo, hhi = cfg.docx_words_half
    x = 1.0 if lo <= words <= hi else 0.5 if hlo <= words <= hhi else 0.0
    return float(words), x, f"{words} words in the DOCX"


def f5_font_uniformity(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    fonts = inp.parsed.fonts
    if not fonts:
        return None, 1.0, "warning: no font information available, so x = 1"
    n = len(fonts)
    x = 1.0 if n <= cfg.fonts_full_max else 0.5 if n == cfg.fonts_half else 0.0
    return float(n), x, f"{n} distinct font famil{'y' if n == 1 else 'ies'}: {', '.join(fonts)}"


# ---------------------------------------------------------------------------------------------- keyword


def k1_jd_coverage(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    value, matched = kappa(inp.K_JD, inp.K_res)
    return value, value, f"{len(matched)} of {len(inp.K_JD)} JD keywords found in the resume"


def k2_synonym_coverage(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    jd = {apply_synonyms(t, inp.synonyms) for t in inp.K_JD}
    res = {apply_synonyms(t, inp.synonyms) for t in inp.K_res}
    value, matched = kappa(jd, res)
    return value, value, f"{len(matched)} of {len(jd)} synonym-normalized JD keywords found in the resume"


def k3_title_match(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    if not inp.job_title:
        return None, 0.0, "no job title given and no JD line of 8 tokens or fewer to use as one"
    if not inp.resume_titles:
        return None, 0.0, f"no resume titles found to compare with '{inp.job_title}'"
    best = max(inp.resume_titles, key=lambda t: tsr(inp.job_title or "", t))
    score = tsr(inp.job_title, best)
    return score, score / 100.0, f"best title match '{best}' vs '{inp.job_title}': TSR {score:.1f}"


def k4_evidence_placement(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    matched = inp.K_JD & inp.K_res
    if not matched:
        return 0.0, 0.0, "no JD keywords matched, so x = 0"
    placed = [t for t in matched if any(term_in_text(t, b.text.lower(), b.token_seqs) for b in inp.bullets)]
    x = len(placed) / len(matched)
    return x, x, f"{len(placed)} of {len(matched)} matched keywords appear in an experience or project bullet"


# ---------------------------------------------------------------------------------------------- achievement


def _bullet_ratio(inp: ATSInputs, pred: Callable[[BulletFeatures], bool], what: str) -> Result:
    n = len(inp.bullets)
    if n == 0:
        return 0.0, 0.0, "no experience or project bullets, so x = 0"
    k = sum(1 for b in inp.bullets if pred(b))
    return k / n, k / n, f"{k} of {n} bullets {what}"


def _has_impact_verb(b: BulletFeatures, impact: frozenset[str]) -> bool:
    return bool((b.lowers | b.lemmas) & impact)


def p1_metric_bullets(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    return _bullet_ratio(inp, lambda b: bool(b.metrics), "contain a metric")


def p2_impact_ratio(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    return _bullet_ratio(inp, lambda b: bool(b.metrics) and _has_impact_verb(b, inp.impact_verbs),
                         "contain an impact verb and a metric")


def p3_result_verb_pairing(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    return _bullet_ratio(inp, lambda b: bool(b.metrics) and b.first_lemma in inp.action_verbs,
                         "start with an action verb and contain a metric")


def p4_quantified_count(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    v = sum(1 for b in inp.bullets if b.metrics)
    return float(v), min(1.0, v / cfg.mu_v), f"{v} bullet(s) with a metric (target {cfg.mu_v:g})"


def p5_scope_indicators(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    return _bullet_ratio(inp, lambda b: any(m.kind == "plain_quantity" for m in b.metrics),
                         "contain a quantity paired with a scale noun")


# ---------------------------------------------------------------------------------------------- language


def l1_action_verbs(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    v = sum(1 for b in inp.bullets if b.first_lemma in inp.action_verbs)
    return float(v), min(1.0, v / cfg.mu_v), f"{v} bullet(s) start with an action verb (target {cfg.mu_v:g})"


def l2_passive_voice(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    n = len(inp.bullets)
    if n == 0:
        return 0.0, 0.0, "no experience or project bullets, so x = 0"
    k = sum(1 for b in inp.bullets if b.passive)
    return k / n, 1.0 - k / n, f"{k} of {n} bullets use the passive voice"


def l3_sentence_length(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    lo, hi = cfg.sentence_length_range
    return _bullet_ratio(inp, lambda b: lo <= count_words(b.text) <= hi, f"have {lo}–{hi} tokens")


def readability_text(bullets: list[BulletFeatures]) -> str:
    """All bullets joined with '. ' (each bullet's own trailing . ; : is removed first to avoid '..')."""
    return ". ".join(b.text.rstrip(" .;:") for b in bullets)


def l4_readability(inp: ATSInputs, cfg: ATSConfig, pc: ParserConfig) -> Result:
    if not inp.bullets:
        return None, 0.0, "no experience or project bullets, so x = 0"
    fre = float(textstat.flesch_reading_ease(readability_text(inp.bullets)))
    lo, hi = cfg.readability_fre_range
    x = _clip01((fre - lo) / (hi - lo))
    return fre, x, f"Flesch reading ease {fre:.1f} (scaled from {lo:g}–{hi:g})"


# ---------------------------------------------------------------------------------------------- registry

CRITERIA: list[tuple[str, str, str, str, Callable[[ATSInputs, ATSConfig, ParserConfig], Result]]] = [
    ("F1", "Section order", "formatting", "ratio", f1_section_order),
    ("F2", "Date consistency", "formatting", "ratio", f2_date_consistency),
    ("F3", "File format", "formatting", "binary", f3_file_format),
    ("F4", "Page length", "formatting", "ratio", f4_page_length),
    ("F5", "Font uniformity", "formatting", "ratio", f5_font_uniformity),
    ("K1", "JD coverage κ", "keyword", "ratio", k1_jd_coverage),
    ("K2", "Synonym-normalized coverage", "keyword", "ratio", k2_synonym_coverage),
    ("K3", "Title match", "keyword", "ratio", k3_title_match),
    ("K4", "Evidence placement", "keyword", "ratio", k4_evidence_placement),
    ("P1", "Metric bullets", "achievement", "ratio", p1_metric_bullets),
    ("P2", "Impact ratio", "achievement", "ratio", p2_impact_ratio),
    ("P3", "Result-verb pairing", "achievement", "ratio", p3_result_verb_pairing),
    ("P4", "Quantified achievement count", "achievement", "count", p4_quantified_count),
    ("P5", "Scope indicators", "achievement", "ratio", p5_scope_indicators),
    ("L1", "Action verbs", "language", "count", l1_action_verbs),
    ("L2", "Passive-voice rate", "language", "ratio", l2_passive_voice),
    ("L3", "Sentence length", "language", "ratio", l3_sentence_length),
    ("L4", "Readability", "language", "ratio", l4_readability),
]
