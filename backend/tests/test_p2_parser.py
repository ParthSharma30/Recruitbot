"""Phase P2: Stage 1 parser (spec Section 6) + Section 16 TSR tests."""

from __future__ import annotations

import io
import json

import docx
import pytest
import spacy
from spacy.tokens import Span

from recruitbot.lexicons import load_headers, load_jsonl, load_lines
from recruitbot.nlp import get_nlp, skill_patterns
from recruitbot.stage1_parser.entities import extract_entities, line_starts
from recruitbot.stage1_parser.extract import UnsupportedFileError, extract, font_family
from recruitbot.stage1_parser.headers import HeaderDetector, HeaderDictionary, is_header_eligible
from recruitbot.stage1_parser.normalize import normalize_lines
from recruitbot.stage1_parser.parser import ResumeParser, extract_contact
from recruitbot.text_utils import (
    count_words,
    find_dates,
    is_date_only,
    is_glyph_bullet,
    strip_bullet,
    tsr,
    tsr_tokens,
)

CANONICAL = {"contact", "summary", "objective", "experience", "education", "skills", "projects",
             "certifications", "awards", "publications", "volunteering", "leadership", "activities",
             "languages", "interests", "references", "coursework", "research", "achievements", "training"}

# ---------------------------------------------------------------- Section 16: TSR


def test_tsr_exact():
    assert tsr("EXPERIENCE", "experience") == 100.0


def test_tsr_partial_not_a_header_at_85():
    assert tsr("Work Experience", "experience") == pytest.approx(66.6667, abs=1e-4)
    detector = HeaderDetector(HeaderDictionary((("experience", "experience"),)), 85, 6)
    assert detector.match("Work Experience") is None


def test_tsr_empty():
    assert tsr("", "skills") == 0.0
    assert tsr("", "") == 0.0


def test_tsr_is_multiset_dice():
    assert tsr("skills skills", "skills") == pytest.approx(2 * 1 / 3 * 100)
    assert tsr("Skills & Tools", "tools & skills") == 100.0
    assert tsr_tokens("C++ & C#, ML/AI 2024") == ["c++", "&", "c#", "ml", "ai", "2024"]


# ---------------------------------------------------------------- header dictionary


def test_header_dictionary_has_exactly_112_unique_entries(cfg):
    entries = load_headers(str(cfg.path(cfg.parser.header_dictionary)))
    assert len(entries) == 112
    assert len({h for h, _ in entries}) == 112
    assert {c for _, c in entries} <= CANONICAL
    norms = {h for h, _ in entries}
    for variant in ["professional experience", "work history", "employment history", "relevant experience",
                    "technical skills", "core competencies", "academic background", "personal projects"]:
        assert variant in norms


def test_header_eligibility():
    assert is_header_eligible("Technical Skills", 6)
    assert not is_header_eligible("one two three four five six seven", 6)
    assert not is_header_eligible("• Skills", 6)
    assert not is_header_eligible("skills@example.com", 6)
    assert not is_header_eligible("Experience 2020", 6)
    assert not is_header_eligible("   ", 6)


def test_segment_contact_before_first_header(cfg):
    det = HeaderDetector(HeaderDictionary.from_yaml(str(cfg.path(cfg.parser.header_dictionary))), 85, 6)
    lines = ["Jane Synthetic", "jane@example.com", "Work Experience", "• Did things", "SKILLS:", "Python"]
    secs = det.segment(lines)
    assert [(s.canonical_name, s.start_line, s.end_line) for s in secs] == [
        ("contact", 0, 1), ("experience", 2, 3), ("skills", 4, 5)]
    assert secs[1].text == "• Did things" and secs[2].header_score == 100.0
    assert det.segment(["Skills", "Python"])[0].canonical_name == "skills"  # no implicit contact section


def test_sigma_tie_breaks_in_dictionary_order():
    d = HeaderDictionary((("skills", "skills"), ("skills", "training")))
    assert d.sigma("Skills").canonical == "skills"


# ---------------------------------------------------------------- lexicons


def test_skills_lexicon_size_and_format(cfg):
    skills = load_lines(str(cfg.path(cfg.parser.skills_lexicon)))
    assert len(skills) >= 1500
    assert len(set(skills)) == len(skills)
    assert all(s == s.lower() and s == s.strip() for s in skills)
    assert {"python", "machine learning", "c++", "ci/cd", "communication"} <= set(skills)


def test_company_gazetteer_size(cfg):
    companies = load_lines(str(cfg.path(cfg.parser.company_gazetteer)))
    assert len(companies) >= 500
    assert {"infosys", "tata consultancy services", "flipkart", "google"} <= set(companies)


def test_degree_patterns_are_valid_jsonl(cfg):
    rows = load_jsonl(str(cfg.path(cfg.parser.degree_patterns)))
    assert rows and all(r["label"] == "DEGREE" for r in rows)
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", config={"validate": True})
    ruler.add_patterns([dict(r) for r in rows])  # raises on an invalid pattern


def _ruler_only_nlp(cfg):
    """Tokenizer + the same entity_ruler patterns, without the transformer (fast)."""
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", config={"validate": True})
    ruler.add_patterns(skill_patterns(nlp, load_lines(str(cfg.path(cfg.parser.skills_lexicon))))
                       + [dict(r) for r in load_jsonl(str(cfg.path(cfg.parser.degree_patterns)))])
    return nlp


DEGREE_POSITIVE = ["B.Tech", "BTech", "B. Tech", "B.Tech.", "B.E.", "B.E", "BE", "B.Sc.", "B.Sc", "BSc",
                   "B.S.", "BS", "B.A.", "BA", "BBA", "B.B.A.", "M.Tech", "MTech", "M.Sc.", "MSc", "M.S.", "MS",
                   "M.A.", "MA", "MBA", "M.B.A.", "MCA", "M.C.A.", "Ph.D.", "Ph.D", "PhD", "Ph. D.", "B.Com",
                   "M.Com", "BCA", "LLB", "MBBS"]


@pytest.mark.parametrize("degree", DEGREE_POSITIVE)
def test_degree_dotted_and_undotted(cfg, degree):
    nlp = _ruler_only_nlp(cfg)
    doc = nlp(f"Earned a {degree} in 2019")
    labels = [(e.text, e.label_) for e in doc.ents]
    assert any(lbl == "DEGREE" and txt.replace(" ", "").rstrip(".") == degree.replace(" ", "").rstrip(".")
               for txt, lbl in labels), labels


@pytest.mark.parametrize("sentence,expected", [
    ("Bachelor of Technology in Computer Science", "Bachelor of Technology"),
    ("Master of Science in Data Science", "Master of Science"),
    ("Doctor of Philosophy in Physics", "Doctor of Philosophy"),
    ("Bachelor's degree in commerce", "Bachelor's degree"),
    ("Associate degree in nursing", "Associate degree"),
    ("Associate of Arts", "Associate of Arts"),
    ("Diploma in Mechanical Engineering", "Diploma in Mechanical Engineering"),
    ("BACHELOR OF ENGINEERING", "BACHELOR OF ENGINEERING"),
])
def test_degree_full_forms(cfg, sentence, expected):
    doc = _ruler_only_nlp(cfg)(sentence)
    assert expected in [e.text for e in doc.ents if e.label_ == "DEGREE"]


@pytest.mark.parametrize("sentence", ["I will be there", "latency under 200 ms", "a ba ma story",
                                      "Associate Engineer at Wipro", "me and my team"])
def test_degree_no_false_positives_on_common_words(cfg, sentence):
    doc = _ruler_only_nlp(cfg)(sentence)
    assert [e.text for e in doc.ents if e.label_ == "DEGREE"] == []


def test_skill_patterns_multiword_and_punctuated(cfg):
    doc = _ruler_only_nlp(cfg)("Used C++, C#, CI/CD, Node.js and Machine Learning daily")
    skills = [e.text for e in doc.ents if e.label_ == "SKILL"]
    assert {"C++", "C#", "CI/CD", "Node.js", "Machine Learning"} <= set(skills)


# ---------------------------------------------------------------- text helpers


def test_bullet_glyphs():
    for line in ["• a", "· a", "- a", "– a", "— a", "* a", "▪ a", "● a", "○ a", "◦ a", "➢ a", "► a", "✓ a",
                 "1. a", "2) a"]:
        assert is_glyph_bullet(line), line
        assert strip_bullet(line) == "a"
    assert not is_glyph_bullet("3.5 GPA")
    assert not is_glyph_bullet("Python")


def test_dates_and_date_only():
    assert [m.group(0) for m in find_dates("Jan 2020 – Present, 03/2019, 2018")] == ["Jan 2020", "03/2019", "2018"]
    assert is_date_only("Jan 2020 – Present")
    assert is_date_only("2015 - 2019")
    assert not is_date_only("Built APIs in 2019")


def test_font_family_normalization():
    assert font_family("ABCDEF+Calibri-Bold") == "Calibri"
    assert font_family("Arial-BoldMT") == "Arial"
    assert font_family("ArialMT") == "Arial"
    assert font_family("TimesNewRomanPSMT") == "TimesNewRoman"
    assert font_family("Helvetica,Bold") == "Helvetica"
    assert font_family("QWERTY+Georgia-Italic") == "Georgia"


def test_normalize_merges_wrapped_bullet_lines():
    lines = ["• Built a system that", "processed data", "• Second bullet.", "next line", "EDUCATION"]
    out = normalize_lines(lines, is_header=lambda line: line == "EDUCATION")
    assert out == ["• Built a system that processed data", "• Second bullet.", "next line", "EDUCATION"]


def test_normalize_never_merges_header_or_dated_line():
    out = normalize_lines(["• Did a thing", "EDUCATION", "• Another", "Engineer | Acme | Jan 2020"],
                          is_header=lambda line: line == "EDUCATION")
    assert out == ["• Did a thing", "EDUCATION", "• Another", "Engineer | Acme | Jan 2020"]


def test_normalize_nfkc_and_whitespace():
    assert normalize_lines(["  ﬁnance\t\tteam  ", "", "   "], is_header=lambda line: False) == ["finance team"]


def test_contact_extraction():
    c = extract_contact("Jane\njane.doe@example.com | +91 98765 43210\ngithub.com/jane | https://jane.dev\n2019 - 2021")
    assert c.email == "jane.doe@example.com" and c.phone == "+91 98765 43210"
    assert c.links == ["github.com/jane", "https://jane.dev"]
    assert extract_contact("2015 - 2019").phone is None


def test_word_count():
    assert count_words("I'm a B.Tech grad, 2019!") == 6


# ---------------------------------------------------------------- extraction


def test_unsupported_file_type(cfg):
    with pytest.raises(UnsupportedFileError):
        extract(b"hello", "resume.txt", cfg.parser)
    with pytest.raises(UnsupportedFileError):
        extract(b"not a docx", "resume.docx", cfg.parser)
    with pytest.raises(UnsupportedFileError):
        extract(b"%PDF-1.4 broken", "resume.pdf", cfg.parser)


def test_docx_tables_and_lists_in_document_order(cfg):
    d = docx.Document()
    d.add_paragraph("Before table")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "Left cell"
    t.cell(0, 1).text = "Right cell"
    d.add_paragraph("A listed achievement", style="List Bullet")
    buf = io.BytesIO()
    d.save(buf)
    ex = extract(buf.getvalue(), "x.docx", cfg.parser)
    assert ex.lines == ["Before table", "Left cell", "Right cell", "• A listed achievement"]
    assert ex.page_count == 1 and ex.page_count_estimated
    assert any("estimate" in w for w in ex.warnings)


def test_pdf_two_column_reading_order(cfg, fixtures_dir):
    data = (fixtures_dir / "synthetic_resume_02_two_column.pdf").read_bytes()
    ex = extract(data, "x.pdf", cfg.parser)
    joined = list(ex.lines)
    assert joined[0] == "Synthetic Candidate Two"
    assert joined.index("SKILLS") < joined.index("LANGUAGES") < joined.index("EXPERIENCE")
    assert any("two-column" in w for w in ex.warnings)


def test_scanned_pdf_marked_invalid_without_ocr(cfg, fixtures_dir):
    data = (fixtures_dir / "synthetic_resume_03_scanned.pdf").read_bytes()
    ex = extract(data, "scan.pdf", cfg.parser)
    assert sum(len(line.replace(" ", "")) for line in ex.lines) < cfg.parser.min_text_chars_for_valid_pdf


# ---------------------------------------------------------------- entity pass (no model needed)


def test_entity_label_mapping_and_gazetteer_promotion():
    nlp = spacy.blank("en")
    lines = ["EXPERIENCE", "Engineer at Infosys in Pune", "Visited Paris on Monday"]
    text = "\n".join(lines)
    doc = nlp(text)

    def span(word, label):
        start = text.index(word)
        return doc.char_span(start, start + len(word), label=label)

    doc.ents = [span("Infosys", "GPE"), span("Pune", "LOC"), span("Paris", "GPE"), span("Monday", "DATE")]
    extra = Span(doc, 0, 1, label="CARDINAL")  # discarded label
    assert extra.label_ == "CARDINAL"
    ents = extract_entities(doc, line_starts(lines), ["experience", "experience", "experience"],
                            frozenset({"infosys"}))
    got = {(e.text, e.label, e.source) for e in ents}
    assert ("Infosys", "ORG", "gazetteer_promotion") in got
    assert ("Pune", "GPE", "spacy_ner") in got
    assert ("Paris", "GPE", "spacy_ner") in got  # not in gazetteer: stays GPE
    assert ("Monday", "DATE", "spacy_ner") in got


# ---------------------------------------------------------------- full parser (real en_core_web_trf)


@pytest.fixture(scope="module")
def parser(cfg):
    return ResumeParser(cfg, get_nlp(cfg))


@pytest.mark.models
def test_pdf_and_docx_produce_identical_section_sets(parser, fixtures_dir):
    pdf = parser.parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "synthetic_resume_01.pdf")
    dx = parser.parse((fixtures_dir / "synthetic_resume_01.docx").read_bytes(), "synthetic_resume_01.docx")
    assert {s.canonical_name for s in pdf.sections} == {s.canonical_name for s in dx.sections} == {
        "contact", "summary", "experience", "education", "skills", "projects", "certifications"}
    assert [b.text for b in pdf.bullets] == [b.text for b in dx.bullets]
    assert pdf.file_type == "pdf" and dx.file_type == "docx"
    assert pdf.fonts == ["Helvetica"] and dx.fonts == ["Calibri"]


@pytest.mark.models
def test_fixture_parse_details(parser, fixtures_dir):
    r = parser.parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "synthetic_resume_01.pdf")
    assert r.file_format_valid and r.page_count == 1 and not r.page_count_estimated
    assert r.contact.email == "synthetic.candidate01@example.com"
    assert [(e.title, e.company, e.dates) for e in r.experience_entries] == [
        ("Software Engineer", "Infosys", ["Jan 2021", "Present"]),
        ("Associate Engineer", "Wipro", ["Jul 2019", "Dec 2020"]),
    ]
    assert [len(e.bullet_ids) for e in r.experience_entries] == [3, 2]
    exp_bullets = [b for b in r.bullets if b.section == "experience"]
    assert len(exp_bullets) == 5 and exp_bullets[0].text.startswith("Developed Python microservices")
    assert [b.section for b in r.bullets].count("projects") == 1
    labels = {e.label for e in r.entities}
    assert {"ORG", "DATE", "SKILL", "DEGREE"} <= labels
    assert labels <= {"ORG", "DATE", "GPE", "PERSON", "SKILL", "DEGREE"}
    skill_texts = {e.text for e in r.entities if e.label == "SKILL"}
    assert {"Python", "Django", "Kubernetes", "FAISS"} <= skill_texts
    assert all(e.source == "entity_ruler" for e in r.entities if e.label in ("SKILL", "DEGREE"))
    for e in r.entities:
        assert r.text[e.start_char:e.end_char] == e.text
    assert r.warnings == [f"{len(r.bullets)} PDF glyph(s) had no Unicode mapping; a leading one is read as a bullet"]
    json.dumps(r.model_dump())


@pytest.mark.models
def test_two_column_and_scanned_parse(parser, fixtures_dir):
    two = parser.parse((fixtures_dir / "synthetic_resume_02_two_column.pdf").read_bytes(), "two.pdf")
    assert [s.canonical_name for s in two.sections] == ["contact", "skills", "education", "languages", "experience"]
    first, second = two.experience_entries
    assert (first.title, first.company) == ("Data Analyst", "Flipkart")
    # en_core_web_trf tags "Swiggy" as PERSON here, so no ORG is found for the second entry; the spec only
    # promotes GPE (not PERSON) via the gazetteer, so the company stays unknown rather than guessed.
    assert second.title.startswith("Junior Analyst") and second.dates == ["Jun 2018", "Feb 2019"]
    assert [len(e.bullet_ids) for e in two.experience_entries] == [3, 2]
    scan = parser.parse((fixtures_dir / "synthetic_resume_03_scanned.pdf").read_bytes(), "scan.pdf")
    assert scan.file_format_valid is False
    assert any("scanned or unreadable" in w for w in scan.warnings)
    for missing in ["no experience section", "no education section", "no contact details"]:
        assert any(missing in w for w in scan.warnings)
