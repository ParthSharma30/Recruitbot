"""Phase P12.4: rating-packet de-identification."""

from __future__ import annotations

import io
import json

import pandas as pd
import pdfplumber
import pytest
from synthetic_eval_data import write_docx_resume

from eval import redaction as R
from eval import study_tools as T
from eval.common import DataMissingError
from recruitbot.schemas import Entity, ParsedResume, Section

# Synthetic resume: the name appears in the contact section, in the summary, and (first name only) in a project title.
NAME_ROWS = [
    ("plain", "Ananya Rao"),
    ("plain", "ananya.rao@example.com | +91 98765 43210 | linkedin.com/in/ananya-rao | ananyarao.dev"),
    ("plain", "Flat 12, MG Road, Pune 411001"),
    ("plain", "SUMMARY"),
    ("plain", "Ananya Rao is a data analyst with 3 years of experience in reporting."),
    ("plain", "EXPERIENCE"),
    ("plain", "Data Analyst | Infosys | Jan 2021 - Present"),
    ("bullet", "Built Tableau dashboards used by 120 managers."),
    ("plain", "PROJECTS"),
    ("plain", "Ananya's Resume Ranker (2022)"),
    ("bullet", "Ranked 500 synthetic resumes with sentence embeddings."),
    ("plain", "EDUCATION"),
    ("plain", "B.Tech, University of Pune, 2015 - 2019"),
]


def _parsed_unit(lines, names):
    text = "\n".join(lines)
    ents = [Entity(text=n, label="PERSON", start_char=text.index(n), end_char=text.index(n) + len(n), section="contact",
                   source="spacy_ner") for n in names]
    return ParsedResume(doc_id="d", file_type="pdf", page_count=1, page_count_estimated=False,
                        extracted_char_count=200, word_count=40, file_format_valid=True, lines=lines, text=text,
                        sections=[Section(canonical_name="contact", raw_header="", header_score=0, start_line=0,
                                          end_line=2, text=""),
                                  Section(canonical_name="summary", raw_header="SUMMARY", header_score=100,
                                          start_line=3, end_line=len(lines) - 1, text="")],
                        entities=ents, bullets=[], experience_entries=[], contact={}, fonts=[], warnings=[])


def test_redact_resume_unit():
    lines = [row[1] for row in NAME_ROWS[:5]] + ["Ananya's Resume Ranker (2022)"]
    red = R.redact_resume(_parsed_unit(lines, ["Ananya Rao"]))
    out = red.text.split("\n")
    assert out[0] == "[REDACTED]"  # contact-section name
    assert "example.com" not in red.text and "98765" not in red.text and "linkedin" not in red.text
    assert "ananyarao.dev" not in red.text  # portfolio URL
    assert out[2] == "[REDACTED]"  # street address line
    assert out[4].startswith("[REDACTED] is a data analyst")  # exact name elsewhere (summary)
    assert [r["context"] for r in red.remaining_name_tokens] == ["Ananya's Resume Ranker (2022)"]  # flagged
    assert red.counts["name"] == 2 and red.counts["address_line"] == 1 and red.counts["email"] == 1


def test_redact_answer_keeps_companies():
    ans = "I am Ananya Rao; mail me at a.r@example.com or +91 98765 43210. At Infosys and IIT Bombay I see github.com/x."
    out = R.redact_answer(ans, ["Ananya Rao"])
    assert "Ananya" not in out and "example.com" not in out and "98765" not in out and "github.com" not in out
    assert "Infosys" in out and "IIT Bombay" in out


def test_render_pdf_has_no_metadata_and_keeps_structure():
    lines = ["Contact line", "SUMMARY", "Short summary.", "EXPERIENCE", "• Built [REDACTED] things & more"]
    parsed = _parsed_unit(lines, []).model_copy(update={"sections": [
        Section(canonical_name="summary", raw_header="SUMMARY", header_score=100, start_line=1, end_line=2, text=""),
        Section(canonical_name="experience", raw_header="EXPERIENCE", header_score=100, start_line=3, end_line=4,
                text="")]})
    pdf = R.render_pdf("\n".join(lines), parsed)
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        meta = doc.metadata
        text = doc.pages[0].extract_text()
    for k in ("Title", "Author", "Producer", "Creator", "Subject"):
        assert meta.get(k, "") == "", k
    assert "SUMMARY" in text and "Built [REDACTED] things & more" in text


@pytest.mark.models
def test_packets_redact_contact_and_summary_and_hold_back_flagged_names(tmp_path):
    study = tmp_path / "resume_study"
    (study / "files").mkdir(parents=True)
    write_docx_resume(study / "files" / "synthetic_named.docx", NAME_ROWS)
    write_docx_resume(study / "files" / "synthetic_clean.docx", [r for r in NAME_ROWS if "Ananya's" not in r[1]])
    pd.DataFrame([{"participant_id": "synthetic_P1", "pre_file": "synthetic_named.docx",
                   "post_file": "synthetic_clean.docx"}]).to_csv(study / "participants.csv", index=False)
    out = tmp_path / "out"
    T.make_rating_packets(study, out, 12345, n_packets=1)
    key = pd.read_csv(out / "KEY_do_not_share" / "packet_key_full.csv")
    report = pd.read_csv(out / "KEY_do_not_share" / "redaction_report.csv")
    named = key.loc[key["phase"] == "pre"].iloc[0]
    clean = key.loc[key["phase"] == "post"].iloc[0]
    assert bool(named["held_back"]) and not bool(clean["held_back"])
    assert set(report["file_id"]) == {named["file_id"]}
    assert report["context"].str.contains("Ananya's Resume Ranker").all()  # the project title is flagged
    held = out / T.HELD_BACK / f"{named['file_id']}.pdf"
    released = out / "packets_for_raters" / "packet_01" / f"{clean['file_id']}.pdf"
    assert held.is_file() and released.is_file()
    assert not (out / "packets_for_raters" / "packet_01" / f"{named['file_id']}.pdf").exists()
    for pdf in (held, released):
        with pdfplumber.open(pdf) as doc:
            text = "\n".join(p.extract_text() for p in doc.pages)
            assert doc.metadata.get("Author", "") == "" and doc.metadata.get("Producer", "") == ""
        assert "Ananya Rao" not in text  # contact-section and summary names redacted
        for leak in ("example.com", "98765", "linkedin", "MG Road", "411001"):
            assert leak not in text, leak
        assert "[REDACTED] is a data analyst" in text and "Built Tableau dashboards" in text
    with pytest.raises(DataMissingError):
        T.mark_reviewed(out, clean["file_id"], "synthetic reviewer")  # not held back
    dest = T.mark_reviewed(out, named["file_id"], "synthetic reviewer")
    assert dest.parent.name == "packet_01" and dest.is_file() and not held.exists()
    reviews = pd.read_csv(out / "KEY_do_not_share" / "reviews.csv")
    assert list(reviews["file_id"]) == [named["file_id"]]


def test_answer_packets_redact_contact_details(tmp_path):
    sess = tmp_path / "sessions" / ("a" * 32)
    sess.mkdir(parents=True)
    rec = {"session_id": "a" * 32, "participant_id": "synthetic_P1", "condition": "treatment", "session_index": 1,
           "resume": {"entities": [{"text": "Ananya Rao", "label": "PERSON", "section": "contact"}]},
           "interview": {"turns": [{"answer_id": "a1", "question": {"text": "Q?", "pool": "technical"},
                                    "answer": "Ananya Rao here, reach me at ananya@example.com; I worked at Infosys."}]}}
    (sess / "session.json").write_text(json.dumps(rec), encoding="utf-8")
    T.make_answer_packets(tmp_path / "sessions", tmp_path / "out", 12345)
    ans = pd.read_csv(tmp_path / "out" / "answers_for_raters.csv")["answer"].iloc[0]
    assert ans == "[REDACTED] here, reach me at [REDACTED]; I worked at Infosys."
