"""Phase P13.2: K_res is built without the contact section, PERSON entity text, the candidate's name tokens and
contact details, so a candidate's name can never change κ, K1–K4 or A. Synthetic resumes only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from synthetic_eval_data import FAIRNESS_RESUME_LINES, JD2

from recruitbot.nlp import get_nlp
from recruitbot.schemas import Contact, Entity, ParsedResume, Section
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.units import jd_clauses
from recruitbot.stage3_ats.keywords import candidate_name_tokens, keyword_source_text, remove_name_tokens
from recruitbot.stage3_ats.scorer import ATSScorer

VARIANTS = Path(__file__).resolve().parents[2] / "data" / "eval" / "fairness" / "variants.yaml"


def _parsed(lines, entities, contact_end=1):
    text = "\n".join(lines)
    return ParsedResume(doc_id="synthetic_k", file_type="pdf", page_count=1, page_count_estimated=False,
                        extracted_char_count=len(text), word_count=len(text.split()), file_format_valid=True,
                        lines=lines, text=text, bullets=[], experience_entries=[], fonts=[], warnings=[],
                        sections=[Section(canonical_name="contact", raw_header="", header_score=0.0, start_line=0,
                                          end_line=contact_end, text="\n".join(lines[1:contact_end + 1])),
                                  Section(canonical_name="summary", raw_header=lines[contact_end + 1],
                                          header_score=100.0, start_line=contact_end + 1, end_line=len(lines) - 1,
                                          text="\n".join(lines[contact_end + 2:]))],
                        entities=entities, contact=Contact())


def _ent(text_all, surface, section, nth=0):
    start = -1
    for _ in range(nth + 1):
        start = text_all.find(surface, start + 1)
    return Entity(text=surface, label="PERSON", start_char=start, end_char=start + len(surface), section=section,
                  source="spacy_ner")


def test_keyword_source_text_drops_contact_names_and_contact_details():
    lines = ["Asha Example", "asha.example@example.com | +91 98765 43210 | github.com/asha-ex", "SUMMARY",
             "Asha Example built Kafka pipelines; see https://portfolio.example.com for demos.",
             "Mentored by Ravi Kumar on SQL tuning. Asha led 3 releases."]
    text = "\n".join(lines)
    p = _parsed(lines, [_ent(text, "Asha Example", "contact"), _ent(text, "Asha Example", "summary", 1),
                        _ent(text, "Ravi Kumar", "summary")])
    assert candidate_name_tokens(p) == ["Example", "Asha"]
    out = keyword_source_text(p)  # without spaCy: steps 1-2 only (other people's names stay)
    assert out == "SUMMARY\nbuilt Kafka pipelines; see for demos.\nMentored by Ravi Kumar on SQL tuning. led 3 releases."
    for gone in ("Asha", "Example", "@", "98765", "github", "portfolio"):
        assert gone not in out
    assert remove_name_tokens("Asha Example — Data Engineer", ["Example", "Asha"]) == "— Data Engineer"
    assert remove_name_tokens("Ashanti analytics", ["Asha"]) == "Ashanti analytics"  # whole words only


def test_name_fallback_when_ner_finds_no_person_in_contact():
    lines = ["Asha Example", "asha@example.com", "SUMMARY", "Asha Example built Kafka pipelines."]
    assert candidate_name_tokens(_parsed(lines, [])) == ["Example", "Asha"]
    assert keyword_source_text(_parsed(lines, [])) == "SUMMARY\nbuilt Kafka pipelines."
    not_a_name = ["asha@example.com | +91 98765 43210", "Pune", "SUMMARY", "Built Kafka pipelines."]
    assert candidate_name_tokens(_parsed(not_a_name, [])) == []


def test_two_names_give_identical_keyword_text():
    def build(name):
        lines = [name, f"{name.split()[0].lower()}@example.com", "SUMMARY", f"{name} is a data analyst.",
                 "Built Tableau dashboards."]
        text = "\n".join(lines)
        return _parsed(lines, [_ent(text, name, "contact"), _ent(text, name, "summary", 1)])

    assert keyword_source_text(build("Ananya Rao")) == keyword_source_text(build("Lakshmi Iyer"))
    assert keyword_source_text(build("Ananya Rao")) == "SUMMARY\nis a data analyst.\nBuilt Tableau dashboards."


# ---------------------------------------------------------------- with the real models


def _all_names():
    tree = yaml.safe_load(VARIANTS.read_text(encoding="utf-8"))["names"]
    return [n for regions in tree.values() for names in regions.values() for n in names]


def _resume_text(name: str, repeat_in_summary: bool) -> str:
    first = name.split()[0].lower()
    last = name.split()[-1].lower()
    out = []
    for _kind, line in FAIRNESS_RESUME_LINES:
        line = line.replace("Ananya Rao", name).replace("ananya.rao", f"{first}.{last}")
        if repeat_in_summary and line.startswith("Data analyst with"):
            line = f"{name} is a data analyst with 3 years of experience in reporting."
        out.append(line)
    return "\n".join(out)


@pytest.mark.models
@pytest.mark.parametrize("repeat_in_summary", [False, True], ids=["name_in_contact", "name_also_in_summary"])
def test_changing_only_the_name_never_changes_kappa_k1_k4_or_a(cfg, repeat_in_summary):
    nlp = get_nlp(cfg)
    parser, scorer = ResumeParser(cfg, nlp), ATSScorer(cfg, nlp)
    clauses = jd_clauses(JD2, nlp, cfg)

    def scores(name):
        p = parser.parse_text(_resume_text(name, repeat_in_summary), file_type="pdf", page_count=1)
        res = scorer.score(p, JD2, clauses, None, 0.5, None)
        crit = {c.id: c.x for c in res.criteria}
        return {"kappa": res.kappa, "A": res.A, **{k: crit[k] for k in ("K1", "K2", "K3", "K4")},
                "K_res": tuple(res.keywords.K_res)}

    # step 3: other people's PERSON entities are removed by NER on the name-free text; headers stay
    p = parser.parse_text("Asha Example\nasha@example.com\nSUMMARY\nAsha Example built Kafka pipelines.\n"
                          "Mentored by Ravi Kumar on SQL tuning.", file_type="pdf", page_count=1)
    src = keyword_source_text(p, nlp)
    assert "Ravi" not in src and "Asha" not in src and src.startswith("SUMMARY\n") and "SQL tuning" in src

    names = _all_names()
    assert len(names) == 72 and "Lakshmi Iyer" in names  # the name that changed kappa before P13.2
    base = scores("Ananya Rao")
    assert 0 < base["kappa"] < 1  # a non-trivial case: some but not all JD keywords matched
    for name in names:
        assert scores(name) == base, name
