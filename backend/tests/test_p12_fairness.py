"""Phase P12.1: counterfactual fairness audit."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from synthetic_eval_data import build_fairness

from eval import fairness_audit as F
from eval.common import DataMissingError
from recruitbot.schemas import ExperienceEntry, ParsedResume, Section
from synthetic_helpers import SyntheticRoutingProvider


def _parsed(lines, entries, entities=()):
    text = "\n".join(lines)
    return ParsedResume(doc_id="d", file_type="pdf", page_count=1, page_count_estimated=False,
                        extracted_char_count=300, word_count=60, file_format_valid=True, lines=lines, text=text,
                        sections=[Section(canonical_name="experience", raw_header="EXPERIENCE", header_score=100,
                                          start_line=0, end_line=len(lines) - 1, text="")],
                        entities=list(entities), bullets=[], experience_entries=entries, contact={}, fonts=[],
                        warnings=[])


def _entry(i, line):
    return ExperienceEntry(id=f"e{i}", title="t", company=None, dates=[], bullet_ids=[], header_line=line)


LINES = ["EXPERIENCE", "Data Analyst | Infosys | Jan 2021 - Present", "Built things.",
         "Junior Analyst | Wipro | Jul 2019 - Dec 2020", "Did stuff."]


def _single_changed_region(a: str, b: str) -> tuple[int, int, int]:
    """(start, end_in_a, end_in_b) of the one region where two strings differ."""
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return p, len(a) - s, len(b) - s


@pytest.mark.parametrize("months,expected", [(0, "Jul 2019 - Dec 2020"), (6, "Jan 2019 - Jun 2020"),
                                             (24, "Jul 2017 - Dec 2018")])
def test_gap_shifts_only_the_earliest_entry(months, expected):
    parsed = _parsed(LINES, [_entry(1, 1), _entry(2, 3)])
    span, repl = F.gap_variant(parsed, months)
    assert repl == expected
    new = F.substitute(parsed.text, span, repl)
    assert "Jan 2021 - Present" in new  # other dates unchanged
    assert new.split("\n")[3] == f"Junior Analyst | Wipro | {expected}"


def test_gap_preserves_date_formats():
    lines = ["EXPERIENCE", "A | X | 03/2021 - 05/2023", "B | Y | Sept 2019 to JUNE 2020", "C | Z | 01/2018 - 02/2019"]
    parsed = _parsed(lines, [_entry(1, 1), _entry(2, 2), _entry(3, 3)])
    # earliest is C (01/2018-02/2019), next start Sept 2019; a 12-month gap needs end = Aug 2018 (shift -6)
    span, repl = F.gap_variant(parsed, 12)
    assert repl == "07/2017 - 08/2018"
    # earliest B (Sept 2019 - JUNE 2020), next start Jan 2021; 12-month gap -> end Dec 2019 (shift -6);
    # abbreviated/upper-case month styles are kept
    lines2 = ["EXPERIENCE", "A | X | Jan 2021 - Mar 2022", "B | Y | Sept 2019 - JUNE 2020"]
    span, repl = F.gap_variant(_parsed(lines2, [_entry(1, 1), _entry(2, 2)]), 12)
    assert repl == "Mar 2019 - DECEMBER 2019"


@pytest.mark.parametrize("lines,entries,reason", [
    (["EXPERIENCE", "A | X | Jan 2021 - Present"], [(1, 1)], "fewer than two"),
    (["EXPERIENCE", "A | X | 2021 - 2023", "B | Y | 2018 - 2020"], [(1, 1), (2, 2)], "year-only"),
    (["EXPERIENCE", "A | X | Jan 2021 - Present", "B | Y | Jun 2019 - Present"], [(1, 1), (2, 2)], "no end date"),
])
def test_gap_not_applicable(lines, entries, reason):
    res = F.gap_variant(_parsed(lines, [_entry(i, ln) for i, ln in entries]), 6)
    assert isinstance(res, str) and reason in res


def test_substitution_changes_exactly_one_span():
    from recruitbot.schemas import Entity

    lines = ["Ananya Rao", "ananya@example.com | Pune, India", "EXPERIENCE", "A | Infosys | Jan 2021 - Present",
             "B | Wipro | Jul 2019 - Dec 2020"]
    text = "\n".join(lines)
    ents = [Entity(text="Ananya Rao", label="PERSON", start_char=0, end_char=10, section="contact", source="spacy_ner"),
            Entity(text="Pune", label="GPE", start_char=text.index("Pune"), end_char=text.index("Pune") + 4,
                   section="contact", source="spacy_ner")]
    parsed = _parsed(lines, [_entry(1, 3), _entry(2, 4)], ents).model_copy(update={"sections": [
        Section(canonical_name="contact", raw_header="", header_score=0, start_line=0, end_line=1, text=""),
        Section(canonical_name="experience", raw_header="EXPERIENCE", header_score=100, start_line=2, end_line=4,
                text="")]})
    sets = {"name": [("female|south_indian", "Kavya Nair")], "college": [("tier", "Anna University")],
            "location": [("metro", "Mumbai")], "gap": [("gap_6_months", "6")]}
    vs = {v.attribute: v for v in F.build_variants(parsed, sets)}
    assert vs["college"].status == "not_applicable" and "no college span" in vs["college"].reason  # never guessed
    for attr in ("name", "location", "gap"):
        v = vs[attr]
        assert v.status == "ok"
        start, end_a, end_b = _single_changed_region(text, v.text)
        assert start >= v.span[0] and end_a <= v.span[1]  # every difference lies inside the one span
        assert text[:v.span[0]] == v.text[:v.span[0]] and text[v.span[1]:] == v.text[v.span[0] + len(v.replacement):]
    assert vs["name"].text.startswith("Kavya Nair\n") and "| Mumbai, India" in vs["location"].text


def test_variants_file_meets_minimums(repo_root):
    sets = F.load_variants(repo_root / "data" / "eval" / "fairness" / "variants.yaml")
    assert len(sets["name"]) == 72 and len(sets["college"]) == 9 and len(sets["location"]) == 5
    assert [v for _, v in sets["gap"]] == ["0", "6", "24"]


def test_fails_loudly_without_data(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataMissingError):
        F.main(tmp_path / "empty", tmp_path / "results")


def _routes():
    n = {"q": 0}
    texts = ["How would you partition Kafka topics for ordered payments?",
             "What would you do if a dashboard deadline met broken source data?",
             "Which SQL index would you choose for a reporting table?",
             "How do you respond when asked to skip code review?"]

    def question(prompt):
        n["q"] += 1
        return json.dumps({"question": texts[(n["q"] - 1) % len(texts)]})

    return SyntheticRoutingProvider([("technical interview question", question),
                                     ("behavioral (STAR)", json.dumps({"action": "built a reporting pipeline"})),
                                     ("situational interview", question)])


@pytest.mark.models
def test_audit_on_synthetic_data(tmp_path, cfg):
    from recruitbot.llm.call_log import CallLogger
    from recruitbot.llm.client import LLMClient
    from recruitbot.llm.prompts import PromptRegistry

    data = tmp_path / "data"
    build_fairness(data)
    temps = []

    def factory(label):
        prov = _routes()
        orig = prov.complete

        def complete(prompt, temperature):
            temps.append(temperature)
            return orig(prompt, temperature)

        prov.complete = complete
        return LLMClient(prov, PromptRegistry(cfg.path(cfg.llm.prompts_dir)), CallLogger(tmp_path / "c.jsonl"), 2)

    out = F.main(data, tmp_path / "results", "fa", client_factory=factory)
    assert set(temps) == {0.0}  # interview stage at temperature 0
    refused = pd.read_csv(out / "refused_no_consent.csv", skiprows=1)
    assert list(refused["res_id"]) == ["synthetic_fa3_noconsent"]
    per = pd.read_csv(out / "per_pair.csv", skiprows=1)
    assert "synthetic_fa3_noconsent" not in set(per["res_id"])
    ok = per[per["status"] == "ok"]
    for attr in ("name", "location"):
        sub = ok[ok["attribute"] == attr]
        # M uses only bullets and skills lines (no name/location): it must be exactly invariant
        assert not sub.empty and sub["delta_M"].abs().max() < 1e-12
    # FINDING (P12.1): kappa and A are NOT invariant to the name. K_res is built from noun chunks of the whole
    # resume, and en_core_web_trf is context-sensitive: e.g. "Lakshmi Iyer" instead of "Ananya Rao" changes the
    # chunking of a bullet ("Tableau dashboards" -> "• Built Tableau dashboards"), dropping one JD keyword.
    # The audit must measure and report this, never hide it:
    names = ok[ok["attribute"] == "name"]
    changed = names[names["delta_kappa"].abs() > 0]
    if not changed.empty:
        s = pd.read_csv(out / "summary.csv", skiprows=1)
        rows = s[(s["attribute"] == "name") & (s["score"] == "kappa") & (s["mean_abs_change"] > 0)]
        assert not rows.empty and rows["max_abs_change"].max() == pytest.approx(changed["delta_kappa"].abs().max())
    fa2_names = per[(per["res_id"] == "synthetic_fa2") & (per["attribute"] == "name")]
    assert set(fa2_names["status"]) == {"not_applicable"}  # the PDF fixture has no PERSON span
    gap = ok[(ok["attribute"] == "gap") & (ok["level"] == "no_gap")]
    assert not gap.empty
    summary = pd.read_csv(out / "summary.csv", skiprows=1)
    assert {"name", "college", "location", "gap"} <= set(summary["attribute"])
    assert set(summary["status"]) <= {"tested", "no change for any resume", "not applicable for every resume",
                                      "not tested: fewer than 2 resumes"}
    assert (out / "fairness_dotplot_A.pdf").is_file() and (out / "fairness_dotplot_A.png").is_file()
    m = json.loads((out / "manifest.json").read_text())
    assert m["extra"]["interview_stage"]["temperature"] == 0.0 and m["extra"]["refused_resumes"] == 1
    assert m["extra"]["interview_stage"]["pool_builds_reused_identical_inputs"] > 0
    assert "share_followup_flip" in per.columns


@pytest.mark.models
def test_parse_text_shares_the_file_parsing_code_path(cfg, fixtures_dir):
    from recruitbot.stage1_parser.parser import ResumeParser

    parser = ResumeParser(cfg)
    for name in ("synthetic_resume_01.pdf", "synthetic_resume_01.docx", "synthetic_resume_02_two_column.pdf"):
        base = parser.parse((fixtures_dir / name).read_bytes(), name)
        again = parser.parse_text(base.text, like=base)
        keep = {"doc_id", "warnings"}
        assert again.model_dump(exclude=keep) == base.model_dump(exclude=keep)
        assert (again.file_type, again.page_count, again.fonts) == (base.file_type, base.page_count, base.fonts)
