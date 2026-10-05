"""Phase P4: Stage 3 ATS simulator — 18 criteria, A, κ, advice validation, CRI (spec Section 8)."""

from __future__ import annotations

import json

import pytest
import textstat
from hypothesis import given
from hypothesis import strategies as st

from recruitbot.lexicons import load_lines, load_yaml
from recruitbot.llm.client import LLMClient
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.nlp import get_nlp
from recruitbot.schemas import CriterionResult, ParsedResume, Section
from recruitbot.stage3_ats import criteria as C
from recruitbot.stage3_ats.advice import AdviceOutput, is_single_sentence, request_advice, validate_advice
from recruitbot.stage3_ats.criteria import ATSInputs, BulletFeatures, classify_dates, readability_text
from recruitbot.stage3_ats.keywords import apply_synonyms, kappa, term_in_text
from recruitbot.stage3_ats.metrics_regex import find_metrics
from recruitbot.stage3_ats.scorer import (
    CRITERIA,
    ATSScorer,
    ATSValidationError,
    aggregate_A,
    criterion_weights,
    default_job_title,
)
from synthetic_helpers import SyntheticScriptedProvider

# ---------------------------------------------------------------- helpers


def parsed(lines=None, sections=(), file_type="pdf", pages=1, words=400, chars=2000, fonts=("Arial",), text=None):
    lines = list(lines or ["x"])
    secs = [Section(canonical_name=n, raw_header=n.upper(), header_score=100, start_line=s, end_line=s,
                    text="") for n, s in sections]
    return ParsedResume(doc_id="d", file_type=file_type, page_count=pages, page_count_estimated=file_type == "docx",
                        extracted_char_count=chars, word_count=words, file_format_valid=chars >= 200 or file_type == "docx",
                        lines=lines, text=text if text is not None else "\n".join(lines), sections=secs,
                        entities=[], bullets=[], experience_entries=[], contact={}, fonts=list(fonts), warnings=[])


def bullet(text="did a thing", metrics=0, first="build", lowers=(), passive=False, plain=False):
    from recruitbot.stage3_ats.metrics_regex import MetricMatch

    ms = [MetricMatch("plain_quantity" if plain else "percent", 0, 1, "1") for _ in range(metrics)]
    return BulletFeatures(text=text, metrics=ms, first_lemma=first, lowers=set(lowers), lemmas=set(lowers),
                          passive=passive, token_seqs=[text.lower().split()])


def inputs(p=None, bullets=(), job_title=None, titles=(), kjd=frozenset({"a"}), kres=frozenset({"a"}), synonyms=None):
    return ATSInputs(parsed=p or parsed(), bullets=list(bullets), job_title=job_title, resume_titles=list(titles),
                     K_JD=set(kjd), K_res=set(kres), synonyms=synonyms or {}, action_verbs=frozenset({"build", "lead"}),
                     impact_verbs=frozenset({"increased", "reduced"}))


def x_of(fn, inp, cfg):
    return fn(inp, cfg.ats, cfg.parser)[1]


# ---------------------------------------------------------------- weights and A (Section 16)


def test_weights_per_criterion_and_sum(cfg):
    w = criterion_weights(cfg)
    assert len(w) == 18 and len(CRITERIA) == 18
    for cid, val in w.items():
        expected = {"F": 0.05, "K": 0.075, "P": 0.05, "L": 0.05}[cid[0]]
        assert val == pytest.approx(expected, abs=1e-15)
    assert abs(sum(w.values()) - 1.0) <= 1e-9
    assert [c[0] for c in CRITERIA] == ["F1", "F2", "F3", "F4", "F5", "K1", "K2", "K3", "K4",
                                        "P1", "P2", "P3", "P4", "P5", "L1", "L2", "L3", "L4"]


def test_A_all_pass_and_all_fail(cfg):
    w = criterion_weights(cfg)
    assert aggregate_A({k: 1.0 for k in w}, w, 1e-9) == pytest.approx(100.0, abs=1e-9)
    assert aggregate_A({k: 0.0 for k in w}, w, 1e-9) == 0.0


def test_A_mixed_formatting_only(cfg):
    w = criterion_weights(cfg)
    xs = {k: (1.0 if k.startswith("F") else 0.0) for k in w}
    assert aggregate_A(xs, w, 1e-9) == pytest.approx(25.0, abs=1e-9)


def test_A_rejects_weights_not_summing_to_one():
    with pytest.raises(AssertionError):
        aggregate_A({"a": 1.0}, {"a": 0.9}, 1e-9)


@given(st.lists(st.floats(min_value=0, max_value=1, allow_nan=False), min_size=18, max_size=18),
       st.integers(min_value=0, max_value=17), st.floats(min_value=0, max_value=1, allow_nan=False))
def test_A_monotonic_and_bounded(cfg, xs, idx, bump):
    w = criterion_weights(cfg)
    keys = list(w)
    base = dict(zip(keys, xs))
    higher = dict(base)
    higher[keys[idx]] = max(base[keys[idx]], bump)
    a0, a1 = aggregate_A(base, w, 1e-9), aggregate_A(higher, w, 1e-9)
    assert 0.0 <= a0 <= 100.0 + 1e-9
    assert a1 >= a0 - 1e-12


def test_count_criteria_P4_L1_v4(cfg):
    bl = [bullet(metrics=1, first="build") for _ in range(4)] + [bullet(first="the") for _ in range(2)]
    inp = inputs(bullets=bl)
    assert x_of(C.p4_quantified_count, inp, cfg) == 0.5
    assert x_of(C.l1_action_verbs, inp, cfg) == 0.5
    many = inputs(bullets=[bullet(metrics=1) for _ in range(12)])
    assert x_of(C.p4_quantified_count, many, cfg) == 1.0 and x_of(C.l1_action_verbs, many, cfg) == 1.0


# ---------------------------------------------------------------- formatting


def test_F1_all_checks(cfg):
    p = parsed(lines=["Name", "a@example.com"] + ["l"] * 20,
               sections=[("contact", 0), ("summary", 2), ("experience", 5), ("education", 9)])
    raw, x, ev = C.f1_section_order(inputs(p), cfg.ats, cfg.parser)
    assert (raw, x) == (4.0, 1.0) and "4 of 4" in ev


def test_F1_summary_after_experience(cfg):
    p = parsed(lines=["Name", "+91 98765 43210"] + ["l"] * 20,
               sections=[("experience", 2), ("summary", 6), ("education", 9)])
    assert x_of(C.f1_section_order, inputs(p), cfg) == 0.75


def test_F1_without_summary_and_late_contact(cfg):
    p = parsed(lines=["l"] * 12 + ["a@example.com"], sections=[("experience", 1)])
    assert x_of(C.f1_section_order, inputs(p), cfg) == pytest.approx(1 / 3)


def test_F2_dates(cfg):
    assert classify_dates("Jan 2020 – Feb 2021, 03/2019, Present") == ["Mon YYYY", "Mon YYYY", "MM/YYYY"]
    p = parsed(text="Jan 2020 – Feb 2021\n03/2019 – Present")
    assert x_of(C.f2_date_consistency, inputs(p), cfg) == pytest.approx(2 / 3)
    p = parsed(text="May 2020, June 2021, July 2022")
    assert classify_dates(p.text) == ["Month YYYY", "Month YYYY", "Month YYYY"]
    assert x_of(C.f2_date_consistency, inputs(p), cfg) == 1.0
    raw, x, ev = C.f2_date_consistency(inputs(parsed(text="Joined in 2020")), cfg.ats, cfg.parser)
    assert x == 1.0 and raw is None and "fewer than 2" in ev
    assert classify_dates("Sept 2019 to Sep. 2020, 2021") == ["Mon YYYY", "Mon YYYY", "YYYY"]


def test_F3_file_format(cfg):
    assert x_of(C.f3_file_format, inputs(parsed(file_type="docx", chars=10)), cfg) == 1.0
    assert x_of(C.f3_file_format, inputs(parsed(chars=200)), cfg) == 1.0
    assert x_of(C.f3_file_format, inputs(parsed(chars=199)), cfg) == 0.0


@pytest.mark.parametrize("ftype,pages,words,expected", [
    ("pdf", 1, 400, 1.0), ("pdf", 2, 900, 1.0), ("pdf", 3, 1200, 0.5), ("pdf", 4, 1500, 0.0),
    ("pdf", 1, 149, 0.0), ("docx", 1, 300, 1.0), ("docx", 3, 1100, 1.0), ("docx", 3, 1101, 0.5),
    ("docx", 4, 1600, 0.5), ("docx", 4, 1601, 0.0), ("docx", 1, 299, 0.0), ("docx", 1, 100, 0.0),
])
def test_F4_page_length(cfg, ftype, pages, words, expected):
    assert x_of(C.f4_page_length, inputs(parsed(file_type=ftype, pages=pages, words=words)), cfg) == expected


def test_F5_fonts(cfg):
    assert x_of(C.f5_font_uniformity, inputs(parsed(fonts=("A", "B"))), cfg) == 1.0
    assert x_of(C.f5_font_uniformity, inputs(parsed(fonts=("A", "B", "C"))), cfg) == 0.5
    assert x_of(C.f5_font_uniformity, inputs(parsed(fonts=("A", "B", "C", "D"))), cfg) == 0.0
    raw, x, ev = C.f5_font_uniformity(inputs(parsed(fonts=())), cfg.ats, cfg.parser)
    assert x == 1.0 and "warning" in ev


# ---------------------------------------------------------------- keyword


def test_K1_kappa(cfg):
    inp = inputs(kjd={"a", "b", "c", "d"}, kres={"a", "b", "x"})
    raw, x, ev = C.k1_jd_coverage(inp, cfg.ats, cfg.parser)
    assert x == 0.5 and ev == "2 of 4 JD keywords found in the resume"
    with pytest.raises(ValueError):
        kappa(set(), {"a"})


def test_K2_synonyms(cfg):
    syn = {"js": "javascript", "k8s": "kubernetes"}
    inp = inputs(kjd={"javascript", "k8s"}, kres={"js", "kubernetes"}, synonyms=syn)
    assert x_of(C.k1_jd_coverage, inp, cfg) == 0.0
    assert x_of(C.k2_synonym_coverage, inp, cfg) == 1.0
    assert apply_synonyms("js developer", syn) == "javascript developer"
    assert apply_synonyms("k8s", syn) == "kubernetes"


def test_K3_title(cfg):
    inp = inputs(job_title="Data Scientist", titles=["Senior Data Scientist", "Analyst"])
    raw, x, _ = C.k3_title_match(inp, cfg.ats, cfg.parser)
    assert raw == pytest.approx(80.0) and x == pytest.approx(0.8)
    assert x_of(C.k3_title_match, inputs(job_title=None, titles=["A"]), cfg) == 0.0
    assert x_of(C.k3_title_match, inputs(job_title="A", titles=[]), cfg) == 0.0


def test_default_job_title():
    assert default_job_title("\n  Senior Data Engineer \nWe are hiring a person who can do many things well", 8) == \
        "Senior Data Engineer"
    assert default_job_title("one two three four five six seven eight nine\nshort title", 8) == "short title"
    assert default_job_title("", 8) is None


def test_K4_evidence_placement(cfg):
    bl = [bullet(text="Built Python ETL jobs"), bullet(text="Talked to people")]
    inp = inputs(bullets=bl, kjd={"python", "sql", "go"}, kres={"python", "sql"})
    assert x_of(C.k4_evidence_placement, inp, cfg) == 0.5
    assert x_of(C.k4_evidence_placement, inputs(kjd={"a"}, kres={"b"}), cfg) == 0.0
    assert term_in_text("ci/cd", "migrated ci/cd pipelines", [])
    assert not term_in_text("java", "javascript apps", [["javascript", "apps"]])
    assert term_in_text("datum pipeline", "built data pipelines", [["build", "datum", "pipeline"]])


# ---------------------------------------------------------------- achievement


def test_P1_P2_P3_P5(cfg):
    bl = [bullet(metrics=1, first="build", lowers={"increased"}),  # metric, action, impact
          bullet(metrics=1, first="the", plain=True),  # metric (plain quantity), no action
          bullet(metrics=0, first="lead", lowers={"reduced"}),  # action + impact, no metric
          bullet(metrics=0, first="was")]
    inp = inputs(bullets=bl)
    assert x_of(C.p1_metric_bullets, inp, cfg) == 0.5
    assert x_of(C.p2_impact_ratio, inp, cfg) == 0.25
    assert x_of(C.p3_result_verb_pairing, inp, cfg) == 0.25
    assert x_of(C.p5_scope_indicators, inp, cfg) == 0.25
    empty = inputs(bullets=[])
    for fn in (C.p1_metric_bullets, C.p2_impact_ratio, C.p3_result_verb_pairing, C.p5_scope_indicators,
               C.p4_quantified_count, C.l1_action_verbs, C.l2_passive_voice, C.l3_sentence_length,
               C.l4_readability):
        assert x_of(fn, empty, cfg) == 0.0, fn.__name__


# ---------------------------------------------------------------- language


def test_L2_passive(cfg):
    inp = inputs(bullets=[bullet(passive=True), bullet(), bullet(), bullet()])
    raw, x, _ = C.l2_passive_voice(inp, cfg.ats, cfg.parser)
    assert raw == 0.25 and x == 0.75


def test_L3_sentence_length(cfg):
    texts = [" ".join(["w"] * n) for n in (8, 30, 7, 31)]
    assert x_of(C.l3_sentence_length, inputs(bullets=[bullet(text=t) for t in texts]), cfg) == 0.5


def test_L4_readability(cfg):
    bl = [bullet(text="Built a data pipeline for the sales team."), bullet(text="Cut costs by a third;")]
    joined = readability_text(bl)
    assert joined == "Built a data pipeline for the sales team. Cut costs by a third"
    fre = textstat.flesch_reading_ease(joined)
    raw, x, _ = C.l4_readability(inputs(bullets=bl), cfg.ats, cfg.parser)
    assert raw == pytest.approx(fre) and x == pytest.approx(min(1.0, max(0.0, (fre - 30) / 40)))


def test_L4_clipping(cfg, monkeypatch):
    monkeypatch.setattr(C.textstat, "flesch_reading_ease", lambda text: 95.0)
    assert x_of(C.l4_readability, inputs(bullets=[bullet()]), cfg) == 1.0
    monkeypatch.setattr(C.textstat, "flesch_reading_ease", lambda text: 10.0)
    assert x_of(C.l4_readability, inputs(bullets=[bullet()]), cfg) == 0.0
    monkeypatch.setattr(C.textstat, "flesch_reading_ease", lambda text: 50.0)
    assert x_of(C.l4_readability, inputs(bullets=[bullet()]), cfg) == 0.5


# ---------------------------------------------------------------- metric regex


@pytest.fixture(scope="module")
def scale(cfg):
    return frozenset(load_lines(str(cfg.path(cfg.ats.lexicons.scale_nouns))))


def _kinds(text, scale):
    return [m.kind for m in find_metrics(text, scale, 3, (1950, 2035))]


def test_metric_kinds(scale):
    assert _kinds("Reduced cost by 35% and saved $2M across 3 retail stores in 2021", scale) == [
        "percent", "currency", "plain_quantity"]
    assert _kinds("Grew revenue ₹5 crore and made it 10x faster", scale) == ["currency", "multiplier"]
    assert _kinds("Served 10,000 users and 2 million records", scale) == ["plain_quantity", "plain_quantity"]
    assert _kinds("Improved coverage from 40% to 85.5 %", scale) == ["percent", "percent"]
    assert _kinds("Latency of 120 ms", scale) == ["plain_quantity"]


def test_metric_exclusions(scale):
    assert _kinds("Call +91 98765 43210", scale) == []
    assert _kinds("Jan 2020 – Mar 2021, 03/2019", scale) == []
    assert _kinds("In 2019 we hired", scale) == []
    assert _kinds("1950 users", scale) == []  # year-like
    assert _kinds("1949 users", scale) == ["plain_quantity"]
    assert _kinds("2036 users", scale) == ["plain_quantity"]
    assert _kinds("4 years of experience", scale) == []
    assert _kinds("Version 3 of the tool", scale) == []


# ---------------------------------------------------------------- lexicons


def test_ats_lexicon_sizes(cfg):
    lex = cfg.ats.lexicons
    assert len(load_lines(str(cfg.path(lex.action_verbs)))) >= 150
    syn = load_yaml(str(cfg.path(lex.synonyms)))["synonyms"]
    assert len(syn) >= 300
    assert syn["js"] == "javascript" and syn["ml"] == "machine learning" and syn["k8s"] == "kubernetes"
    impact = set(load_lines(str(cfg.path(lex.impact_verbs))))
    assert {"increased", "reduced", "improved", "saved", "grew", "cut", "boosted", "accelerated", "decreased",
            "generated", "raised", "lowered", "optimized"} <= impact
    generic = set(load_lines(str(cfg.path(lex.generic_terms))))
    assert {"team", "role", "candidate", "experience", "ability", "years", "work"} <= generic
    scale = set(load_lines(str(cfg.path(lex.scale_nouns))))
    assert {"users", "customers", "clients", "ms", "seconds", "hours", "days", "people", "members", "requests",
            "records", "servers", "projects", "stores", "accounts", "leads", "revenue", "budget"} <= scale


# ---------------------------------------------------------------- advice validation (spec 8.3)


def _crit(cid, x=0.2):
    return CriterionResult(id=cid, name=cid, category="achievement", scoring_type="ratio", raw_value=x, x=x,
                           weight=0.05, evidence=f"evidence {cid}", passed=False)


def _out(*pairs):
    return AdviceOutput.model_validate({"failures": [{"criterion_id": i, "advice": a} for i, a in pairs]})


def test_advice_validator_accepts_valid():
    out = _out(("P1", "Add a measurable result to each bullet."), ("L1", "Start bullets with strong verbs."))
    assert validate_advice(out, ["P1", "L1"], 40) is out


@pytest.mark.parametrize("pairs,match", [
    ((("P1", "Add metrics."), ("X9", "Something.")), "unknown"),
    ((("P1", "Add metrics."), ("P1", "Again.")), "duplicated"),
    ((("P1", "Add metrics."),), "missing"),
    ((("P1", "Add metrics. Then add more."), ("L1", "Fine.")), "single sentence"),
    ((("P1", "Add metrics.\nSecond line"), ("L1", "Fine.")), "single sentence"),
    ((("P1", " ".join(["word"] * 41)), ("L1", "Fine.")), "41 words"),
])
def test_advice_validator_rejections(pairs, match):
    with pytest.raises(ValueError, match=match):
        validate_advice(_out(*pairs), ["P1", "L1"], 40)


def test_is_single_sentence():
    assert is_single_sentence("Quantify results with numbers such as 2.5x or 30%.")
    assert not is_single_sentence("One. Two.")
    assert not is_single_sentence("   ")


@pytest.fixture
def prod_registry(cfg):
    return PromptRegistry(cfg.path(cfg.llm.prompts_dir))


def test_request_advice_rejects_malformed_json_then_fails(prod_registry, call_logger):
    prov = SyntheticScriptedProvider(["<scratchpad>x</scratchpad> not json", "{'bad': json}", "[]"])
    client = LLMClient(prov, prod_registry, call_logger, retry_attempts=2)
    advice, status = request_advice(client, "resume text", [_crit("P1")], 0.0, 40)
    assert advice is None and status.startswith("invalid")
    assert len(call_logger.read()) == 3
    assert "<scratchpad>" in prov.prompts[0] and "P1 | P1 | evidence P1" in prov.prompts[0]


def test_request_advice_retry_then_valid(prod_registry, call_logger):
    bad = json.dumps({"failures": [{"criterion_id": "ZZ", "advice": "x."}]})
    good = "<scratchpad>think</scratchpad>" + json.dumps(
        {"failures": [{"criterion_id": "P1", "advice": "Add one number to each bullet."}]})
    client = LLMClient(SyntheticScriptedProvider([bad, good]), prod_registry, call_logger, retry_attempts=2)
    advice, status = request_advice(client, "resume", [_crit("P1")], 0.0, 40)
    assert advice == {"P1": "Add one number to each bullet."} and status.startswith("valid_after_retry")
    log = call_logger.read()
    assert log[0]["validation_status"].startswith("invalid: unknown criterion_id")
    assert log[1]["raw_response"].startswith("<scratchpad>")


def test_request_advice_no_failures_makes_no_call(prod_registry, call_logger):
    client = LLMClient(SyntheticScriptedProvider([]), prod_registry, call_logger, retry_attempts=2)
    assert request_advice(client, "r", [], 0.0, 40) == ({}, "no_failed_criteria")


# ---------------------------------------------------------------- scorer with the real pipeline


@pytest.fixture(scope="module")
def nlp(cfg):
    return get_nlp(cfg)


@pytest.fixture(scope="module")
def scorer(cfg, nlp):
    return ATSScorer(cfg, nlp)


@pytest.mark.models
def test_bullet_features_lemmas_and_passive(scorer):
    feats = scorer.bullet_features(["Led a team of 4 engineers.", "Built REST APIs in Django serving 10,000 users.",
                                    "Was awarded the best intern prize by the CTO.", "• Analyzed 3 datasets"])
    assert [f.first_lemma for f in feats[:2]] == ["lead", "build"]
    assert feats[0].first_lemma in scorer.action_verbs and feats[1].first_lemma in scorer.action_verbs
    assert feats[2].passive and not feats[0].passive
    assert [len(f.metrics) for f in feats] == [1, 1, 0, 1]


@pytest.mark.models
def test_scorer_end_to_end_with_synthetic_advice(cfg, nlp, scorer, fixtures_dir, prod_registry, call_logger):
    from test_p3_matcher import JD

    from recruitbot.stage1_parser.parser import ResumeParser
    from recruitbot.stage2_matcher.units import jd_clauses

    p = ResumeParser(cfg, nlp).parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "r.pdf")
    clauses = jd_clauses(JD, nlp, cfg)

    def reply(prompt: str) -> str:
        ids = [line.split(" | ")[0][2:] for line in prompt.splitlines() if line.startswith("- ") and " | " in line]
        return json.dumps({"failures": [{"criterion_id": i, "advice": f"Improve {i} using the resume."} for i in ids]})

    client = LLMClient(SyntheticScriptedProvider([reply]), prod_registry, call_logger, retry_attempts=2)
    res = scorer.score(p, JD, clauses, None, 0.5, client)
    assert len(res.criteria) == 18
    assert res.A == pytest.approx(sum(c.weight * c.x for c in res.criteria) * 100)
    assert res.kappa == next(c.x for c in res.criteria if c.id == "K1")
    assert res.CRI == pytest.approx(0.55 * 0.5 + 0.45 * res.A / 100)
    assert res.llm_explanations_valid and res.llm_advice_status == "valid"
    for c in res.criteria:
        assert c.passed == (c.x >= 0.5)
        assert (c.llm_advice is not None) == (not c.passed)
        assert c.evidence
    assert set(res.category_subtotals) == {"formatting", "keyword", "achievement", "language"}
    assert set(res.keywords.matched) == set(res.keywords.K_JD) & set(res.keywords.K_res)

    bad = LLMClient(SyntheticScriptedProvider(["nope"] * 3), prod_registry, call_logger, retry_attempts=2)
    res2 = scorer.score(p, JD, clauses, None, 0.5, bad)
    assert not res2.llm_explanations_valid and all(c.llm_advice is None for c in res2.criteria)
    assert res2.A == res.A  # advice never changes the rule scores
    res3 = scorer.score(p, JD, clauses, None, 0.5, None)
    assert not res3.llm_explanations_valid and res3.A == res.A


@pytest.mark.models
def test_empty_kjd_raises(cfg, nlp, scorer, fixtures_dir):
    from recruitbot.schemas import JDClause
    from recruitbot.stage1_parser.parser import ResumeParser

    p = ResumeParser(cfg, nlp).parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "r.pdf")
    clause = JDClause(index_k=1, text="It is what it is.", is_requirement_signal=False, weight_w_k=0.7)
    with pytest.raises(ATSValidationError):
        scorer.score(p, "It is what it is.", [clause], None, 0.5, None)


@pytest.mark.ollama
@pytest.mark.models
def test_real_llm_advice_validates_or_fails_honestly(cfg, nlp, scorer, fixtures_dir, prod_registry, call_logger):
    from test_p3_matcher import JD

    from recruitbot.llm.factory import build_provider
    from recruitbot.stage1_parser.parser import ResumeParser
    from recruitbot.stage2_matcher.units import jd_clauses

    p = ResumeParser(cfg, nlp).parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "r.pdf")
    client = LLMClient(build_provider(cfg, False), prod_registry, call_logger, cfg.llm.json_retry_attempts)
    res = scorer.score(p, JD, jd_clauses(JD, nlp, cfg), None, 0.5, client)
    log = call_logger.read()
    assert log and all(e["prompt_id"] == "ats_advice" for e in log)
    if res.llm_explanations_valid:
        for c in res.criteria:
            if not c.passed:
                assert c.llm_advice and is_single_sentence(c.llm_advice) and len(c.llm_advice.split()) <= 40
    else:
        assert all(c.llm_advice is None for c in res.criteria)
