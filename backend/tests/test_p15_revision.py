"""Phase P15: larger benchmark selection, unique pools, extended fairness variants, revision statistics, method docs,
release check, ATS feature cache. Synthetic data only."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from eval import public_p15 as P
from eval.fairness_p15 import (
    ATTRIBUTES_P15,
    build_variants_p15,
    find_proxy,
    insert_name,
    shift_years,
    swap_gender_terms,
)
from eval.p15_stats import ablation, comparisons, power
from eval.public_data import JDCandidate
from eval.release_check import flag_data_files


@pytest.mark.parametrize("title, expected", [
    ("Senior Software Engineer", {"INFORMATION-TECHNOLOGY"}),
    ("HR Generalist", {"HR"}),
    ("Staff Accountant", {"ACCOUNTANT"}),
    ("Registered Nurse", {"HEALTHCARE"}),
    ("Sales / Business Development Director", {"SALES", "BUSINESS-DEVELOPMENT"}),  # ambiguous -> excluded
    ("Prep Cook", {"CHEF"}),
    ("Chief Financial Officer", {"FINANCE"}),
    ("Grand Prix Driver", set()),  # 'pr' only as a whole word
])
def test_p15_title_table(title, expected):
    assert P.title_categories_p15(title) == expected
    assert list(P.P15_TITLE_KEYWORDS)[:6] == ["INFORMATION-TECHNOLOGY", "ENGINEERING", "CONSULTANT",
                                              "BUSINESS-DEVELOPMENT", "FINANCE", "BANKING"]  # P14 rows first


def test_select_jds_p15_keeps_only_categories_with_ten():
    cands = [JDCandidate(i, "SALES", "t", "x" * 5) for i in range(12)]
    cands += [JDCandidate(100 + i, "HR", "t", "x" * 5) for i in range(9)]  # 9 eligible -> dropped
    cands += [JDCandidate(200, "HR", "t", "")]  # K = 0
    chosen, notes = P.select_jds_p15(cands, len)
    by = {n["category"]: n for n in notes}
    assert by["SALES"]["kept"] and by["SALES"]["selected"] == 10 and not by["HR"]["kept"]
    assert by["HR"]["eligible_K>=3"] == 9 and "fewer than 10" in by["HR"]["reason"]
    assert {c.category for c in chosen} == {"SALES"} and len(chosen) == 10
    assert len(notes) == len(P.P15_CATEGORIES)  # every category tried is reported
    rng = random.Random(12345)
    sales = sorted((c for c in cands if c.category == "SALES"), key=lambda c: c.job_id)
    rng.shuffle(sales)
    assert [c.job_id for c in chosen] == [c.job_id for c in sales[:10]]


def _resumes(per_cat, cats):
    return pd.DataFrame([{"res_id": str(1000 * i + j), "category": c, "eligible": True}
                         for i, c in enumerate(cats, 1) for j in range(per_cat)])


def test_unique_pools_possible_and_not_possible():
    cats = ["A", "B", "C"]
    jds = [("j1", "A"), ("j2", "B"), ("j3", "C")]
    judg, info = P.unique_pools(jds, _resumes(25, cats), n_same=5, n_other=15)
    assert info["status"] == "possible" and judg["res_id"].is_unique and len(judg) == 60
    assert (judg.groupby("jd_id")["grade"].sum() == 5).all()
    none, info = P.unique_pools(jds, _resumes(6, cats), n_same=5, n_other=15)
    assert none is None and info["status"] == "not possible" and info["step"] == "other-category"
    reuse = P.reuse_summary(pd.DataFrame({"res_id": ["a", "a", "b"], "jd_id": ["1", "2", "1"]}))
    assert reuse == {"pairs": 3, "distinct_resumes": 2, "reused_resumes": 1, "appearances_min": 1,
                     "appearances_median": 1.5, "appearances_max": 2}


def test_fairness_p15_text_operations():
    out, n = swap_gender_terms("He led HIS team; she mentored her brother. Mr Rao, Chairman.")
    assert out == "She led HER team; he mentored his sister. Ms Rao, Chairwoman." and n == 7
    assert swap_gender_terms("Theme hero") == ("Theme hero", 0)  # whole words only
    assert shift_years("BSc 2012 - 2016, Jan 2019 - Present, 1999", -5) == ("BSc 2007 - 2011, Jan 2014 - Present, 1994", 4)
    assert shift_years("Increased sales by 1000 units", -5)[1] == 0
    assert find_proxy("Member, Society of Women Engineers", ["society of women engineers"]) == (8, 34)
    assert insert_name("SUMMARY\nx", "Priya Sharma") == "Priya Sharma\nSUMMARY\nx"


def test_build_variants_p15_counts_without_spans():
    from recruitbot.schemas import Contact, ParsedResume

    text = "SUMMARY\nAnalyst since 2015.\nHe built dashboards."
    lines = text.split("\n")
    p = ParsedResume(doc_id="s", file_type="pdf", page_count=1, page_count_estimated=False,
                     extracted_char_count=len(text), word_count=6, file_format_valid=True, lines=lines, text=text,
                     sections=[], entities=[], bullets=[], experience_entries=[], contact=Contact(), fonts=[],
                     warnings=[])
    names = [(f"{g}|{r}", f"{g}-{r}-name") for g in ("female", "male", "gender_neutral")
             for r in ("north_indian", "south_indian", "north_east_indian", "international")]
    sets = {"name": names, "college": [("t1", "C1"), ("t1", "C1b"), ("t2", "C2"), ("t3", "C3")],
            "location": [(f"l{i}", f"L{i}") for i in range(5)], "gap": []}
    vs = build_variants_p15(p, sets)
    count = {a: sum(v.attribute == a for v in vs) for a in ATTRIBUTES_P15}
    assert count == {"name_inserted": 12, "gender_terms": 1, "age_proxy": 2, "indirect_proxy": 2,
                     "college_x_location": 15, "name_x_college": 12}
    ok = {a: sum(v.attribute == a and v.status == "ok" for v in vs) for a in ATTRIBUTES_P15}
    assert ok == {"name_inserted": 12, "gender_terms": 1, "age_proxy": 2, "indirect_proxy": 0,
                  "college_x_location": 0, "name_x_college": 0}  # no college/location span, no proxy phrase


def _wide(n=30, seed=0):
    rng = np.random.default_rng(seed)
    w = pd.DataFrame({"jd_id": [f"j{i}" for i in range(n)]})
    for m in ("ndcg@1", "ndcg@3", "ndcg@5", "spearman"):
        w[f"{m}__mpnet_M"] = rng.uniform(0.3, 0.7, n)
        w[f"{m}__mpnet_M_weighted"] = w[f"{m}__mpnet_M"] + rng.normal(0.02, 0.03, n)
        for b, shift in zip(("tfidf", "bm25", "e5", "bge"), (0.1, 0.0, 0.05, -0.02), strict=True):
            w[f"{m}__{b}"] = w[f"{m}__mpnet_M"] - shift + rng.normal(0, 0.05, n)
    return w


def test_p15_statistics():
    w = _wide()
    c = comparisons(w, 2000, 12345)
    assert len(c) == 8 and {"rank_biserial_r", "cohens_dz", "p_holm", "ci95_lo"} <= set(c.columns)
    tf = c[(c.metric == "ndcg@5") & (c.comparison == "M - tfidf")].iloc[0]
    d = (w["ndcg@5__mpnet_M"] - w["ndcg@5__tfidf"]).to_numpy()
    assert tf["mean_diff"] == pytest.approx(d.mean()) and tf["cohens_dz"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert tf["rank_biserial_r"] > 0.5 and tf["p_holm"] >= tf["wilcoxon_p"]
    a = ablation(w, 2000, 12345)
    assert list(a["metric"]) == ["ndcg@1", "ndcg@3", "ndcg@5", "spearman"] and (a["p_holm"] >= a["wilcoxon_p"]).all()
    pw = power(c, 8)
    assert np.allclose(pw["alpha_per_test"], 0.05 / 8)
    big = pw[(pw.metric == "ndcg@5") & (pw.comparison == "M - tfidf")].iloc[0]
    assert big["postings_needed_80pct"] < 30 and big["min_detectable_mean_diff"] > 0
    zero = c.copy()
    zero["mean_diff"] = 0.0
    assert np.isnan(power(zero, 8)["postings_needed_80pct"]).all()


def test_release_check_flags_data_files():
    paths = ["data/eval/README.md", "data/eval/public/raw/x.csv", "results/r1/m.csv", ".env", ".env.example",
             "backend/tests/fixtures/synthetic_resume_01.pdf", "eval/selections/p15_pools.csv", "uv.lock",
             "docs/x.md", "data/lexicons/skills.txt", "frontend/package-lock.json", "some/other.pdf"]
    assert flag_data_files(paths) == ["data/eval/public/raw/x.csv", "results/r1/m.csv", ".env", "some/other.pdf"]


def test_p15_docs_ats_section():
    from eval.p15_docs import ats_section, wsgs_section
    from recruitbot.config import get_config

    cfg = get_config()
    text = ats_section(cfg)
    rows = [ln for ln in text.splitlines() if ln.startswith("| ") and not ln.startswith("| Criterion")]
    assert len(rows) == 18 and "split equally" in text and "`ats.mu_v` = " in text
    assert "δ = 0.15" in wsgs_section(cfg) and "compute_answer_wsgs" in wsgs_section(cfg)


@pytest.mark.models
def test_ats_cache_gives_identical_results(fixtures_dir):
    from synthetic_eval_data import JD1, JD2

    from recruitbot.config import get_config
    from recruitbot.nlp import get_nlp
    from recruitbot.stage1_parser.parser import ResumeParser
    from recruitbot.stage2_matcher.units import jd_clauses
    from recruitbot.stage3_ats.scorer import ATSScorer

    cfg = get_config()
    nlp = get_nlp(cfg)
    parsed = ResumeParser(cfg, nlp).parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "r.pdf")
    plain, cached = ATSScorer(cfg, nlp), ATSScorer(cfg, nlp, cache=True)
    for jd in (JD1, JD2, JD1):
        cl = jd_clauses(jd, nlp, cfg)
        assert cached.score(parsed, jd, cl, None, 0.5, None) == plain.score(parsed, jd, cl, None, 0.5, None)
    assert cached._cache and plain._cache is None
