"""Phase P14: public-data preparation follows docs/ANALYSIS_PLAN_P14.md exactly; NOT_RUN.yaml handling in reproduce;
fairness pairs/settings/source=public; latency evaluation. Synthetic data only (no public data in the tests)."""

from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from eval import public_data as P
from eval import reproduce
from eval.common import DataMissingError, load_not_run

# ---------------------------------------------------------------- plan §3: title -> category table


@pytest.mark.parametrize("title, expected", [
    ("Senior Software Engineer", {"INFORMATION-TECHNOLOGY"}),
    ("Front End Developer (React)", {"INFORMATION-TECHNOLOGY"}),
    ("IT Support Technician", {"INFORMATION-TECHNOLOGY"}),
    ("Mechanical Engineer", {"ENGINEERING"}),
    ("Engineer", set()),                                   # bare "engineer" is in no list
    ("Management Consultant", {"CONSULTANT"}),
    ("Business Development Manager", {"BUSINESS-DEVELOPMENT"}),
    ("Financial Analyst", {"FINANCE"}),
    ("Bank Teller", {"BANKING"}),
    ("Software Consultant", {"INFORMATION-TECHNOLOGY", "CONSULTANT"}),  # ambiguous -> excluded later
    ("Banking Finance Associate", {"BANKING", "FINANCE"}),
    ("Digital Marketing Executive", set()),
    ("Commit Manager", set()),                             # "it" only as a whole word with "support/manager"
    ("Bankruptcy clerk", set()),                           # "bank" only as a whole word
])
def test_title_categories(title, expected):
    assert P.title_categories(title) == expected


def _postings():
    rows = [
        (1, "Software Developer", 0), (2, "Software Developer", 0), (3, "Software Consultant", 0),
        (4, "Fraud Software Developer", 1), (5, "Chef", 0), (6, "Financial Analyst", 0), (7, "Bank Teller", 0),
    ]
    df = pd.DataFrame([{"job_id": j, "title": t, "description": f"Description {j}.", "requirements": "Req.",
                        "fraudulent": f, "benefits": "Free lunch", "company_profile": "We are great"}
                       for j, t, f in rows])
    df.loc[df["job_id"] == 2, "description"] = "Description 1."  # job 2 duplicates job 1
    return df


def test_jd_candidates_apply_every_exclusion_rule():
    cands, log = P.jd_candidates(_postings())
    assert [(c.job_id, c.category) for c in cands] == [(1, "INFORMATION-TECHNOLOGY"), (6, "FINANCE"), (7, "BANKING")]
    reasons = dict(zip(log["job_id"], log["reason"], strict=True))
    assert reasons[2] == "duplicate of a smaller job_id" and reasons[4] == "fraudulent"
    assert reasons[3].startswith("ambiguous title") and reasons[5] == "title matches no category"
    c1 = next(c for c in cands if c.job_id == 1)
    assert c1.text == "Software Developer\nDescription 1.\nReq." and "lunch" not in c1.text and "great" not in c1.text


def test_select_jds_is_seeded_filters_k_and_reports_shortfall():
    cands = [P.JDCandidate(i, cat, f"t{i}", "x" * (i % 7)) for i, cat in
             enumerate([c for c in P.TARGET_CATEGORIES for _ in range(9)], start=100)]
    cands += [P.JDCandidate(999, "BANKING", "t", "")]  # K = 0 -> not eligible
    k = lambda text: len(text)  # noqa: E731 - synthetic clause count
    chosen, notes = P.select_jds(cands, k)
    again, _ = P.select_jds(list(reversed(cands)), k)  # input order does not matter (sorted by job_id first)
    assert [c.job_id for c in chosen] == [c.job_id for c in again]
    assert all(k(c.text) >= P.MIN_JD_CLAUSES for c in chosen) and 999 not in {c.job_id for c in chosen}
    by_cat = {n["category"]: n for n in notes}
    assert all(n["selected"] + n["shortfall"] == 5 for n in notes)
    assert sum(n["selected"] for n in notes) == len(chosen)
    # reproduce the plan's rule by hand for the first category
    rng = random.Random(12345)
    first = sorted((c for c in cands if c.category == P.TARGET_CATEGORIES[0] and k(c.text) >= 3), key=lambda c: c.job_id)
    rng.shuffle(first)
    assert [c.job_id for c in chosen if c.category == P.TARGET_CATEGORIES[0]] == [c.job_id for c in first[:5]]
    assert by_cat[P.TARGET_CATEGORIES[0]]["eligible_K>=3"] == len(first)


def _resumes(per_cat=12, extra=("CHEF", "HR")):
    cats = P.TARGET_CATEGORIES + list(extra)
    rows = [{"res_id": str(1000 * i + j), "category": c, "eligible": j != 0, "path": f"{c}/{1000 * i + j}.pdf"}
            for i, c in enumerate(cats, start=1) for j in range(per_cat)]
    return pd.DataFrame(rows)


def test_pools_follow_the_plan():
    res = _resumes()
    jds = [(f"emscad_{i}", c) for i, c in enumerate(P.TARGET_CATEGORIES)]
    j = P.build_pools(jds, res)
    assert j.equals(P.build_pools(list(reversed(jds)), res))  # seeded, sorted by jd_id
    assert set(j["rater_id"]) == {"category_label"}
    for _jd_id, g in j.groupby("jd_id"):
        assert len(g) == 20 and g["res_id"].is_unique
        assert (g["grade"] == 1).sum() == 5 and (g["grade"] == (g["resume_category"] == g["jd_category"])).all()
    ineligible = set(res.loc[~res["eligible"], "res_id"])
    assert not ineligible & set(j["res_id"])
    with pytest.raises(DataMissingError, match="not enough eligible"):
        P.build_pools([("emscad_x", "BANKING")], res[res["category"] != "BANKING"].pipe(
            lambda d: pd.concat([d, res[res["category"] == "BANKING"].head(3)])))


def test_fairness_sample_is_ten_per_category_and_seeded():
    res = _resumes()
    s = P.fairness_sample(res)
    assert len(s) == 60 and s == P.fairness_sample(res.sample(frac=1, random_state=3))
    assert all(sum(1 for _, c in s if c == cat) == 10 for cat in P.TARGET_CATEGORIES)
    with pytest.raises(DataMissingError):
        P.fairness_sample(_resumes(per_cat=5))


# ---------------------------------------------------------------- SOURCE.md


def test_write_source_records_licence_and_sha256(tmp_path):
    for key in P.DATASETS:
        d = tmp_path / "raw" / key
        d.mkdir(parents=True)
        (d / "data.csv").write_text(f"synthetic {key}\n", encoding="utf-8")
        (d / "dataset-metadata.json").write_text(json.dumps({"id_no": 7, "licenses": [{"name": "CC0-1.0"}]}))
    out = P.write_source(tmp_path).read_text(encoding="utf-8")
    assert out.count("CC0: Public Domain (as stated on the Kaggle page") == 2 and "Licence (Kaggle API metadata): CC0-1.0" in out
    assert P.sha256_file(tmp_path / "raw" / "resumes" / "data.csv") in out and "livecareer" in out
    assert "dataset-metadata.json" not in out.split("| File |")[1]
    with pytest.raises(DataMissingError):
        P.write_source(tmp_path / "empty")


# ---------------------------------------------------------------- NOT_RUN.yaml


def test_not_run_file_is_validated(tmp_path):
    assert load_not_run(tmp_path) == {}
    (tmp_path / "NOT_RUN.yaml").write_text("ner_eval: 'not run: no licensed data'\n", encoding="utf-8")
    assert reproduce.load_not_run(tmp_path) == {"ner_eval": "not run: no licensed data"}
    (tmp_path / "NOT_RUN.yaml").write_text("ner_evaluation: x\n", encoding="utf-8")
    with pytest.raises(DataMissingError, match="unknown pipeline step"):
        reproduce.load_not_run(tmp_path)
    (tmp_path / "NOT_RUN.yaml").write_text("ner_eval: ''\n", encoding="utf-8")
    with pytest.raises(DataMissingError, match="a reason is required"):
        reproduce.load_not_run(tmp_path)
    assert set(P.NOT_RUN) <= {n for n, _ in reproduce.PIPELINE}


def test_reproduce_records_not_run_and_still_fails_loudly_otherwise(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    listed = {n: f"not run: synthetic reason {n}" for n, _ in reproduce.PIPELINE if n not in ("power_planning", "matching_eval")}
    (data / "NOT_RUN.yaml").write_text(yaml.safe_dump(listed), encoding="utf-8")
    with pytest.raises(DataMissingError, match="matching evaluation data"):  # not listed and missing -> loud
        reproduce.run_all(data, tmp_path / "results", "r1")
    out = tmp_path / "results" / "r1"
    assert (out / "power_planning" / "sample_sizes.csv").is_file()
    note = json.loads((out / "ner_eval" / "not_run.json").read_text(encoding="utf-8"))
    assert note == {"status": "not run", "reason": "not run: synthetic reason ner_eval"}
    assert json.loads((out / "ner_eval" / "manifest.json").read_text(encoding="utf-8"))["extra"]["status"] == "not run"
    # with every data-dependent step listed, the run completes and each listed step has its not_run.json
    listed["matching_eval"] = "not run: synthetic"
    (data / "NOT_RUN.yaml").write_text(yaml.safe_dump(listed), encoding="utf-8")
    assert reproduce.run_all(data, tmp_path / "results", "r2") == "r2"
    for name in listed:
        assert (tmp_path / "results" / "r2" / name / "not_run.json").is_file(), name
    assert (tmp_path / "results" / "r2" / "power_planning" / "sample_sizes.csv").is_file()


# ---------------------------------------------------------------- with the real models


FIX = Path(__file__).parent / "fixtures"


@pytest.mark.models
def test_prepare_end_to_end_on_synthetic_public_layout(tmp_path):
    """A miniature public layout (synthetic PDFs copied into category folders, synthetic postings) goes through
    prepare(): eligibility by real parsing, JD selection with K >= 3, pools, fairness sample and harness layout."""
    pub = tmp_path / "public"
    pdf_root = pub / "raw" / "resumes" / "data" / "data"
    pdfs = [FIX / "synthetic_resume_01.pdf", FIX / "synthetic_resume_02_two_column.pdf"]
    cats = P.TARGET_CATEGORIES + ["CHEF"]
    for i, cat in enumerate(cats):
        (pdf_root / cat).mkdir(parents=True)
        for j in range(16):
            shutil.copyfile(pdfs[j % 2], pdf_root / cat / f"{(i + 1) * 100 + j}.pdf")
        shutil.copyfile(FIX / "synthetic_resume_03_scanned.pdf", pdf_root / cat / f"{(i + 1) * 100 + 99}.pdf")
    jd_body = ("- Build batch data pipelines in Python and SQL on AWS.\n- You must have experience with Kafka.\n"
               "- Own data quality checks for critical tables.\n- Present findings to managers every week.")
    titles = {"INFORMATION-TECHNOLOGY": "Software Developer", "ENGINEERING": "Process Engineer",
              "CONSULTANT": "Consultant", "BUSINESS-DEVELOPMENT": "Business Development Lead",
              "FINANCE": "Financial Analyst", "BANKING": "Bank Teller"}
    rows = [{"job_id": n, "title": t, "description": f"Synthetic posting {n}.", "requirements": jd_body,
             "fraudulent": 0} for k, (cat, t) in enumerate(titles.items()) for n in range(k * 10, k * 10 + 7)]
    rows.append({"job_id": 999, "title": "Software Consultant", "description": "x", "requirements": jd_body,
                 "fraudulent": 0})
    (pub / "raw" / "postings").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(pub / "raw" / "postings" / "fake_job_postings.csv", index=False)

    P.prepare(pub)
    elig = pd.read_csv(pub / "selection" / "resume_eligibility.csv", dtype={"res_id": str})
    assert len(elig) == 7 * 17 and set(elig.loc[elig["res_id"].str.endswith("99"), "eligible"].astype(str)) == {"False"}
    sel = pd.read_csv(pub / "selection" / "selected_jds.csv")
    assert len(sel) == 30 and (sel.groupby("category").size() == 5).all() and 999 not in set(sel["job_id"])
    j = pd.read_csv(pub / "matching" / "judgments.csv", dtype={"res_id": str})
    assert len(j) == 600 and set(j.columns) == {"rater_id", "jd_id", "res_id", "grade"}
    assert len(list((pub / "matching" / "resumes").glob("*.pdf"))) == j["res_id"].nunique()
    assert len(list((pub / "matching" / "jds").glob("*.txt"))) == 30
    assert len(list((pub / "fairness" / "resumes").glob("*.pdf"))) == 60
    pairs = pd.read_csv(pub / "fairness" / "pairs.csv")
    assert len(pairs) == 300  # each fairness resume x the 5 JDs of its category
    assert yaml.safe_load((pub / "fairness" / "settings.yaml").read_text())["interview_stage"]["run"] is False
    assert yaml.safe_load((pub / "NOT_RUN.yaml").read_text()) == P.NOT_RUN
    lat = pd.read_csv(pub / "latency" / "pairs.csv")
    assert len(lat) == 600 and lat["llm_stages"].sum() == 30
    summary = json.loads((pub / "selection" / "summary.json").read_text())
    assert summary["resumes_eligible"] == 7 * 16 and summary["seed"] == 12345
    # a second prepare reuses the eligibility cache and produces identical selections
    before = (pub / "matching" / "judgments.csv").read_bytes()
    P.prepare(pub)
    assert (pub / "matching" / "judgments.csv").read_bytes() == before


@pytest.mark.models
def test_fairness_public_source_pairs_and_interview_setting(tmp_path):
    """fairness/consent.csv source=public is accepted; fairness/pairs.csv restricts the pairs and rank pools;
    fairness/settings.yaml switches the interview stage off with its reason (recorded in the manifest)."""
    from synthetic_eval_data import build_fairness

    from eval import fairness_audit

    data = tmp_path / "data"
    build_fairness(data)
    f = data / "fairness"
    consent = pd.read_csv(f / "consent.csv")
    consent["source"] = ["", "", "public"]  # the 'no consent' resume becomes a public-dataset resume
    consent.to_csv(f / "consent.csv", index=False)
    pd.DataFrame({"res_id": ["synthetic_fa1", "synthetic_fa3_noconsent"], "jd_id": ["synthetic_jd2"] * 2}).to_csv(
        f / "pairs.csv", index=False)
    (f / "settings.yaml").write_text(yaml.safe_dump({"interview_stage": {"run": False, "reason": "synthetic reason"}}),
                                     encoding="utf-8")
    (f / "logged_answers.csv").unlink()  # not needed when the interview stage is not run
    out = fairness_audit.main(data, tmp_path / "results", "fp")
    per = pd.read_csv(out / "per_pair.csv", skiprows=1)
    assert set(zip(per["res_id"], per["jd_id"], strict=True)) == {("synthetic_fa1", "synthetic_jd2"),
                                                                  ("synthetic_fa3_noconsent", "synthetic_jd2")}
    assert not (out / "refused_no_consent.csv").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["interview_stage"] == "not run: synthetic reason"
    assert manifest["extra"]["pairs"] == "fairness/pairs.csv"
    assert "share_targets_changed" not in per.columns
    names = per[(per["attribute"] == "name") & (per["status"] == "ok")]
    assert not names.empty and names["delta_kappa"].abs().max() == 0 and names["delta_A"].abs().max() == 0
    (f / "settings.yaml").write_text(yaml.safe_dump({"interview_stage": {"run": False}}), encoding="utf-8")
    with pytest.raises(DataMissingError, match="no reason"):
        fairness_audit.main(data, tmp_path / "results", "fp2")


@pytest.mark.models
def test_latency_eval_times_every_stage(tmp_path):
    from synthetic_eval_data import build_matching
    from test_p7_api import _synthetic_routes

    from eval import latency_eval
    from recruitbot.config import get_config
    from recruitbot.llm.call_log import CallLogger
    from recruitbot.llm.client import LLMClient
    from recruitbot.llm.prompts import PromptRegistry

    data = tmp_path / "data"
    build_matching(data)
    (data / "latency").mkdir()
    pd.DataFrame({"jd_id": ["synthetic_jd1", "synthetic_jd1", "synthetic_jd2"],
                  "res_id": ["synthetic_res1", "synthetic_res3", "synthetic_res1"],
                  "llm_stages": [True, False, False]}).to_csv(data / "latency" / "pairs.csv", index=False)
    (data / "matching" / "resumes" / "synthetic_res2.docx").unlink()
    cfg = get_config()

    def factory(label):
        return LLMClient(_synthetic_routes(), PromptRegistry(cfg.path(cfg.llm.prompts_dir)),
                         CallLogger(tmp_path / f"calls_{label}.jsonl"), 2)

    out = latency_eval.main(data, tmp_path / "results", "lat", client_factory=factory)
    s = pd.read_csv(out / "latency_summary.csv", skiprows=1).set_index("stage")
    assert s.loc["stage1_parse", "n"] == 2 and s.loc["stage2_jd_clauses", "n"] == 2
    assert s.loc["stage2_match", "n"] == 3 and s.loc["stage3_ats_rules", "n"] == 3
    assert s.loc["stage3_ats_with_llm_advice", "n"] == 1 and s.loc["stage4_pool_building", "n"] == 1
    assert (s["median_ms"] > 0).all() and (s["p95_ms"] >= s["median_ms"]).all()
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["extra"]["stage5_feedback"].startswith("not run") and m["hardware"]
    with pytest.raises(DataMissingError):
        latency_eval.main(tmp_path / "empty", tmp_path / "results", "lat2")


@pytest.mark.models
def test_ablations_record_interview_parts_as_not_run_only_when_listed(tmp_path):
    from synthetic_eval_data import build_matching

    from eval import ablations, matching_eval

    data = tmp_path / "data"
    build_matching(data)
    matching_eval.main(data, tmp_path / "results", "ab")
    with pytest.raises(DataMissingError, match="interview study data"):  # not listed -> still loud
        ablations.main(data, tmp_path / "results", "ab")
    (data / "NOT_RUN.yaml").write_text("interview_eval: 'not run: requires human participants'\n", encoding="utf-8")
    out = ablations.main(data, tmp_path / "results", "ab")
    assert (out / "1_matching_M_vs_M_weighted.csv").is_file()
    for name in ("2_routing", "3_structure_vs_human", "4_feedback_explanation_reference"):
        assert json.loads((out / f"{name}.json").read_text())["status"] == "not run: requires human participants"


def test_download_uses_kaggle_and_writes_source(tmp_path, monkeypatch, capsys):
    """The Kaggle CLI is replaced by a fake (no network, no token); download() then writes SOURCE.md."""
    calls = []

    class Done:
        def __init__(self, code=0, err=""):
            self.returncode, self.stdout, self.stderr = code, "", err

    def fake_run(cmd, capture_output, text):
        calls.append(cmd)
        if "list" in cmd:
            ref = cmd[cmd.index("-s") + 1]
            done = Done()
            done.stdout = f"ref,title,size,lastUpdated\nother/x,x,1,2020-01-01\n{ref},t,10,2021-08-08 10:52:47\n"
            return done
        dest = Path(cmd[cmd.index("-p") + 1])
        if "download" in cmd:
            (dest / "file.csv").write_text("synthetic\n", encoding="utf-8")
        else:
            (dest / "dataset-metadata.json").write_text(json.dumps({"licenses": [{"name": "CC0-1.0"}]}))
        return Done()

    monkeypatch.setattr(P.subprocess, "run", fake_run)
    out = P.download(tmp_path)
    assert out.name == "SOURCE.md" and len(calls) == 6
    assert "last updated 2021-08-08 10:52:47" in out.read_text(encoding="utf-8")
    assert [c[c.index("-d") + 1] for c in calls if "download" in c] == [d["ref"] for d in P.DATASETS.values()]
    assert P.main(["source", "--public-dir", str(tmp_path)]) == 0 and "done:" in capsys.readouterr().out

    monkeypatch.setattr(P.subprocess, "run", lambda cmd, capture_output, text: Done(1, "401 Unauthorized"))
    with pytest.raises(DataMissingError, match="401 Unauthorized"):
        P.download(tmp_path / "x")
    assert P.main(["download", "--public-dir", str(tmp_path / "y")]) == 2
    assert "401 Unauthorized" in capsys.readouterr().err
    assert P.main(["prepare", "--public-dir", str(tmp_path / "z")]) == 2  # no raw data -> loud


def _write_results_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# run_id=synthetic\n" + df.to_csv(index=False), encoding="utf-8")


def test_results_for_paper_reads_every_number_from_files(tmp_path):
    """RESULTS_FOR_PAPER.md is generated only from results files; a synthetic run folder is used here."""
    from eval import results_for_paper as R

    base, pub = tmp_path / "results" / "rid", tmp_path / "public"
    (pub / "selection").mkdir(parents=True)
    (pub / "selection" / "summary.json").write_text(json.dumps({
        "resumes_total": 10, "resumes_eligible": 9, "ineligible_by_reason": {"file_format_valid is false": 1},
        "jds_selected": 6, "pool_rows": 120, "unique_pool_resumes": 9}))
    rows = [{"system": s, "metric": m, "value": 0.5 + i / 100, "ci95_lo": 0.4, "ci95_hi": 0.6, "n_jds": 6}
            for i, s in enumerate(R.SYSTEM_NAMES) for m in ("ndcg@1", "ndcg@3", "ndcg@5", "spearman_fisher_z")]
    _write_results_csv(base / "matching_eval" / "summary.csv", pd.DataFrame(rows))
    (base / "matching_eval" / "agreement.json").write_text(json.dumps({"n_raters": 1}))
    (base / "matching_eval" / "manifest.json").write_text(json.dumps({"git_commit": "abc123", "hardware": {"cpu_count": 8}}))
    _write_results_csv(base / "ablations" / "1_matching_M_vs_M_weighted.csv", pd.DataFrame([
        {"metric": "ndcg@5", "n_jds": 6, "mean_diff": 0.0251, "ci95_mean_diff": "(-0.01, 0.06)", "test": "wilcoxon",
         "p": 0.06}]))
    (base / "ablations" / "2_routing.json").write_text(json.dumps({"status": "not run: requires human participants"}))
    _write_results_csv(base / "sensitivity" / "sensitivity.csv", pd.DataFrame([
        {"parameter": "alpha", "value": 0.5, "ndcg@5": 0.51, "kendall_tau_vs_default": 0.9,
         "gap_top5_jaccard_vs_default": 0.8, "share_high_readiness": 0.1, "note": ""},
        {"parameter": "alpha", "value": 0.7, "ndcg@5": 0.53, "kendall_tau_vs_default": 1.0,
         "gap_top5_jaccard_vs_default": 1.0, "share_high_readiness": 0.1, "note": ""},
        {"parameter": "delta", "value": "not run", "ndcg@5": None, "kendall_tau_vs_default": None,
         "gap_top5_jaccard_vs_default": None, "share_high_readiness": None, "note": "interview_study data missing"}]))
    _write_results_csv(base / "fairness_audit" / "summary.csv", pd.DataFrame([
        {"attribute": "name", "level": "female", "score": "A", "n_pairs": 0, "n_not_applicable": 50,
         "status": "not applicable for every resume"},
        {"attribute": "gap", "level": "gap_6_months", "score": "A", "n_pairs": 40, "n_not_applicable": 10,
         "max_abs_change": 2.1428, "mean_abs_change": 0.3, "share_readiness_flip": 0.025, "status": "tested",
         "p_holm_within_attribute": 0.0123, "mean_change": -0.0962, "ci95_lo": -0.1187, "ci95_hi": -0.0744}]))
    (base / "fairness_audit" / "manifest.json").write_text(json.dumps({"extra": {"interview_stage": "not run: x"}}))
    _write_results_csv(base / "latency_eval" / "latency_summary.csv", pd.DataFrame([
        {"stage": "stage1_parse", "n": 9, "median_ms": 812.4, "p95_ms": 1500.0},
        {"stage": "stage5_feedback", "n": 0}]))
    (base / "latency_eval" / "manifest.json").write_text(json.dumps({"hardware": {"processor": "synthetic CPU"},
                                                                     "extra": {"stage5_feedback": "not run: y"}}))
    _write_results_csv(base / "power_planning" / "sample_sizes.csv", pd.DataFrame([
        {"alpha": 0.025, "scenario": "ANCOVA", "effect": "d = 0.6", "unit": "per group", "analysable": 41,
         "to_recruit": 52}]))
    (base / "ner_eval").mkdir()
    (base / "ner_eval" / "not_run.json").write_text(json.dumps({"status": "not run", "reason": "not run: no data"}))

    text = R.build("rid", tmp_path / "results", pub)
    assert "run `rid`" in text and "abc123" in text and "| 1 | Resume PDFs parsed | 10 |" in text
    assert "RecruitBot M, nDCG@5 | 0.500 [0.400, 0.600]" in text
    assert "changed the mean per-JD ndcg@5 by 0.025 (95% CI [-0.010, 0.060]" in text
    assert "kept nDCG@5 between 0.510 and 0.530" in text and "Sensitivity to delta was not run" in text
    assert "The name audit was not applicable for any resume (50 variant-pairs" in text
    assert "so no effect of name on A is reported" in text
    assert not re.search(r"\{[a-z_]+\}", text)  # no unfilled f-string placeholder anywhere
    assert "changed A by at most 2.1428" in text and "synthetic CPU" in text
    assert "smallest Holm-adjusted Wilcoxon p across levels was 0.0123 (gap_6_months)" in text
    assert "changed A by -0.0962 on average (95% CI [-0.1187, -0.0744]" in text and "p = 0.0123" in text
    assert "stage1_parse took a median of 812.4 ms" in text and "stage5_feedback" not in text.split("## 7")[0].split(
        "## 6")[1].split("|---|")[1]
    assert "41 analysable per group (52 to recruit)" in text and "`ner_eval` — not run: no data" in text
    assert all(c in text for c in R.DO_NOT_CLAIM)
    # every table row names a file under the run folder or the public selection
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| #"):
            assert "`" in line, line
    assert R.main(["--run-id", "missing", "--results-dir", str(tmp_path / "results")]) == 2
    out = tmp_path / "R.md"
    assert R.main(["--run-id", "rid", "--results-dir", str(tmp_path / "results"), "--public-dir", str(pub),
                   "--out", str(out)]) == 0 and out.read_text(encoding="utf-8") == text


def test_results_for_paper_p14b_sections(tmp_path):
    from eval import results_for_paper as R

    base = tmp_path / "rid"
    _write_results_csv(base / "matching_addons" / "random_baseline.csv", pd.DataFrame([
        {"jd_id": "j", **{f"ndcg@{k}_analytic": 0.25 for k in (1, 3, 5)}, **{f"ndcg@{k}_simulated": 0.251 for k in (1, 3, 5)}}]))
    (base / "matching_addons" / "manifest.json").write_text(json.dumps({"git_commit": "synthetic-commit-id"}))
    _write_results_csv(base / "matching_addons" / "paired_vs_baselines.csv", pd.DataFrame([
        {"metric": "ndcg@5", "baseline": "tfidf", "mean_diff": 0.0762, "ci95_lo": -0.0052, "ci95_hi": 0.1548,
         "wilcoxon_p": 0.078, "p_holm": 0.3721}]))
    _write_results_csv(base / "score_distributions" / "distributions.csv", pd.DataFrame([
        {"group": "all", "score": "CRI", "n": 600, "min": 0.232, "q1": 0.38, "median": 0.417, "q3": 0.445, "max": 0.521}]))
    (base / "score_distributions" / "cri_threshold.json").write_text(json.dumps({
        "threshold": 0.75, "gamma": 0.55, "share_cri_above": 0.0, "max_CRI": 0.521, "max_M": 0.58, "max_A": 56.2,
        "A_needed_at_max_M": 95.8}))
    _write_results_csv(base / "fairness_explain" / "criteria_summary.csv", pd.DataFrame([
        {"criterion": "K4", "n_pairs_changed": 195, "share_of_changed_pairs": 0.78,
         "mean_contribution_when_changed": -0.784, "max_abs_contribution": 7.5},
        {"criterion": "F1", "n_pairs_changed": 0, "share_of_changed_pairs": 0.0, "mean_contribution_when_changed": 0.0,
         "max_abs_contribution": 0.0}]))
    (base / "fairness_explain" / "check.json").write_text(json.dumps({
        "changed_pairs": 250, "college_pairs": 2655, "unchanged_sample": 100, "max_abs_diff_delta_A_vs_audit": 2e-16,
        "pairs_with_section_change": 0, "pairs_with_word_count_change": 190}))
    _write_results_csv(base / "fairness_explain" / "keyword_changes.csv", pd.DataFrame([
        {"term": "technology", "n_pairs_added": 127, "n_pairs_removed": 0}]))
    (base / "fairness_explain" / "largest_pair.json").write_text(json.dumps({
        "res_id": "1", "jd_id": "j", "original_span": "Solano College", "replacement": "Lovely Professional University",
        "delta_A": -9.1667, "k_res_added": "switch", "k_res_removed": "assembly",
        "criteria": [{"id": "K4", "x_base": 1.0, "x_variant": 0.0}]}))
    doc = R.Doc("rid", base)
    R._additions_p14b(doc, base)
    text = "\n".join(doc.lines)
    assert "commit `synthetic-co`" in text and "expected nDCG@5 of 0.250 (mean over 1,000 random permutations: 0.251)" in text
    assert "exceeded TF-IDF in ndcg@5 by 0.076" in text and "p = 0.372" in text
    assert "No pair exceeded the 'high readiness' threshold CRI > 0.75 (largest CRI 0.521)" in text and "A ≥ 95.8" in text
    assert "Criterion K4 changed in 195 of the 250" in text and "Criterion F1" not in text
    assert "'technology' +127/−0" in text and "'assembly', part of neither institution name" in text
    empty = R.Doc("x", tmp_path / "none")
    R._additions_p14b(empty, tmp_path / "none")
    assert empty.lines == []  # nothing computed -> no section

