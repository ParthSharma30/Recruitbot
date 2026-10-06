"""Phase P9: evaluation harness. Every script runs on tiny SYNTHETIC data in a temporary directory, writes nothing
to results/, and fails loudly when pointed at an empty data directory (including the real, empty data/eval/)."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.metrics import ndcg_score
from synthetic_eval_data import build_all, build_interview, build_sus

from eval import (
    ablations,
    ats_eval,
    fairness_audit,
    figures,
    interview_eval,
    llm_reliability,
    make_paper_tables,
    matching_eval,
    ner_eval,
    participant_flow,
    reproduce,
    sensitivity,
    stats,
    sus,
)
from eval.common import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    DataMissingError,
    SyntheticDataError,
    guard_paths,
)
from eval.manifest import sha256_file
from eval.matching_eval import ndcg_at_k
from recruitbot.config import REPO_ROOT
from recruitbot.llm.call_log import CallLogger
from recruitbot.llm.client import LLMClient
from recruitbot.llm.prompts import PromptRegistry
from synthetic_helpers import SyntheticRoutingProvider

ALL_SCRIPTS = [ner_eval, matching_eval, ats_eval, interview_eval, llm_reliability, sensitivity, sus,
               fairness_audit, participant_flow]
NEED_RUN_ID = [stats, ablations, figures, make_paper_tables]


def _results_snapshot():
    return sorted(p.name for p in DEFAULT_RESULTS_DIR.iterdir())


@pytest.fixture(autouse=True)
def results_untouched():
    before = _results_snapshot()
    yield
    assert _results_snapshot() == before, "a test wrote to results/"


# ---------------------------------------------------------------- stats (spec 15.8)


def test_sus_all_threes_is_50():
    from recruitbot.study import sus_score

    assert sus_score([3] * 10) == 50.0


def test_paired_compare_picks_test_by_normality():
    rng = np.random.default_rng(0)
    before = rng.normal(50, 5, 40)
    normal = stats.paired_compare(before + rng.normal(2, 1, 40), before, 2000, 12345)
    assert normal["test"] == "paired_t" and normal["effect_name"] == "cohen_dz" and normal["shapiro_p"] >= 0.05
    skew_diff = np.concatenate([np.zeros(30), rng.exponential(20, 10)]) + rng.normal(0, 0.01, 40)
    skewed = stats.paired_compare(before + skew_diff, before, 2000, 12345)
    assert skewed["test"] == "wilcoxon_signed_rank" and skewed["effect_name"] == "rank_biserial_r"
    lo, hi = normal["ci95_mean_diff"]
    assert lo < normal["mean_diff"] < hi


def test_between_compare_and_hedges_g():
    x = np.array([5.1, 6.0, 5.5, 6.2, 5.8, 6.1])
    y = np.array([4.0, 4.5, 4.2, 4.8, 4.1, 4.4])
    res = stats.between_compare(x, y, 2000, 12345)
    assert res["test"] in ("welch_t", "mann_whitney_u") and res["effect_name"] == "hedges_g"
    g, lo, hi = stats.hedges_g(x, y)
    sp = np.sqrt(((5 * x.var(ddof=1)) + (5 * y.var(ddof=1))) / 10)
    assert g == pytest.approx((x.mean() - y.mean()) / sp * (1 - 3 / (4 * 12 - 9)))
    assert lo < g < hi


def test_holm_and_power_and_bootstrap():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.mde_paired(30) > stats.mde_paired(120) > 0
    assert stats.mde_between(20, 20) > 0
    a = stats.bootstrap_ci([1, 2, 3, 4, 5], 1000, 12345)
    assert a == stats.bootstrap_ci([1, 2, 3, 4, 5], 1000, 12345)  # deterministic with the fixed seed
    s = stats.sus_summary([50, 60, 70], 1000, 12345)
    assert s["mean"] == 60 and s["median"] == 60 and s["n"] == 3
    assert stats.fisher_z_mean([0.5, 0.5]) == pytest.approx(0.5)


# ---------------------------------------------------------------- NDCG (Section 16)


@given(st.lists(st.tuples(st.integers(0, 2), st.floats(-5, 5, allow_nan=False)), min_size=2, max_size=12),
       st.sampled_from([1, 3, 5]))
def test_ndcg_equals_sklearn(pairs, k):
    grades = np.array([g for g, _ in pairs], float)
    scores = np.array([s for _, s in pairs], float)
    if (2 ** grades - 1).sum() == 0:
        assert np.isnan(ndcg_at_k(grades, scores, k))
        return
    assert ndcg_at_k(grades, scores, k) == pytest.approx(ndcg_score([2 ** grades - 1], [scores], k=k), abs=1e-9)


# ---------------------------------------------------------------- guards and fail-loudly


def test_guard_blocks_results_from_non_real_data(tmp_path):
    with pytest.raises(SyntheticDataError):
        guard_paths(tmp_path, DEFAULT_RESULTS_DIR)
    with pytest.raises(SyntheticDataError):
        guard_paths(REPO_ROOT / "backend" / "tests" / "fixtures", DEFAULT_RESULTS_DIR / "x")
    guard_paths(tmp_path, tmp_path / "out")  # synthetic data -> temporary results is fine


def test_guard_rejects_synthetic_files_in_real_data_dir(tmp_path, monkeypatch):
    import eval.common as common

    fake_real = tmp_path / "eval_real"
    (fake_real / "matching").mkdir(parents=True)
    (fake_real / "matching" / "synthetic_judgments.csv").write_text("x", encoding="utf-8")
    monkeypatch.setattr(common, "DEFAULT_DATA_DIR", fake_real)
    with pytest.raises(SyntheticDataError):
        guard_paths(fake_real, tmp_path / "out")


@pytest.mark.parametrize("module", ALL_SCRIPTS, ids=lambda m: m.__name__)
def test_scripts_fail_loudly_on_empty_data(module, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataMissingError) as info:
        module.main(data_dir=empty, results_dir=tmp_path / "results")
    assert "missing evaluation data" in str(info.value.code)
    tables = list((tmp_path / "results").rglob("*.csv")) if (tmp_path / "results").exists() else []
    assert tables == []  # nothing written


@pytest.mark.parametrize("module", NEED_RUN_ID, ids=lambda m: m.__name__)
def test_downstream_scripts_fail_loudly_without_inputs(module, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataMissingError):
        module.main(data_dir=empty, results_dir=tmp_path / "results")
    extra = {"exploratory": True} if module is stats else {}
    with pytest.raises(DataMissingError):
        module.main(data_dir=empty, results_dir=tmp_path / "results", run_id="r1", **extra)


def test_make_reproduce_fails_loudly_on_the_real_empty_data_eval(tmp_path):
    # data/eval/public/ (Phase P14 public data, used only with DATA=data/eval/public) is not study data and is never
    # read when reproducing from data/eval itself
    real = sorted(str(p.relative_to(DEFAULT_DATA_DIR).as_posix()) for p in DEFAULT_DATA_DIR.rglob("*")
                  if p.is_file() and p.relative_to(DEFAULT_DATA_DIR).parts[0] != "public")
    if real != ["README.md", "fairness/variants.yaml"]:
        pytest.skip("data/eval contains real data on this machine")
    with pytest.raises(DataMissingError) as info:
        reproduce.run_all(DEFAULT_DATA_DIR, tmp_path / "results", run_id="r-empty")
    assert "ner_gold" in str(info.value.code)
    # only the data-free power planning ran before the first data-dependent analysis stopped the pipeline
    written = {p.parent.name for p in (tmp_path / "results").rglob("*.csv")}
    assert written <= {"power_planning"}


# ---------------------------------------------------------------- scripts on synthetic data (no models)


def _answer_from_prompt(prompt: str) -> str:
    m = re.search(r"<<<\s*(.*?)\s*>>>", prompt, re.S)
    return m.group(1) if m else ""


def _star_reply(prompt: str) -> str:
    words = _answer_from_prompt(prompt).split()
    return json.dumps({"situation": " ".join(words[:2]), "task": "", "action": " ".join(words[2:4]), "result": ""})


def _factory(cfg, out_dir):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))

    def make(label):
        prov = SyntheticRoutingProvider([("Rate how well", json.dumps({"structure": 6})), ("STAR", _star_reply)])
        return LLMClient(prov, reg, CallLogger(out_dir / f"synthetic_calls_{label}.jsonl"), 2)
    return make


@pytest.fixture
def interview_data(tmp_path):
    root = tmp_path / "data"
    build_interview(root)
    build_sus(root)
    return root


def _manifest_ok(out_dir, data_root):
    m = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in ("run_id", "git_commit", "config_hash", "package_versions", "model_identifiers", "decoding_params",
                "seeds", "hardware", "input_file_hashes", "timestamp"):
        assert m[key], key
    for rel, digest in m["input_file_hashes"].items():
        p = data_root / rel
        if p.is_file():
            assert sha256_file(p) == digest
    return m


def test_interview_sus_reliability_stats_figures_tables_without_models(interview_data, tmp_path, cfg):
    res = tmp_path / "results"
    run_id = "synthetic-run"
    out = interview_eval.main(interview_data, res, run_id)
    gains = pd.read_csv(out / "participant_gains.csv", skiprows=1)
    assert set(gains["condition"]) == {"treatment", "control"} and len(gains) == 6
    assert (out / "formula_vs_human.csv").read_text(encoding="utf-8").startswith("# run_id=synthetic-run")
    assert "semantic similarity to the reference answer" in (out / "README.md").read_text(encoding="utf-8")
    _manifest_ok(out, interview_data)

    out = sus.main(interview_data, res, run_id)
    summary = pd.read_csv(out / "sus_summary.csv", skiprows=1)
    assert summary.loc[summary["group"] == "all", "n"].iloc[0] == 4

    out = llm_reliability.main(interview_data, res, run_id, min_answers=10,
                               client_factory=_factory(cfg, tmp_path))
    stab = pd.read_csv(out / "repeated_run_stability.csv", skiprows=1)
    assert stab["model_config"].iloc[0].startswith("local: llama3:8b-instruct-q4_K_M")
    assert stab["span_agreement_all_components"].iloc[0] == 1.0  # the scripted model is deterministic
    assert json.loads((out / "inter_model.json").read_text())["status"].startswith("not run")
    assert len(pd.read_csv(out / "prompt_sensitivity.csv", skiprows=1)) == 3
    validity = pd.read_csv(out / "validity_rates.csv", skiprows=1)
    adv = validity[validity["prompt_id"] == "ats_advice"].iloc[0]
    assert adv["valid_first_attempt"] == 0.0 and adv["valid_after_retries"] == 1.0

    hyp_path = tmp_path / "hyp.yaml"
    hyp_path.write_text(
        "status: draft\nalpha: 0.05\nhypotheses:\n"
        "  - {id: T1, primary: true, statement: synthetic, test: between, source: interview_eval/participant_gains.csv,"
        " value: gain_D_comp, group_col: condition, groups: [treatment, control], alternative: greater}\n"
        "  - {id: T2, primary: true, statement: synthetic, test: between, source: interview_eval/participant_gains.csv,"
        " value: gain_human_overall, group_col: condition, groups: [treatment, control], alternative: greater}\n",
        encoding="utf-8")
    with pytest.raises(stats.HypothesesNotFrozenError):
        stats.main(interview_data, res, run_id, hypotheses=hyp_path)  # draft: confirmatory analysis refused
    out = stats.main(interview_data, res, run_id, hypotheses=hyp_path, exploratory=True)
    hres = pd.read_csv(out / "hypotheses_results.csv", skiprows=1)
    assert set(hres["label"]) == {stats.EXPLORATORY_LABEL}
    assert list(hres["id"]) == ["T1", "T2"] and hres["p_holm"].notna().all()
    assert (hres["p_holm"] >= hres["p"]).all()
    m = json.loads((out / "manifest.json").read_text())
    assert m["extra"]["hypotheses_sha256"] == sha256_file(hyp_path)

    out = figures.main(interview_data, res, run_id)
    assert (out / "trajectories_D_comp.pdf").is_file() and (out / "trajectories_D_comp.png").is_file()
    from PIL import Image

    assert "run_id=synthetic-run" in Image.open(out / "trajectories_D_comp.png").info.get("Description", "")

    out = make_paper_tables.main(interview_data, res, run_id)
    for tex in out.glob("*.tex"):
        assert tex.read_text(encoding="utf-8").startswith("% generated from run_id=synthetic-run, commit=")
    assert {p.stem for p in out.glob("*.tex")} >= {"interview_gains", "formula_vs_human", "sus", "hypotheses",
                                                   "llm_reliability"}


# ---------------------------------------------------------------- full harness on synthetic data (real models)


@pytest.mark.models
def test_full_harness_on_synthetic_data(tmp_path, cfg):
    data = build_all(tmp_path / "data")
    res = tmp_path / "results"
    run_id = "synthetic-full"
    out = ner_eval.main(data, res, run_id)
    avgs = pd.read_csv(out / "ner_averages.csv", skiprows=1)
    assert list(avgs["average"]) == ["micro", "macro", "weighted (by gold support)"]
    kappa = pd.read_csv(out / "inter_annotator_kappa.csv", skiprows=1)
    assert 0 < kappa["cohen_kappa_bio"].iloc[0] < 1
    sec = json.loads((out / "section_detection.json").read_text())
    assert sec["gold_headers"] == 6 and sec["recall_header_line"] == 1.0
    assert "no claim of generalization" in (out / "README.md").read_text(encoding="utf-8")

    out = matching_eval.main(data, res, run_id)
    summary = pd.read_csv(out / "summary.csv", skiprows=1)
    assert set(summary["system"]) == set(matching_eval.SYSTEMS)
    m = _manifest_ok(out, data)
    assert m["extra"]["warnings"]  # fewer than 15 JDs and 3 raters are flagged
    assert m["model_identifiers"]["e5"] == "intfloat/e5-base-v2"

    out = ats_eval.main(data, res, run_id)
    scores = pd.read_csv(out / "participant_scores.csv", skiprows=1)
    assert (scores["A_post"] != scores["A_pre"]).all() and scores["rating_post"].gt(scores["rating_pre"]).all()
    assert "partly endogenous" in (out / "README.md").read_text(encoding="utf-8")

    interview_eval.main(data, res, run_id)
    sus.main(data, res, run_id)
    out = ablations.main(data, res, run_id, client_factory=_factory(cfg, tmp_path))
    assert json.loads((out / "4_feedback_explanation_reference.json").read_text())["status"].startswith("not run")
    assert len(pd.read_csv(out / "3_structure_vs_human.csv", skiprows=1)) == 2

    out = sensitivity.main(data, res, run_id)
    sens = pd.read_csv(out / "sensitivity.csv", skiprows=1)
    assert {"alpha", "lambda", "beta", "tau", "gamma", "delta", "phi"} <= set(sens["parameter"])
    default_alpha = sens[(sens["parameter"] == "alpha") & (sens["is_default"].astype(str) == "True")]
    assert default_alpha["kendall_tau_vs_default"].iloc[0] == pytest.approx(1.0)
    assert default_alpha["gap_top5_jaccard_vs_default"].iloc[0] == 1.0

    out = stats.main(data, res, run_id, exploratory=True)
    hres = pd.read_csv(out / "hypotheses_results.csv", skiprows=1)
    assert set(hres["id"]) == {"H1", "H2", "H3", "H4", "S1", "S2", "S3", "S4"}
    assert hres.loc[hres["id"] == "H3", "test"].iloc[0] == "ancova_ols_hc3"
    assert set(hres.loc[hres["primary"], "id"]) == {"H2", "H3"}  # Phase P13.1
    h4 = hres[hres["id"] == "H4"].iloc[0]
    assert h4["status"].startswith(("estimated (validation", "not run")) and pd.isna(h4["p_holm"])
    assert hres.loc[hres["id"] == "H1", "role_label"].iloc[0] == "endogenous by construction"
    figures.main(data, res, run_id)
    out = make_paper_tables.main(data, res, run_id)
    assert {"matching", "ner", "resume_study", "hypotheses"} <= {p.stem for p in out.glob("*.tex")}
