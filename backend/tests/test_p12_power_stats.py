"""Phase P12.3: a-priori power planning, ANCOVA, hypotheses freeze rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from eval import power_planning as P
from eval import stats
from eval.common import DataMissingError

# Expected values (Phase P13.1): 2 primary hypotheses (H2, H3) -> alpha = 0.05/2 = 0.025.
EXPECTED = [("ANCOVA", "d = 0.6", 41, 52), ("ANCOVA", "d = 0.8", 24, 30),
            ("gain-score Mann-Whitney", "d = 0.6", 63, 79), ("paired Wilcoxon", "d_z = 0.5", 47, 53),
            ("paired Wilcoxon", "d_z = 0.4", 72, 80)]
EXPECTED_CORR = [("r = 0.3", 103), ("r = 0.4", 56)]


def test_power_table_reproduces_the_ethics_application():
    hyp = stats.load_hypotheses()
    alpha, n_primary = P.planning_alpha(hyp)
    assert n_primary == 2 and alpha == pytest.approx(0.025)
    t = P.table(alpha)
    for scenario, effect, analysable, recruit in EXPECTED:
        row = t[(t["scenario"] == scenario) & (t["effect"] == effect)].iloc[0]
        assert (row["analysable"], row["to_recruit"]) == (analysable, recruit), (scenario, effect)
    for effect, answers in EXPECTED_CORR:
        row = t[(t["scenario"].str.startswith("formula-vs-human")) & (t["effect"] == effect)].iloc[0]
        assert row["analysable"] == answers


def test_planning_alpha_checks_n_primary():
    with pytest.raises(DataMissingError):
        P.planning_alpha({"hypotheses": [{"primary": True}]})
    with pytest.raises(DataMissingError, match="n_primary = 3 but 2"):
        P.planning_alpha({"n_primary": 3, "hypotheses": [{"primary": True}, {"primary": True}, {"primary": False}]})


def test_power_planning_script_needs_no_data(tmp_path):
    out = P.main(tmp_path / "no_data_here", tmp_path / "results", "pp")
    t = pd.read_csv(out / "sample_sizes.csv", skiprows=1)
    assert len(t) == 11 and (out / "manifest.json").is_file()
    tex = (out / "sample_sizes.tex").read_text(encoding="utf-8")
    assert tex.startswith("% generated from run_id=pp") and r"$\alpha$ = 0.05/2" in tex


# ---------------------------------------------------------------- ANCOVA


def _ancova_data(seed=0, n=40, effect=1.0, slope_diff=0.0, skew=False):
    rng = np.random.default_rng(seed)
    g = np.array(["treatment"] * n + ["control"] * n)
    base = rng.normal(5, 1, 2 * n)
    treat = (g == "treatment").astype(float)
    noise = rng.exponential(1.5, 2 * n) if skew else rng.normal(0, 0.5, 2 * n)
    final = 1 + (0.6 + slope_diff * treat) * base + effect * treat + noise
    return pd.DataFrame({"final": final, "baseline": base, "condition": g})


def test_ancova_matches_statsmodels_hc3():
    df = _ancova_data()
    res = stats.ancova(df, "final", "baseline", "condition", "treatment", "control", 2000, 12345)
    ref = smf.ols("final ~ treat + baseline", data=df.assign(treat=(df.condition == "treatment").astype(float))).fit(
        cov_type="HC3")
    assert res["adjusted_difference"] == pytest.approx(ref.params["treat"])
    assert res["p"] == pytest.approx(ref.pvalues["treat"])
    lo, hi = res["ci95_adjusted_difference"]
    assert (lo, hi) == pytest.approx(tuple(ref.conf_int().loc["treat"]))
    assert 0.5 < res["adjusted_difference"] < 1.5 and 0 < res["partial_eta_squared"] < 1
    ft, fc = df.loc[df.condition == "treatment", "final"], df.loc[df.condition == "control", "final"]
    pooled = np.sqrt((39 * ft.var(ddof=1) + 39 * fc.var(ddof=1)) / 78)
    assert res["effect"] == pytest.approx(res["adjusted_difference"] / pooled)
    assert res["assumptions_ok"] and "fallback_test" not in res


def test_ancova_assumption_failure_runs_the_fallback():
    res = stats.ancova(_ancova_data(slope_diff=1.5), "final", "baseline", "condition", "treatment", "control",
                       2000, 12345)
    assert not res["assumptions_ok"] and "homogeneity of slopes" in res["assumption_failures"]
    assert res["fallback_test"].startswith("mann_whitney_u_on_gains") and 0 <= res["fallback_p"] <= 1
    assert "adjusted_difference" in res  # both are reported
    skew = stats.ancova(_ancova_data(skew=True, n=60), "final", "baseline", "condition", "treatment", "control",
                        2000, 12345)
    assert "normal residuals" in skew.get("assumption_failures", "")


def test_ancova_needs_three_per_group():
    with pytest.raises(ValueError):
        stats.ancova(_ancova_data(n=2), "final", "baseline", "condition", "treatment", "control", 100, 1)


def test_correlation_test():
    x = np.arange(10.0)
    res = stats.correlation_test(x, x + 0.1 * np.sin(x), "greater")
    assert res["effect"] == pytest.approx(1.0) and res["p"] < 0.001


# ---------------------------------------------------------------- freeze rule


def test_confirmatory_analysis_refused_while_draft():
    with pytest.raises(stats.HypothesesNotFrozenError):
        stats.check_frozen({"status": "draft"}, exploratory=False)
    with pytest.raises(stats.HypothesesNotFrozenError):
        stats.check_frozen({"status": "frozen", "frozen_on": None}, exploratory=False)
    assert stats.check_frozen({"status": "draft"}, exploratory=True) == "EXPLORATORY — hypotheses not frozen"
    assert stats.check_frozen({"status": "frozen", "frozen_on": "2026-11-01"}, exploratory=False) is None
    assert stats.load_hypotheses()["status"] == "draft"  # the shipped file stays a draft


def test_frozen_hypotheses_run_without_label(tmp_path):
    run_dir = tmp_path / "results" / "r"
    (run_dir / "interview_eval").mkdir(parents=True)
    df = _ancova_data(n=10).rename(columns={"final": "final_human_overall", "baseline": "baseline_human_overall"})
    with open(run_dir / "interview_eval" / "participant_primary.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# synthetic\n")
        df.to_csv(fh, index=False)
    hyp = tmp_path / "h.yaml"
    hyp.write_text("status: frozen\nfrozen_on: 2026-11-01\nalpha: 0.05\nn_primary: 1\nhypotheses:\n"
                   "  - {id: H, primary: true, statement: s, test: ancova, source: interview_eval/participant_primary.csv,"
                   " final: final_human_overall, baseline: baseline_human_overall, group_col: condition,"
                   " groups: [treatment, control]}\n", encoding="utf-8")
    out = stats.main(tmp_path / "data", tmp_path / "results", "r", hypotheses=hyp)
    res = pd.read_csv(out / "hypotheses_results.csv", skiprows=1)
    assert "label" not in res.columns and res["test"].iloc[0] == "ancova_ols_hc3"
    assert not (out / "README.md").exists()


# ---------------------------------------------------------------- Phase P13.1: hypothesis roles, validation estimate


def test_only_h2_and_h3_are_primary():
    hyp = stats.load_hypotheses()
    by_id = {h["id"]: h for h in hyp["hypotheses"]}
    assert hyp["status"] == "draft" and hyp["n_primary"] == 2
    assert {h["id"] for h in hyp["hypotheses"] if h["primary"]} == {"H2", "H3"}
    assert by_id["H3"]["test"] == "ancova" and by_id["H2"]["after"] == "rating_post"
    assert by_id["H1"]["primary"] is False and by_id["H1"]["label"] == "endogenous by construction"
    assert "endogenous by construction" in by_id["H1"]["statement"]
    assert by_id["H4"]["primary"] is False and by_id["H4"]["test"] == "validation_correlation"
    assert by_id["H4"]["target"] == 0.5


def test_recruitment_rounds_whole_participants():
    # 41 analysable / 0.8 = 51.25 -> 52 (dividing the unrounded 40.56 would give 51)
    assert P._recruit(40.561484, 0.2) == 52 and P._recruit(24.0, 0.2) == 30 and P._recruit(71.7, 0.1) == 80


def test_validation_correlation_has_ci_and_no_p_value():
    rng = np.random.default_rng(3)
    x = rng.normal(size=120)
    y = 0.8 * x + rng.normal(scale=0.5, size=120)
    res = stats.validation_correlation(x, y, 0.5, 2000, 7)
    assert np.isnan(res["p"]) and res["target"] == 0.5
    assert res["ci95_lo"] < res["effect"] < res["ci95_hi"]
    assert res["point_estimate_meets_target"] == (res["effect"] >= 0.5)
    assert res["ci_lower_bound_meets_target"] == (res["ci95_lo"] >= 0.5)
    again = stats.validation_correlation(x, y, 0.5, 2000, 7)  # seeded, reproducible
    assert {k: v for k, v in res.items() if k != "p"} == {k: v for k, v in again.items() if k != "p"}
    with pytest.raises(ValueError):
        stats.validation_correlation([1, 2], [1, 2], 0.5, 10, 1)


def test_validation_hypothesis_is_excluded_from_holm(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "interview_eval").mkdir(parents=True)
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    pd.DataFrame({"D_comp": x, "human_overall": x + rng.normal(size=40)}).to_csv(
        run_dir / "interview_eval" / "formula_human_pairs.csv", index=False)
    hyp = {"alpha": 0.05, "hypotheses": [
        {"id": "H4", "primary": False, "label": "validation result", "statement": "s", "test": "validation_correlation",
         "source": "interview_eval/formula_human_pairs.csv", "x": "D_comp", "y": "human_overall", "target": 0.5}]}
    out = stats.evaluate_hypotheses(run_dir, hyp, 500, 1)
    row = out.iloc[0]
    assert row["status"] == "estimated (validation; no significance test)" and row["role_label"] == "validation result"
    assert np.isnan(row["p"]) and np.isnan(row["p_holm"]) and not row["significant_holm"]
