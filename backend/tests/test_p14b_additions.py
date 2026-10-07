"""Phase P14b: random-ranking baseline, paired comparisons vs baselines, score distributions, college-effect
explanation. Synthetic data only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from eval.common import DataMissingError
from eval.matching_eval import (
    BASELINES,
    expected_random_ndcg,
    ndcg_at_k,
    paired_vs_baselines,
    random_baseline,
)
from eval.stats import holm


def test_expected_random_ndcg_closed_form():
    # k = 1: P(relevant at rank 1) = r/n, IDCG@1 = 1
    assert expected_random_ndcg(20, 5, 1) == pytest.approx(0.25)
    # all relevant -> every ranking is ideal
    assert expected_random_ndcg(4, 4, 3) == pytest.approx(1.0)
    disc = 1 / np.log2(np.arange(2, 7))
    assert expected_random_ndcg(20, 5, 5) == pytest.approx(0.25 * disc.sum() / disc.sum())
    assert expected_random_ndcg(20, 2, 5) == pytest.approx(0.1 * disc.sum() / disc[:2].sum())
    assert np.isnan(expected_random_ndcg(20, 0, 5))


def test_random_baseline_matches_simulation_and_is_seeded():
    judg = pd.DataFrame([{"rater_id": "category_label", "jd_id": f"jd{j}", "res_id": f"r{i}", "grade": int(i < 5)}
                         for j in range(3) for i in range(20)])
    rb = random_baseline(judg, 1000, 12345)
    assert list(rb["jd_id"]) == ["jd0", "jd1", "jd2"] and set(rb["n_relevant"]) == {5}
    for k in (1, 3, 5):
        assert (rb[f"ndcg@{k}_simulated"] - rb[f"ndcg@{k}_analytic"]).abs().max() < 0.03  # 1,000 permutations
    assert rb.equals(random_baseline(judg, 1000, 12345))
    assert not rb.equals(random_baseline(judg, 1000, 1))
    # the simulation uses the systems' own ndcg_at_k
    rng = np.random.default_rng(12345)
    order = sorted(f"r{i}" for i in range(20))  # resumes in the code's (sorted) order
    g = np.array([1.0 if int(r[1:]) < 5 else 0.0 for r in order])
    first = np.mean([ndcg_at_k(g, rng.permutation(20).astype(float), 1) for _ in range(1000)])
    assert rb.loc[0, "ndcg@1_simulated"] == pytest.approx(first)


def test_paired_vs_baselines():
    rng = np.random.default_rng(0)
    n = 30
    wide = pd.DataFrame({"jd_id": [f"j{i}" for i in range(n)]})
    for metric in ("ndcg@5", "spearman"):
        wide[f"{metric}__mpnet_M"] = rng.uniform(0.4, 0.7, n)
        for b, shift in zip(BASELINES, (0.1, 0.0, 0.05, -0.02), strict=True):
            wide[f"{metric}__{b}"] = wide[f"{metric}__mpnet_M"] - shift + rng.normal(0, 0.03, n)
    out = paired_vs_baselines(wide, 2000, 12345)
    assert len(out) == 8 and set(out["baseline"]) == set(BASELINES)
    tf = out[(out.metric == "ndcg@5") & (out.baseline == "tfidf")].iloc[0]
    d = (wide["ndcg@5__mpnet_M"] - wide["ndcg@5__tfidf"]).to_numpy()
    assert tf["mean_diff"] == pytest.approx(d.mean()) and tf["ci95_lo"] < d.mean() < tf["ci95_hi"]
    assert tf["wilcoxon_p"] < 0.001 and tf["n_jds"] == n
    assert list(out["p_holm"]) == pytest.approx(holm(out["wilcoxon_p"].tolist()))
    # identical columns -> all differences zero -> no test, never a number
    same = wide.copy()
    same["ndcg@5__bm25"] = same["ndcg@5__mpnet_M"]
    z = paired_vs_baselines(same, 100, 1)
    assert np.isnan(z[(z.metric == "ndcg@5") & (z.baseline == "bm25")]["wilcoxon_p"].iloc[0])


# ---------------------------------------------------------------- with the real models


@pytest.mark.models
def test_matching_addons_and_score_distributions_on_synthetic_data(tmp_path):
    from synthetic_eval_data import build_matching

    from eval import matching_addons, matching_eval, score_distributions

    data, res = tmp_path / "data", tmp_path / "results"
    build_matching(data)
    out = matching_eval.main(data, res, "pb")
    assert (out / "random_baseline.csv").is_file() and (out / "paired_vs_baselines.csv").is_file()
    add = matching_addons.main(data, res, "pb")
    for name in ("random_baseline.csv", "paired_vs_baselines.csv"):  # same functions, same tables
        assert (add / name).read_text(encoding="utf-8").split("\n", 1)[1] == \
            (out / name).read_text(encoding="utf-8").split("\n", 1)[1]
    with pytest.raises(DataMissingError):
        matching_addons.main(data, res, "missing-run")

    sd = score_distributions.main(data, res, "pb")
    check = json.loads((sd / "check.json").read_text(encoding="utf-8"))
    assert check["pairs"] == 6 and check["max_abs_diff_M_vs_matching_eval"] < 1e-9
    dist = pd.read_csv(sd / "distributions.csv", skiprows=1)
    allr = dist[dist["group"] == "all"].set_index("score")
    per = pd.read_csv(sd / "per_pair_scores.csv", skiprows=1)
    for s in ("M", "A", "CRI"):
        assert allr.loc[s, "min"] == pytest.approx(per[s].min()) and allr.loc[s, "max"] == pytest.approx(per[s].max())
        assert allr.loc[s, "min"] <= allr.loc[s, "q1"] <= allr.loc[s, "median"] <= allr.loc[s, "q3"] <= allr.loc[s, "max"]
    assert (per["CRI"] - (0.55 * per["M"] + 0.45 * per["A"] / 100)).abs().max() < 1e-12
    thr = json.loads((sd / "cri_threshold.json").read_text(encoding="utf-8"))
    assert thr["A_needed_at_max_M"] == pytest.approx((0.75 - 0.55 * per["M"].max()) / 0.45 * 100)
    assert thr["share_cri_above"] == pytest.approx(float((per["CRI"] > 0.75).mean()))


@pytest.mark.models
def test_fairness_explain_reproduces_the_audit_and_adds_up(tmp_path):
    from synthetic_eval_data import build_fairness

    from eval import fairness_audit, fairness_explain

    data, res = tmp_path / "data", tmp_path / "results"
    build_fairness(data)
    f = data / "fairness"
    pd.DataFrame({"res_id": ["synthetic_fa1", "synthetic_fa2"], "jd_id": ["synthetic_jd2", "synthetic_jd2"]}).to_csv(
        f / "pairs.csv", index=False)
    (f / "settings.yaml").write_text(yaml.safe_dump({"interview_stage": {"run": False, "reason": "synthetic"}}),
                                     encoding="utf-8")
    with pytest.raises(DataMissingError, match="fairness_audit"):
        fairness_explain.main(data, res, "fx")
    fairness_audit.main(data, res, "fx")
    out = fairness_explain.main(data, res, "fx")
    check = json.loads((out / "check.json").read_text(encoding="utf-8"))
    assert check["max_abs_diff_delta_A_vs_audit"] < 1e-9 and check["max_abs_sum_contributions_minus_delta_A"] < 1e-6
    assert check["unchanged_sample_pairs_with_any_criterion_change"] == 0
    per = pd.read_csv(out / "per_pair_criteria.csv", skiprows=1)
    audit = pd.read_csv(res / "fx" / "fairness_audit" / "per_pair.csv", skiprows=1)
    col = audit[(audit["attribute"] == "college") & (audit["status"] == "ok")]
    n_changed = int(((col[["delta_M", "delta_A", "delta_kappa", "delta_CRI"]] != 0).any(axis=1)).sum())
    assert (per["group"] == "changed").sum() == n_changed
    assert (per["group"] == "unchanged_sample").sum() == min(100, len(col) - n_changed)
    summary = pd.read_csv(out / "criteria_summary.csv", skiprows=1)
    assert len(summary) == 18 and set(summary["criterion"]) == {c for c in summary["criterion"]}
    assert (per["original_span"].astype(str).str.len() > 0).all()
