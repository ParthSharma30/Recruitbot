"""Statistics requested in the second revision (Phase P15, docs/ANALYSIS_PLAN_P15.md §1.3 and §2).

For each benchmark (P14 30 postings; P15; P15 unique-resume pools if run), from ``matching_eval/per_jd_wide.csv``:
- M vs TF-IDF, BM25, e5, bge on nDCG@5 and Spearman: mean difference, bootstrap 95% CI, Wilcoxon p, Holm over the 8,
  rank-biserial r, Cohen's d_z;
- M_weighted vs M on nDCG@1/3/5 and Spearman: the same, Holm over the 4 (unadjusted p shown);
- power: postings needed for 80% power at α = 0.05/8 (Wilcoxon via ARE 0.864) and the minimum detectable difference;
and, for the P15 benchmark, nDCG@1/3/5 and Spearman per category (bootstrap CIs over that category's postings),
including the random ranking.

  python -m eval.p15_stats --run-id <P15 run> --p14-run <P14 run> [--unique-run <run>] --data-dir data/eval/public_p15
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.power import TTestPower

from .common import DEFAULT_RESULTS_DIR, DataMissingError, read_results_csv, start_run
from .stats import bootstrap_ci, cohens_dz, fisher_z_mean, holm, rank_biserial_paired

BASELINES = ("tfidf", "bm25", "e5", "bge")
ARE = 0.864
POWER = 0.80
ALPHA = 0.05


def _diff_stats(d: np.ndarray, n_resamples: int, seed: int) -> dict:
    lo, hi = bootstrap_ci(d, n_resamples, seed)
    nz = d[d != 0]
    return {"n": int(d.size), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)) if d.size > 1 else np.nan,
            "ci95_lo": lo, "ci95_hi": hi, "n_nonzero": int(nz.size),
            "wilcoxon_p": float(st.wilcoxon(nz).pvalue) if nz.size else float("nan"),
            "rank_biserial_r": rank_biserial_paired(d), "cohens_dz": cohens_dz(d)}


def _holm(df: pd.DataFrame) -> pd.DataFrame:
    ok = df["wilcoxon_p"].notna()
    df["p_holm"] = float("nan")
    df.loc[ok, "p_holm"] = holm(df.loc[ok, "wilcoxon_p"].tolist())
    return df


def comparisons(wide: pd.DataFrame, n_resamples: int, seed: int) -> pd.DataFrame:
    rows = []
    for metric in ("ndcg@5", "spearman"):
        for base in BASELINES:
            sub = wide[[f"{metric}__mpnet_M", f"{metric}__{base}"]].dropna()
            d = (sub.iloc[:, 0] - sub.iloc[:, 1]).to_numpy(float)
            rows.append({"metric": metric, "comparison": f"M - {base}", **_diff_stats(d, n_resamples, seed)})
    return _holm(pd.DataFrame(rows))


def ablation(wide: pd.DataFrame, n_resamples: int, seed: int) -> pd.DataFrame:
    rows = []
    for metric in ("ndcg@1", "ndcg@3", "ndcg@5", "spearman"):
        sub = wide[[f"{metric}__mpnet_M_weighted", f"{metric}__mpnet_M"]].dropna()
        d = (sub.iloc[:, 0] - sub.iloc[:, 1]).to_numpy(float)
        rows.append({"metric": metric, "comparison": "M_weighted - M", **_diff_stats(d, n_resamples, seed)})
    return _holm(pd.DataFrame(rows))


def power(comp: pd.DataFrame, m: int) -> pd.DataFrame:
    alpha = ALPHA / m
    tp = TTestPower()
    rows = []
    for r in comp.to_dict("records"):
        n_ach, sd, mean = r["n"], r["sd_diff"], abs(r["mean_diff"])
        dz = mean / sd if sd and sd > 0 else float("nan")
        if not dz or math.isnan(dz):
            n_needed = float("nan")
        else:
            n_t = float(tp.solve_power(effect_size=dz, alpha=alpha, power=POWER, alternative="two-sided"))
            n_needed = math.ceil(n_t / ARE - 1e-9)
        d_min = float(tp.solve_power(effect_size=None, nobs=n_ach * ARE, alpha=alpha, power=POWER,
                                     alternative="two-sided"))
        rows.append({"metric": r["metric"], "comparison": r["comparison"], "alpha_per_test": alpha,
                     "observed_mean_diff": r["mean_diff"], "observed_sd_diff": sd, "observed_dz": dz,
                     "postings_achieved": n_ach, "postings_needed_80pct": n_needed,
                     "min_detectable_dz": d_min, "min_detectable_mean_diff": d_min * sd})
    return pd.DataFrame(rows)


def per_category(per_jd: pd.DataFrame, random_bl: pd.DataFrame, cats: pd.DataFrame, n_resamples: int,
                 seed: int) -> pd.DataFrame:
    rb = random_bl.rename(columns={f"ndcg@{k}_analytic": f"ndcg@{k}" for k in (1, 3, 5)})
    rb = rb.assign(system="random_analytic", spearman=np.nan)[["jd_id", "system", "ndcg@1", "ndcg@3", "ndcg@5",
                                                               "spearman"]]
    allm = pd.concat([per_jd[["jd_id", "system", "ndcg@1", "ndcg@3", "ndcg@5", "spearman"]], rb])
    allm = allm.merge(cats[["jd_id", "category"]], on="jd_id")
    rows = []
    for (cat, system), g in allm.groupby(["category", "system"], sort=True):
        for metric in ("ndcg@1", "ndcg@3", "ndcg@5", "spearman"):
            v = g[metric].dropna().to_numpy(float)
            if not v.size:
                continue
            if metric == "spearman":
                val = fisher_z_mean(v.tolist())
                lo, hi = bootstrap_ci(v, n_resamples, seed, stat=lambda a, axis: np.tanh(
                    np.mean(np.arctanh(np.clip(a, -0.999999, 0.999999)), axis=axis)))
            else:
                val = float(v.mean())
                lo, hi = bootstrap_ci(v, n_resamples, seed)
            rows.append({"category": cat, "system": system, "metric": metric, "value": val, "ci95_lo": lo,
                         "ci95_hi": hi, "n_postings": int(v.size)})
    return pd.DataFrame(rows)


def _wide(results_dir: Path, run_id: str, run) -> pd.DataFrame:
    p = results_dir / run_id / "matching_eval" / "per_jd_wide.csv"
    if not p.is_file():
        raise DataMissingError(f"{p} not found: run matching_eval for run {run_id} first")
    return read_results_csv(run.track(p))


def main(data_dir: Path, results_dir: Path, run_id: str, p14_run: str, unique_run: str | None = None,
         config: Path | None = None) -> Path:
    run = start_run("p15_stats", data_dir, results_dir, run_id, config)
    rp = run.cfg.reproducibility
    benches = {"p14": p14_run, "p15": run_id}
    if unique_run:
        benches["p15_unique"] = unique_run
    for name, rid in benches.items():
        wide = _wide(Path(results_dir), rid, run)
        comp = comparisons(wide, rp.bootstrap_resamples, rp.global_seed)
        run.write_csv(f"{name}_comparisons.csv", comp)
        run.write_csv(f"{name}_ablation.csv", ablation(wide, rp.bootstrap_resamples, rp.global_seed))
        run.write_csv(f"{name}_power.csv", power(comp, len(comp)))
    base = Path(results_dir) / run_id / "matching_eval"
    per_jd = read_results_csv(run.track(base / "per_jd_metrics.csv"))
    rbl = read_results_csv(run.track(base / "random_baseline.csv"))
    cats = pd.read_csv(run.track(Path(data_dir) / "selection" / "selected_jds.csv"))
    run.write_csv("p15_per_category.csv", per_category(per_jd, rbl, cats, rp.bootstrap_resamples, rp.global_seed))
    run.extra.update({"benchmarks": benches})
    run.finish()
    return run.out


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--p14-run", required=True)
    ap.add_argument("--unique-run", default=None)
    a = ap.parse_args(argv)
    try:
        out = main(a.data_dir, a.results_dir, a.run_id, a.p14_run, a.unique_run)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
