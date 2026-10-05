"""Statistics (spec 15.8).

- Paired: Shapiro–Wilk on the differences; p < 0.05 -> Wilcoxon signed-rank + rank-biserial r, else paired t +
  Cohen's d_z; always the bootstrap 95% CI of the mean difference (10,000 resamples, seed 12345).
- Between groups: same rule -> Mann–Whitney U or Welch t; Hedges' g with its CI.
- Holm–Bonferroni across the primary hypotheses (raw and adjusted p).
- Sensitivity power analysis: minimum detectable effect at 80% power for the achieved n.
- SUS summary: mean, SD, median, bootstrap CI.

CLI: `python -m eval.stats --run-id <id>` evaluates config/hypotheses.yaml against that run's outputs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats as st
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower, TTestPower

from recruitbot.config import REPO_ROOT

from .common import DataMissingError, cli, read_results_csv, start_run
from .manifest import sha256_file

NORMALITY_ALPHA = 0.05
HYPOTHESES_PATH = REPO_ROOT / "config" / "hypotheses.yaml"


# ---------------------------------------------------------------------------------------------- bootstrap


def bootstrap_ci(values, n_resamples: int, seed: int, stat=np.mean, level: float = 0.95) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("bootstrap of an empty sample")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    boots = stat(x[idx], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def bootstrap_ci_diff(x, y, n_resamples: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """CI of mean(x) − mean(y) for independent groups (resampling each group)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, x.size, size=(n_resamples, x.size))].mean(axis=1)
    by = y[rng.integers(0, y.size, size=(n_resamples, y.size))].mean(axis=1)
    a = (1 - level) / 2
    d = bx - by
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


# ---------------------------------------------------------------------------------------------- effects


def rank_biserial_paired(d) -> float:
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = st.rankdata(np.abs(d))
    w_plus, w_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((w_plus - w_minus) / (w_plus + w_minus))


def cohens_dz(d) -> float:
    d = np.asarray(d, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def hedges_g(x, y, level: float = 0.95) -> tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = x.size, y.size
    sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return float("nan"), float("nan"), float("nan")
    d = (x.mean() - y.mean()) / sp
    j = 1 - 3 / (4 * (nx + ny) - 9)
    g = j * d
    se = math.sqrt((nx + ny) / (nx * ny) + g ** 2 / (2 * (nx + ny)))
    z = st.norm.ppf(1 - (1 - level) / 2)
    return float(g), float(g - z * se), float(g + z * se)


# ---------------------------------------------------------------------------------------------- ICC

# Shrout & Fleiss ICC(2,1) / ICC(2,k) (two-way random effects, absolute agreement) are labelled ICC2 / ICC2k by
# older pingouin releases and ICC(A,1) / ICC(A,k) (McGraw & Wong notation) by pingouin >= 0.6.
_ICC_LABELS = {"2,1": ("ICC(A,1)", "ICC2"), "2,k": ("ICC(A,k)", "ICC2k")}


def icc(df: pd.DataFrame, targets: str, raters: str, ratings: str, kind: str = "2,1") -> tuple[float, tuple[float, float]]:
    """ICC(2,1) or ICC(2,k) with its 95% CI, via pingouin (incomplete targets are omitted)."""
    import pingouin as pg

    table = pg.intraclass_corr(df, targets=targets, raters=raters, ratings=ratings, nan_policy="omit")
    for label in _ICC_LABELS[kind]:
        row = table.loc[table["Type"] == label]
        if not row.empty:
            ci_col = "CI95" if "CI95" in table.columns else "CI95%"
            lo, hi = row[ci_col].iloc[0]
            return float(row["ICC"].iloc[0]), (float(lo), float(hi))
    raise KeyError(f"pingouin returned no ICC({kind}) row; types: {list(table['Type'])}")


# ---------------------------------------------------------------------------------------------- tests


def paired_compare(after, before, n_resamples: int, seed: int, alternative: str = "two-sided") -> dict[str, Any]:
    a, b = np.asarray(after, float), np.asarray(before, float)
    if a.shape != b.shape or a.size < 3:
        raise ValueError("paired comparison needs two equal-length samples with n >= 3")
    d = a - b
    shapiro_p = float(st.shapiro(d).pvalue) if np.ptp(d) > 0 else 0.0
    out: dict[str, Any] = {"n": int(d.size), "mean_after": float(a.mean()), "mean_before": float(b.mean()),
                           "mean_diff": float(d.mean()), "shapiro_p": shapiro_p}
    if shapiro_p < NORMALITY_ALPHA:
        res = st.wilcoxon(a, b, alternative=alternative)
        out.update(test="wilcoxon_signed_rank", statistic=float(res.statistic), p=float(res.pvalue),
                   effect_name="rank_biserial_r", effect=rank_biserial_paired(d))
    else:
        res = st.ttest_rel(a, b, alternative=alternative)
        out.update(test="paired_t", statistic=float(res.statistic), p=float(res.pvalue), df=int(d.size - 1),
                   effect_name="cohen_dz", effect=cohens_dz(d))
    out["ci95_mean_diff"] = bootstrap_ci(d, n_resamples, seed)
    out["alternative"] = alternative
    return out


def between_compare(x, y, n_resamples: int, seed: int, alternative: str = "two-sided") -> dict[str, Any]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or y.size < 3:
        raise ValueError("between-group comparison needs n >= 3 per group")
    px = float(st.shapiro(x).pvalue) if np.ptp(x) > 0 else 0.0
    py = float(st.shapiro(y).pvalue) if np.ptp(y) > 0 else 0.0
    out: dict[str, Any] = {"n_x": int(x.size), "n_y": int(y.size), "mean_x": float(x.mean()), "mean_y": float(y.mean()),
                           "mean_diff": float(x.mean() - y.mean()), "shapiro_p_x": px, "shapiro_p_y": py}
    if min(px, py) < NORMALITY_ALPHA:
        res = st.mannwhitneyu(x, y, alternative=alternative)
        out.update(test="mann_whitney_u", statistic=float(res.statistic), p=float(res.pvalue))
    else:
        res = st.ttest_ind(x, y, equal_var=False, alternative=alternative)
        out.update(test="welch_t", statistic=float(res.statistic), p=float(res.pvalue))
    g, lo, hi = hedges_g(x, y)
    out.update(effect_name="hedges_g", effect=g, effect_ci95=(lo, hi),
               ci95_mean_diff=bootstrap_ci_diff(x, y, n_resamples, seed), alternative=alternative)
    return out


def holm(pvalues: list[float], alpha: float = 0.05) -> list[float]:
    if not pvalues:
        return []
    return [float(p) for p in multipletests(pvalues, alpha=alpha, method="holm")[1]]


def mde_paired(n: int, alpha: float = 0.05, power: float = 0.8, alternative: str = "two-sided") -> float:
    """Minimum detectable d_z at the given power for a paired design with n pairs."""
    alt = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}[alternative]
    return float(TTestPower().solve_power(effect_size=None, nobs=n, alpha=alpha, power=power, alternative=alt))


def mde_between(n_x: int, n_y: int, alpha: float = 0.05, power: float = 0.8, alternative: str = "two-sided") -> float:
    alt = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}[alternative]
    return float(TTestIndPower().solve_power(effect_size=None, nobs1=n_x, ratio=n_y / n_x, alpha=alpha,
                                             power=power, alternative=alt))


def sus_summary(scores, n_resamples: int, seed: int) -> dict[str, Any]:
    s = np.asarray(scores, float)
    if s.size == 0:
        raise ValueError("no SUS scores")
    return {"n": int(s.size), "mean": float(s.mean()), "sd": float(s.std(ddof=1)) if s.size > 1 else float("nan"),
            "median": float(np.median(s)), "ci95_mean": bootstrap_ci(s, n_resamples, seed)}


def fisher_z_mean(rhos: list[float], weights: list[float] | None = None) -> float:
    """Aggregate correlations with Fisher's z (|ρ| clipped below 1)."""
    r = np.clip(np.asarray(rhos, float), -0.999999, 0.999999)
    w = np.ones_like(r) if weights is None else np.asarray(weights, float)
    return float(np.tanh(np.sum(w * np.arctanh(r)) / np.sum(w)))


# ---------------------------------------------------------------------------------------------- hypotheses


def load_hypotheses(path: Path = HYPOTHESES_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise DataMissingError(f"pre-declared hypotheses file {path} not found")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def evaluate_hypotheses(run_dir: Path, hyp: dict[str, Any], n_resamples: int, seed: int) -> pd.DataFrame:
    rows = []
    alpha = float(hyp.get("alpha", 0.05))
    for h in hyp["hypotheses"]:
        src = run_dir / h["source"]
        if not src.is_file():
            raise DataMissingError(f"hypothesis {h['id']}: source {src} not found (run the producing script first)")
        df = read_results_csv(src)
        alt = h.get("alternative", "two-sided")
        try:
            if h["test"] == "paired":
                sub = df[[h["after"], h["before"]]].dropna()
                res = paired_compare(sub[h["after"]], sub[h["before"]], n_resamples, seed, alt)
                res["mde_at_80pct_power"] = mde_paired(res["n"], alpha, 0.8, alt)
            elif h["test"] == "between":
                g0, g1 = h["groups"]
                x = df.loc[df[h["group_col"]] == g0, h["value"]].dropna()
                y = df.loc[df[h["group_col"]] == g1, h["value"]].dropna()
                res = between_compare(x, y, n_resamples, seed, alt)
                res["mde_at_80pct_power"] = mde_between(res["n_x"], res["n_y"], alpha, 0.8, alt)
            else:
                raise KeyError(f"unknown test type {h['test']!r} in hypothesis {h['id']}")
            res["status"] = "tested"
        except ValueError as exc:  # too few observations: reported as not run, never estimated
            res = {"status": f"not run: {exc}", "p": float("nan")}
        rows.append({"id": h["id"], "primary": bool(h.get("primary", False)), "statement": h["statement"], **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = float("nan")
    prim = out["primary"] & out["p"].notna()
    out.loc[prim, "p_holm"] = holm(out.loc[prim, "p"].tolist(), alpha)
    out["significant_holm"] = out["p_holm"] < alpha
    return out


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         hypotheses: Path = HYPOTHESES_PATH) -> Path:
    if run_id is None:
        raise DataMissingError("stats needs --run-id of a run whose other scripts already produced their outputs")
    run = start_run("stats", data_dir, results_dir, run_id, config)
    hyp = load_hypotheses(hypotheses)
    run.extra["hypotheses_sha256"] = sha256_file(hypotheses)
    run.extra["hypotheses_status"] = hyp.get("status")
    rp = run.cfg.reproducibility
    table = evaluate_hypotheses(results_dir / run.run_id, hyp, rp.bootstrap_resamples, rp.global_seed)
    for h in hyp["hypotheses"]:
        run.track(results_dir / run.run_id / h["source"])
    run.write_csv("hypotheses_results.csv", table)
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Evaluate the pre-declared hypotheses (config/hypotheses.yaml) for one run")
