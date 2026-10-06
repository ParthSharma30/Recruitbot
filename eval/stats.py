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
EXPLORATORY_LABEL = "EXPLORATORY — hypotheses not frozen"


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


# ---------------------------------------------------------------------------------------------- ANCOVA (addendum 12.3)


def ancova(df: pd.DataFrame, final: str, baseline: str, group: str, treatment: str, control: str,
           n_resamples: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    """final ~ group + baseline (OLS, HC3 robust SEs). Reports the adjusted group difference (treatment - control)
    with its 95% CI, partial eta^2, the standardized effect (adjusted difference / pooled SD of the final score)
    and p. Assumption checks: homogeneity of regression slopes (group x baseline interaction) and Shapiro-Wilk on
    the residuals; if either fails, the pre-declared fallback (Mann-Whitney U on gains) is run as well and both are
    reported, labelled."""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    d = df[[final, baseline, group]].dropna()
    d = d[d[group].isin([treatment, control])].rename(columns={final: "final", baseline: "baseline", group: "g"})
    n_t, n_c = int((d["g"] == treatment).sum()), int((d["g"] == control).sum())
    if n_t < 3 or n_c < 3:
        raise ValueError("ANCOVA needs n >= 3 per group")
    d["treat"] = (d["g"] == treatment).astype(float)
    ols = smf.ols("final ~ treat + baseline", data=d).fit()
    robust = smf.ols("final ~ treat + baseline", data=d).fit(cov_type="HC3")
    diff = float(robust.params["treat"])
    lo, hi = (float(x) for x in robust.conf_int(alpha).loc["treat"])
    table = anova_lm(ols, typ=2)
    ss_eff, ss_res = float(table.loc["treat", "sum_sq"]), float(table.loc["Residual", "sum_sq"])
    ft, fc = d.loc[d["treat"] == 1, "final"], d.loc[d["treat"] == 0, "final"]
    pooled = float(np.sqrt(((n_t - 1) * ft.var(ddof=1) + (n_c - 1) * fc.var(ddof=1)) / (n_t + n_c - 2)))
    inter = smf.ols("final ~ treat * baseline", data=d).fit()
    p_slopes = float(inter.pvalues["treat:baseline"])
    p_resid = float(st.shapiro(ols.resid).pvalue) if np.ptp(ols.resid) > 0 else 0.0
    out: dict[str, Any] = {
        "test": "ancova_ols_hc3", "n_x": n_t, "n_y": n_c, "adjusted_difference": diff,
        "ci95_adjusted_difference": (lo, hi), "p": float(robust.pvalues["treat"]),
        "partial_eta_squared": ss_eff / (ss_eff + ss_res),
        "effect_name": "standardized_adjusted_difference", "effect": diff / pooled if pooled > 0 else float("nan"),
        "slopes_interaction_p": p_slopes, "residual_shapiro_p": p_resid,
        "assumptions_ok": p_slopes >= NORMALITY_ALPHA and p_resid >= NORMALITY_ALPHA}
    if not out["assumptions_ok"]:
        failed = [n for n, ok in (("homogeneity of slopes", p_slopes >= NORMALITY_ALPHA),
                                  ("normal residuals", p_resid >= NORMALITY_ALPHA)) if not ok]
        gains_t = (ft - d.loc[d["treat"] == 1, "baseline"]).to_numpy()
        gains_c = (fc - d.loc[d["treat"] == 0, "baseline"]).to_numpy()
        mw = st.mannwhitneyu(gains_t, gains_c, alternative="two-sided")
        out.update(assumption_failures="; ".join(failed),
                   fallback_test="mann_whitney_u_on_gains (pre-declared fallback)",
                   fallback_statistic=float(mw.statistic), fallback_p=float(mw.pvalue),
                   fallback_ci95_mean_diff=bootstrap_ci_diff(gains_t, gains_c, n_resamples, seed))
    return out


def correlation_test(x, y, alternative: str = "two-sided") -> dict[str, Any]:
    """Spearman rho between formula and human scores (planned with the Fisher z approximation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3:
        raise ValueError("correlation needs n >= 3")
    res = st.spearmanr(x, y, alternative=alternative)
    return {"test": "spearman", "n": int(x.size), "p": float(res.pvalue), "effect_name": "spearman_rho",
            "effect": float(res.statistic), "alternative": alternative}


def validation_correlation(x, y, target: float, n_resamples: int, seed: int) -> dict[str, Any]:
    """Phase P13.1 (H4): Spearman rho with a 95% percentile-bootstrap CI (resampling answer pairs), compared with a
    stated target. Deliberately no p-value: this is a validation estimate, not a test against zero."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3:
        raise ValueError("correlation needs n >= 3")
    rho = float(st.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_resamples):
        idx = rng.integers(0, x.size, x.size)
        if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
            boots.append(st.spearmanr(x[idx], y[idx]).statistic)
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return {"test": "spearman_with_bootstrap_ci", "n": int(x.size), "p": float("nan"), "effect_name": "spearman_rho",
            "effect": rho, "ci95_lo": lo, "ci95_hi": hi, "target": target,
            "point_estimate_meets_target": rho >= target, "ci_lower_bound_meets_target": lo >= target}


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
            elif h["test"] == "ancova":
                treatment, control = h["groups"]
                res = ancova(df, h["final"], h["baseline"], h["group_col"], treatment, control, n_resamples, seed)
                res["mde_at_80pct_power"] = mde_between(res["n_x"], res["n_y"], alpha, 0.8)
            elif h["test"] == "correlation":
                sub = df[[h["x"], h["y"]]].dropna()
                res = correlation_test(sub[h["x"]], sub[h["y"]], alt)
            elif h["test"] == "validation_correlation":
                sub = df[[h["x"], h["y"]]].dropna()
                res = validation_correlation(sub[h["x"]], sub[h["y"]], float(h["target"]), n_resamples, seed)
            else:
                raise KeyError(f"unknown test type {h['test']!r} in hypothesis {h['id']}")
            res["status"] = "tested"
        except ValueError as exc:  # too few observations: reported as not run, never estimated
            res = {"status": f"not run: {exc}", "p": float("nan")}
        if h["test"] == "validation_correlation" and res.get("status") == "tested":
            res["status"] = "estimated (validation; no significance test)"
        rows.append({"id": h["id"], "primary": bool(h.get("primary", False)), "role_label": h.get("label", ""),
                     "statement": h["statement"], **res})
    out = pd.DataFrame(rows)
    out["p_holm"] = float("nan")
    prim = out["primary"] & out["p"].notna()
    out.loc[prim, "p_holm"] = holm(out.loc[prim, "p"].tolist(), alpha)
    out["significant_holm"] = out["p_holm"] < alpha
    return out


class HypothesesNotFrozenError(SystemExit):
    def __init__(self, message: str):
        super().__init__(f"ERROR (hypotheses not frozen): {message}")


def check_frozen(hyp: dict[str, Any], exploratory: bool) -> str | None:
    """Confirmatory analyses need ``status: frozen`` with a ``frozen_on`` date; otherwise they are refused unless
    ``exploratory`` is set, in which case every output carries the EXPLORATORY label (addendum 12.3)."""
    if hyp.get("status") == "frozen" and hyp.get("frozen_on"):
        return None
    if not exploratory:
        raise HypothesesNotFrozenError(
            f"config/hypotheses.yaml has status {hyp.get('status')!r}; confirmatory analyses are refused until the "
            "research team sets status: frozen and frozen_on: YYYY-MM-DD. Use --exploratory to run them labelled "
            "as exploratory.")
    return EXPLORATORY_LABEL


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         hypotheses: Path = HYPOTHESES_PATH, exploratory: bool = False) -> Path:
    if run_id is None:
        raise DataMissingError("stats needs --run-id of a run whose other scripts already produced their outputs")
    hyp = load_hypotheses(hypotheses)
    label = check_frozen(hyp, exploratory)
    run = start_run("stats", data_dir, results_dir, run_id, config)
    run.extra["hypotheses_sha256"] = sha256_file(hypotheses)
    run.extra["hypotheses_status"] = hyp.get("status")
    run.extra["n_primary"] = hyp.get("n_primary")
    rp = run.cfg.reproducibility
    table = evaluate_hypotheses(results_dir / run.run_id, hyp, rp.bootstrap_resamples, rp.global_seed)
    for h in hyp["hypotheses"]:
        run.track(results_dir / run.run_id / h["source"])
    if label:
        table.insert(0, "label", label)
        run.extra["label"] = label
        run.write_text("README.md", f"<!-- {run.provenance()} -->\n# {label}\n\nThese tests were run while "
                                    "config/hypotheses.yaml was not frozen. They are exploratory, not confirmatory.\n")
    run.write_csv("hypotheses_results.csv", table)
    run.finish()
    return run.out


if __name__ == "__main__":
    def _args(ap):
        ap.add_argument("--exploratory", action="store_true",
                        help="run although the hypotheses are not frozen; every output is labelled EXPLORATORY")

    cli(main, "Evaluate the pre-declared hypotheses (config/hypotheses.yaml) for one run", _args)
