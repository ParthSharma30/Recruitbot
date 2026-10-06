"""A-priori power planning (addendum 12.3). Standalone: needs no study data. Reproduces the sample-size table of
the ethics application.

Inputs: power 0.80, two-sided tests; planning alpha = 0.05 / n_primary (from config/hypotheses.yaml);
non-parametric (asymptotic relative efficiency) inflation 1/0.864; pre-post correlation rho = 0.5 for ANCOVA;
dropout 20% (four visits) or 10% (one visit).

Methods (statsmodels / scipy):
- ANCOVA: n per group = n(two-sample t, d) x (1 - rho^2)   (design-factor method for baseline adjustment)
- Gain-score Mann-Whitney: n per group = n(two-sample t, d) / 0.864
- Paired Wilcoxon: n = n(one-sample t, d_z) / 0.864
- Correlation: n = ((z_{1-alpha/2} + z_{power}) / atanh(r))^2 + 3   (Fisher z)
"Analysable" is the unrounded n rounded up; "to recruit" is the analysable (whole-participant) n / (1 - dropout),
rounded up, so that the analysable number is still reached after the expected dropout (Phase P13.1; before P13 the
unrounded n was divided, which gives 1 fewer for some rows — see docs/PAPER_DEVIATIONS.md, B-Stats-2).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy.stats import norm
from statsmodels.stats.power import TTestIndPower, TTestPower

from .common import DataMissingError, cli, start_run
from .make_paper_tables import fmt, tabular
from .stats import HYPOTHESES_PATH, load_hypotheses

POWER = 0.80
BASE_ALPHA = 0.05
NONPARAMETRIC_ARE = 0.864
RHO = 0.5
DROPOUT_FOUR_VISITS = 0.20
DROPOUT_ONE_VISIT = 0.10
ANCOVA_D = (0.5, 0.6, 0.8)
MWU_D = (0.5, 0.6, 0.8)
PAIRED_DZ = (0.4, 0.5, 0.6)
CORR_R = (0.3, 0.4)


def _ceil(x: float) -> int:
    return math.ceil(x - 1e-9)


def _recruit(n: float, dropout: float) -> int:
    return _ceil(_ceil(n) / (1 - dropout))


def n_ttest_ind(d: float, alpha: float) -> float:
    return float(TTestIndPower().solve_power(effect_size=d, alpha=alpha, power=POWER, alternative="two-sided"))


def n_ttest_one(dz: float, alpha: float) -> float:
    return float(TTestPower().solve_power(effect_size=dz, alpha=alpha, power=POWER, alternative="two-sided"))


def n_correlation(r: float, alpha: float) -> float:
    return ((norm.ppf(1 - alpha / 2) + norm.ppf(POWER)) / math.atanh(r)) ** 2 + 3


def planning_alpha(hyp: dict) -> tuple[float, int]:
    n_primary = hyp.get("n_primary")
    counted = sum(1 for h in hyp.get("hypotheses", []) if h.get("primary"))
    if not isinstance(n_primary, int) or n_primary < 1:
        raise DataMissingError("config/hypotheses.yaml must define n_primary (a positive integer)")
    if n_primary != counted:
        raise DataMissingError(f"n_primary = {n_primary} but {counted} hypotheses are marked primary")
    return BASE_ALPHA / n_primary, n_primary


def table(alpha: float, rho: float = RHO) -> pd.DataFrame:
    rows = []
    for d in ANCOVA_D:
        n = n_ttest_ind(d, alpha) * (1 - rho ** 2)
        rows.append({"study": "interview", "scenario": "ANCOVA", "effect": f"d = {d}", "unit": "per group",
                     "n_unrounded": n, "analysable": _ceil(n), "dropout": DROPOUT_FOUR_VISITS,
                     "to_recruit": _recruit(n, DROPOUT_FOUR_VISITS)})
    for d in MWU_D:
        n = n_ttest_ind(d, alpha) / NONPARAMETRIC_ARE
        rows.append({"study": "interview", "scenario": "gain-score Mann-Whitney", "effect": f"d = {d}",
                     "unit": "per group", "n_unrounded": n, "analysable": _ceil(n), "dropout": DROPOUT_FOUR_VISITS,
                     "to_recruit": _recruit(n, DROPOUT_FOUR_VISITS)})
    for dz in PAIRED_DZ:
        n = n_ttest_one(dz, alpha) / NONPARAMETRIC_ARE
        rows.append({"study": "resume", "scenario": "paired Wilcoxon", "effect": f"d_z = {dz}", "unit": "participants",
                     "n_unrounded": n, "analysable": _ceil(n), "dropout": DROPOUT_ONE_VISIT,
                     "to_recruit": _recruit(n, DROPOUT_ONE_VISIT)})
    for r in CORR_R:
        n = n_correlation(r, alpha)
        rows.append({"study": "interview", "scenario": "formula-vs-human correlation (Fisher z)", "effect": f"r = {r}",
                     "unit": "answers", "n_unrounded": n, "analysable": _ceil(n), "dropout": 0.0,
                     "to_recruit": _ceil(n)})
    out = pd.DataFrame(rows)
    out.insert(0, "alpha", alpha)
    out.insert(1, "power", POWER)
    return out


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         hypotheses: Path = HYPOTHESES_PATH) -> Path:
    run = start_run("power_planning", data_dir, results_dir, run_id, config)
    hyp = load_hypotheses(hypotheses)
    alpha, n_primary = planning_alpha(hyp)
    run.track(hypotheses)
    t = table(alpha)
    run.write_csv("sample_sizes.csv", t)
    rows = [[fmt(r.scenario), fmt(r.effect), fmt(r.unit), str(r.analysable), str(r.to_recruit)] for r in t.itertuples()]
    run.write_text("sample_sizes.tex", tabular(
        run, rf"A-priori sample sizes (power 0.80, two-sided, $\alpha$ = 0.05/{n_primary} = {alpha:g}; "
             rf"non-parametric inflation 1/0.864; ANCOVA $\rho$ = {RHO}; dropout 20\% (four visits) / 10\% (one visit)).",
        "tab:power", ["Scenario", "Effect", "Unit", "Analysable", "To recruit"], rows))
    run.extra.update({"planning_alpha": alpha, "n_primary": n_primary, "power": POWER, "rho": RHO,
                      "nonparametric_are": NONPARAMETRIC_ARE})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "A-priori power planning (addendum 12.3)")
