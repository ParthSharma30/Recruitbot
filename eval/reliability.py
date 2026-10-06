"""Inter-rater reliability without copyleft dependencies (Phase P13.4).

- ICC(A,1) and ICC(A,k): Shrout & Fleiss (1979) ICC(2,1) / ICC(2,k) — two-way random effects, absolute agreement —
  in McGraw & Wong (1996) notation, from the two-way ANOVA mean squares without interaction:

      ICC(A,1) = (MSR − MSE) / (MSR + (k−1)·MSE + k·(MSC − MSE)/n)
      ICC(A,k) = (MSR − MSE) / (MSR + (MSC − MSE)/n)

  with n targets (rows), k raters (columns), MSR = rows, MSC = columns, MSE = residual mean square. The 95% CI is the
  approximate interval of McGraw & Wong (1996), Table 7, case 2A (Satterthwaite degrees of freedom v); the ICC(A,k)
  interval is the Spearman–Brown step-up of the ICC(A,1) bounds. Repeated ratings of the same target by the same
  rater are averaged and targets without a rating from every rater are dropped (listwise deletion).

- Krippendorff's alpha (nominal, ordinal, interval, ratio) from the coincidence matrix (Krippendorff 2011,
  "Computing Krippendorff's Alpha-Reliability"): α = 1 − D_o / D_e. Units with fewer than two values are not pairable
  and are ignored; the value domain is the set of values that occur in the data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

# ---------------------------------------------------------------------------------------------- ICC


def _mean_squares(x: np.ndarray) -> tuple[float, float, float]:
    n, k = x.shape
    grand = x.mean()
    rows, cols = x.mean(axis=1, keepdims=True), x.mean(axis=0, keepdims=True)
    ss_rows = k * float(((rows - grand) ** 2).sum())
    ss_cols = n * float(((cols - grand) ** 2).sum())
    resid = x - rows - cols + grand
    resid[np.isclose(resid, 0.0, rtol=0.0, atol=1e-12 * max(1.0, float(np.abs(x).max())))] = 0.0
    ss_err = float((resid ** 2).sum())  # computed directly, so exact data give exactly 0
    return ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))


def icc_agreement(wide: np.ndarray | Sequence[Sequence[float]], level: float = 0.95) -> dict[str, float]:
    """ICC(A,1) and ICC(A,k) with their CIs for a complete targets × raters matrix (n ≥ 2, k ≥ 2)."""
    x = np.asarray(wide, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ICC needs at least 2 targets and 2 raters with complete ratings")
    if np.isnan(x).any():
        raise ValueError("ICC input must be complete (drop targets with missing ratings first)")
    n, k = x.shape
    msr, msc, mse = _mean_squares(x)
    nan = float("nan")
    if float(np.ptp(x)) <= 1e-12 * max(1.0, float(np.abs(x).max())):  # all ratings equal: ICC undefined (0/0)
        return {"icc_a1": nan, "icc_a1_lo": nan, "icc_a1_hi": nan, "icc_ak": nan, "icc_ak_lo": nan, "icc_ak_hi": nan,
                "n_targets": n, "n_raters": k, "msr": msr, "msc": msc, "mse": mse}
    icc1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icck = (msr - mse) / (msr + (msc - mse) / n)
    a = 1 - level
    if mse == 0:
        v = float(k - 1)  # limit of the Satterthwaite df as MSE -> 0 (F_j -> infinity)
    else:
        fj = msc / mse
        v = ((n - 1) * (k - 1) * (k * icc1 * fj + n * (1 + (k - 1) * icc1) - k * icc1) ** 2
             / ((n - 1) * k ** 2 * icc1 ** 2 * fj ** 2 + (n * (1 + (k - 1) * icc1) - k * icc1) ** 2))
    f_up = f_dist.ppf(1 - a / 2, n - 1, v)
    f_lo = f_dist.ppf(1 - a / 2, v, n - 1)
    lo = n * (msr - f_up * mse) / (f_up * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (f_lo * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f_lo * msr)
    return {"icc_a1": float(icc1), "icc_a1_lo": float(lo), "icc_a1_hi": float(hi),
            "icc_ak": float(icck), "icc_ak_lo": float(lo * k / (1 + lo * (k - 1))),
            "icc_ak_hi": float(hi * k / (1 + hi * (k - 1))), "n_targets": n, "n_raters": k,
            "msr": msr, "msc": msc, "mse": mse}


def icc_from_long(df: pd.DataFrame, targets: str, raters: str, ratings: str, level: float = 0.95) -> dict[str, float]:
    """Long format → targets × raters (mean of repeated ratings), listwise deletion of incomplete targets."""
    wide = df.pivot_table(index=targets, columns=raters, values=ratings, aggfunc="mean", observed=True).dropna()
    return icc_agreement(wide.to_numpy(dtype=float), level)


# ---------------------------------------------------------------------------------------------- Krippendorff


def _delta2(values: np.ndarray, counts: np.ndarray, level: str) -> np.ndarray:
    c, k = np.meshgrid(values, values, indexing="ij")
    if level == "nominal":
        return (c != k).astype(float)
    if level == "interval":
        return (c - k) ** 2
    if level == "ratio":
        s = c + k
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(s == 0, 0.0, ((c - k) / s) ** 2)
        return d
    if level == "ordinal":
        cum = np.cumsum(counts)
        i, j = np.meshgrid(np.arange(len(values)), np.arange(len(values)), indexing="ij")
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        between = cum[hi] - np.where(lo > 0, cum[lo - 1], 0.0)  # sum of n_g for g from lo to hi
        return (between - (counts[i] + counts[j]) / 2) ** 2
    raise ValueError(f"unknown level of measurement {level!r}")


def krippendorff_alpha(data: np.ndarray | Sequence[Sequence[float | None]], level: str = "interval") -> float:
    """Krippendorff's alpha for an observers × units matrix (NaN/None = missing)."""
    x = np.array([[np.nan if v is None else v for v in row] for row in data], dtype=float)
    if x.ndim != 2:
        raise ValueError("reliability data must be a 2-D observers × units matrix")
    values = np.unique(x[~np.isnan(x)])
    if values.size < 2:
        raise ValueError("Krippendorff's alpha is undefined with fewer than two distinct values")
    index = {v: i for i, v in enumerate(values)}
    coinc = np.zeros((values.size, values.size))
    for unit in x.T:
        vals = unit[~np.isnan(unit)]
        m = vals.size
        if m < 2:
            continue
        cnt = np.zeros(values.size)
        for v in vals:
            cnt[index[v]] += 1
        coinc += (np.outer(cnt, cnt) - np.diag(cnt)) / (m - 1)
    n_c = coinc.sum(axis=1)
    n = n_c.sum()
    if n < 2:
        raise ValueError("Krippendorff's alpha needs at least one unit with two or more values")
    d2 = _delta2(values, n_c, level)
    d_o = float((coinc * d2).sum()) / n
    d_e = float((np.outer(n_c, n_c) * d2).sum()) / (n * (n - 1))
    if d_e == 0:
        raise ValueError("Krippendorff's alpha is undefined: no expected disagreement")
    return 1.0 - d_o / d_e
