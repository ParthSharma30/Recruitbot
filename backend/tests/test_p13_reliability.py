"""Phase P13.4: GPL-free ICC(A,1)/ICC(A,k) and Krippendorff's alpha (eval/reliability.py).

Checked against (1) the published worked examples at the precision they are printed with (Shrout & Fleiss 1979,
Table 2: two decimals; Krippendorff 2011: three decimals), (2) an independent exact computation from the definitions
with rational arithmetic (to 1e-12), and (3) the outputs of the removed libraries (pingouin 0.6.1, krippendorff
0.8.2) recorded on the existing synthetic test fixtures and on seeded data before removal (to 1e-6; pingouin printed
its CIs rounded to two decimals, so CIs are compared after the same rounding)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.reliability import icc_agreement, icc_from_long, krippendorff_alpha
from eval.stats import icc

ROOT = Path(__file__).resolve().parents[2]
REF = json.loads((Path(__file__).parent / "fixtures" / "reliability" / "synthetic_reliability_reference.json")
                 .read_text(encoding="utf-8"))

# Shrout & Fleiss (1979), Table 2: 6 targets x 4 judges. Published: ICC(2,1) = .29, ICC(2,4) = .62
SF = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": C (4 observers x 12 units, missing) and A
K4 = [[1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
      [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
      [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
      [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]]
K2 = [[0, 1, 0, 0, 0, 0, 0, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]]


# ---------------------------------------------------------------- independent exact references (rational arithmetic)


def exact_icc(wide) -> tuple[Fraction, Fraction]:
    x = [[Fraction(v) for v in row] for row in wide]
    n, k = len(x), len(x[0])
    grand = sum(map(sum, x)) / (n * k)
    rmean = [sum(r) / k for r in x]
    cmean = [sum(x[i][j] for i in range(n)) / n for j in range(k)]
    msr = k * sum((m - grand) ** 2 for m in rmean) / (n - 1)
    msc = n * sum((m - grand) ** 2 for m in cmean) / (k - 1)
    mse = sum((x[i][j] - rmean[i] - cmean[j] + grand) ** 2 for i in range(n) for j in range(k)) / ((n - 1) * (k - 1))
    return ((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n), (msr - mse) / (msr + (msc - mse) / n))


def exact_alpha(data, level: str) -> Fraction:
    """Krippendorff's alpha from its pairable-values definition: α = 1 − D_o/D_e with
    D_o = (1/n)·Σ_units Σ_ordered pairs δ²/(m_u − 1) and D_e = (1/(n(n−1)))·Σ_ordered pairs of all pairable values δ²."""
    units = [[Fraction(v) for v in col if v is not None] for col in zip(*data, strict=True)]
    units = [u for u in units if len(u) >= 2]
    pooled = [v for u in units for v in u]
    n = len(pooled)
    vals = sorted(set(pooled))
    freq = {v: pooled.count(v) for v in vals}

    def d2(a, b):
        if level == "nominal":
            return Fraction(int(a != b))
        if level == "interval":
            return (a - b) ** 2
        lo, hi = sorted((a, b))
        between = sum(freq[g] for g in vals if lo <= g <= hi)
        return (between - Fraction(freq[a] + freq[b], 2)) ** 2

    d_o = sum(sum(d2(a, b) for a, b in itertools.permutations(u, 2)) / (len(u) - 1) for u in units) / n
    d_e = sum(d2(a, b) for a, b in itertools.permutations(pooled, 2)) / (n * (n - 1))
    return 1 - d_o / d_e


# ---------------------------------------------------------------- ICC


def test_icc_shrout_fleiss_published_table():
    r = icc_agreement(SF)
    assert round(r["icc_a1"], 2) == 0.29 and round(r["icc_ak"], 2) == 0.62  # as printed in the paper
    e1, ek = exact_icc(SF)
    assert r["icc_a1"] == pytest.approx(float(e1), abs=1e-12) and r["icc_ak"] == pytest.approx(float(ek), abs=1e-12)
    assert e1 == Fraction(184, 635)  # exact value of ICC(2,1) for Table 2
    assert r["n_targets"] == 6 and r["n_raters"] == 4
    assert r["icc_a1_lo"] < r["icc_a1"] < r["icc_a1_hi"] and r["icc_ak_lo"] < r["icc_ak"] < r["icc_ak_hi"]


@pytest.mark.parametrize("case", REF["library_cases"]["icc"], ids=lambda c: c["name"])
def test_icc_matches_removed_library_on_seeded_data(case):
    wide = [row for row in case["wide"] if None not in row]  # listwise deletion, as before
    r = icc_agreement(wide)
    for key, label in (("icc_a1", "ICC(A,1)"), ("icc_ak", "ICC(A,k)")):
        lib = case["library"][label]
        assert r[key] == pytest.approx(lib["icc"], abs=1e-6)
        assert [round(r[f"{key}_lo"], 2), round(r[f"{key}_hi"], 2)] == pytest.approx(lib["ci"], abs=1e-9)
    e1, ek = exact_icc(wide)
    assert r["icc_a1"] == pytest.approx(float(e1), abs=1e-12) and r["icc_ak"] == pytest.approx(float(ek), abs=1e-12)


@pytest.mark.parametrize("i", range(len(REF["icc"])))
def test_icc_matches_removed_library_on_existing_fixtures(i):
    case = REF["icc"][i]
    df = pd.DataFrame(case["data"])
    value, (lo, hi) = icc(df, "target", "rater", "rating", case["kind"])
    if i == 15:
        # every rating in this fixture is 0.55: no variance at all, so the ICC is 0/0 = undefined. pingouin reported
        # 0.9999999999999999 (floating-point noise); the replacement reports NaN instead of a number (B-Stats-3).
        assert np.isnan(value) and np.isnan(lo) and np.isnan(hi)
        assert case["icc"] == pytest.approx(1.0) and case["ci"] == [1.0, 1.0]
        return
    assert value == pytest.approx(case["icc"], abs=1e-6)
    assert [round(lo, 2), round(hi, 2)] == pytest.approx(case["ci"], abs=1e-9)


def test_icc_edge_cases():
    # residual exactly 0 (rater 2 = rater 1 + 1): the CI uses the limit v -> k - 1 and stays finite
    wide = [[7, 8], [5, 6], [6, 7], [4, 5], [8, 9], [3, 4]]
    r = icc_agreement(wide)
    assert r["mse"] == 0 and np.isfinite([r["icc_ak_lo"], r["icc_ak_hi"]]).all()
    assert r["icc_ak"] == pytest.approx(float(exact_icc(wide)[1]), abs=1e-12)
    # long format: repeated ratings are averaged; targets missing a rater are dropped
    long = pd.DataFrame({"t": ["a", "a", "a", "b", "b", "c", "c", "d", "d", "e"],
                         "r": ["x", "x", "y", "x", "y", "x", "y", "x", "y", "x"],
                         "v": [1.0, 3.0, 2.5, 4.0, 4.5, 6.0, 5.0, 8.0, 8.5, 9.0]})
    assert icc_from_long(long, "t", "r", "v") == icc_agreement([[2.0, 2.5], [4.0, 4.5], [6.0, 5.0], [8.0, 8.5]])
    with pytest.raises(ValueError):
        icc_agreement([[1, 2]])
    with pytest.raises(ValueError):
        icc_agreement([[1, np.nan], [2, 3]])
    with pytest.raises(KeyError):
        icc(long, "t", "r", "v", "3,1")


# ---------------------------------------------------------------- Krippendorff's alpha


def test_alpha_krippendorff_published_examples():
    published = {"nominal": 0.743, "ordinal": 0.815, "interval": 0.849, "ratio": 0.797}  # Krippendorff (2011), C
    for level, value in published.items():
        assert round(krippendorff_alpha(K4, level), 3) == value
    for level in ("nominal", "ordinal", "interval"):
        assert krippendorff_alpha(K4, level) == pytest.approx(float(exact_alpha(K4, level)), abs=1e-12)
        assert exact_alpha(K2, level) == Fraction(2, 21)  # Krippendorff (2011), A: alpha = 0.095
        assert krippendorff_alpha(K2, level) == pytest.approx(2 / 21, abs=1e-12)


@pytest.mark.parametrize("case", REF["library_cases"]["alpha"], ids=lambda c: c["name"])
def test_alpha_matches_removed_library(case):
    for level in ("nominal", "ordinal", "interval", "ratio"):
        assert krippendorff_alpha(case["data"], level) == pytest.approx(case["library"][level], abs=1e-6)
    for level in ("ordinal", "interval"):
        assert krippendorff_alpha(case["data"], level) == pytest.approx(float(exact_alpha(case["data"], level)),
                                                                        abs=1e-12)


def test_alpha_matches_removed_library_on_existing_fixture():
    for case in REF["alpha"]:
        assert krippendorff_alpha(case["data"], case["level"]) == pytest.approx(case["alpha"], abs=1e-6)


def test_alpha_edge_cases():
    with pytest.raises(ValueError, match="fewer than two distinct values"):
        krippendorff_alpha([[1, 1, 1], [1, 1, 1]], "ordinal")
    with pytest.raises(ValueError, match="unknown level"):
        krippendorff_alpha(K2, "circular")
    # units coded by a single observer are not pairable and do not change alpha
    with_single = [row + [v] for row, v in zip(K2, (4, None), strict=True)]
    assert krippendorff_alpha(with_single, "interval") == pytest.approx(krippendorff_alpha(K2, "interval"))


# ---------------------------------------------------------------- no GPL dependency remains


def test_no_gpl_dependency_remains():
    assert importlib.util.find_spec("pingouin") is None and importlib.util.find_spec("krippendorff") is None
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "pingouin" not in pyproject and "krippendorff" not in pyproject
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import third_party_notices as tpn
    finally:
        sys.path.pop(0)
    scan = tpn.copyleft_scan()
    assert scan["python"] == [] and scan["npm"] == [], scan  # no strong copyleft (GPL/AGPL) anywhere

    def base(label: str) -> str:
        return label.split(" (vendored")[0]

    assert {base(n) for n, _v, _t in scan["python_choice"]} <= set(tpn.VERIFIED_CHOICE)
    assert {base(n) for n, _v, _t in scan["python_weak"] + scan["npm_weak"]} <= set(tpn.VERIFIED_WEAK_COPYLEFT)
    # the scan reads metadata files from disk, so vendored copies are found whether or not they are importable
    assert "autocommand" not in sys.modules
    assert any(base(n) == "autocommand" for n, _v, _t in scan["python_weak"])
    gpl_import = re.compile(r"^\s*(?:import|from)\s+(?:pingouin|krippendorff)\b", re.MULTILINE)
    for path in [*(ROOT / "eval").glob("*.py"), *(ROOT / "backend" / "recruitbot").rglob("*.py")]:
        assert not gpl_import.search(path.read_text(encoding="utf-8")), path.name
