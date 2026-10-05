"""Sensitivity analysis (spec 15.7): vary one parameter at a time around its default.

α ∈ {0.5..0.9}, λ ∈ {0.05, 0.1, 0.2}, β ∈ {0.1, 0.3, 0.5}, τ ∈ {0.30..0.50}, γ ∈ {0.40..0.70}, δ ∈ {0.05..0.25},
each SCS weight ±0.05 (renormalized).
Reported: NDCG@5; Kendall τ of candidate rankings vs the default; gap-list overlap (Jaccard of the top-5);
follow-up trigger rate on logged answers (δ); share classified as high readiness (γ); rank correlation of D_str
with human structure ratings (φ).

The pipeline (parsing, embeddings, ŝ_k, A) runs once on the matching data; the formulas are then re-evaluated
analytically for each parameter value, so every variant uses identical inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.schemas import StarSpans
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.formulas import (
    clause_weight,
    cri,
    gap_order,
    match_score_weighted,
    readiness_label,
    wsgs,
)
from recruitbot.stage2_matcher.matcher import match_resume
from recruitbot.stage2_matcher.units import jd_clauses
from recruitbot.stage3_ats.scorer import ATSScorer
from recruitbot.stage5_feedback.dimensions import STAR_KEYS, scs

from .common import DataMissingError, Run, cli, read_csv, start_run
from .interview_eval import load_sessions
from .matching_eval import load_matching_data, ndcg_at_k

GRID = {
    "alpha": [0.5, 0.6, 0.7, 0.8, 0.9],
    "lambda": [0.05, 0.1, 0.2],
    "beta": [0.1, 0.3, 0.5],
    "tau": [0.30, 0.35, 0.40, 0.45, 0.50],
    "gamma": [0.40, 0.50, 0.55, 0.60, 0.70],
    "delta": [0.05, 0.10, 0.15, 0.20, 0.25],
}
TOP = 5


def perturbed_phi(default: dict[str, float], key: str, delta: float) -> dict[str, float]:
    w = dict(default)
    w[key] = max(0.0, w[key] + delta)
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    return 1.0 if not sa and not sb else len(sa & sb) / len(sa | sb)


def precompute(run: Run):
    """One pass of the real pipeline over the matching data: per (JD, resume) the ŝ_k, signal flags, M and A."""
    jds, files, judg = load_matching_data(run)
    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser, scorer = ResumeParser(cfg, nlp), ATSScorer(cfg, nlp)
    emb = CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size))
    parsed = {r: parser.parse(p.read_bytes(), p.name) for r, p in files.items()}
    judg = judg.assign(jd_id=judg["jd_id"].astype(str), res_id=judg["res_id"].astype(str))
    cons = judg.groupby(["jd_id", "res_id"])["grade"].median()
    items = []
    for jd_id, jd_text in jds.items():
        clauses = jd_clauses(jd_text, nlp, cfg)
        for r in sorted(judg.loc[judg["jd_id"] == jd_id, "res_id"].unique()):
            m, _ = match_resume(parsed[r], clauses, emb, cfg)
            a = scorer.score(parsed[r], jd_text, clauses, None, m.M, client=None).A
            items.append({"jd_id": jd_id, "res_id": r, "s_hat": m.s_hat, "signals": [c.is_requirement_signal for c in clauses],
                          "M": m.M, "A": a, "grade": float(cons[(jd_id, r)])})
    return items


def evaluate_params(items: list[dict], alpha: float, lam: float, beta: float, tau: float, gamma: float,
                    threshold: float) -> dict[str, dict]:
    """Per JD: M_weighted and CRI per resume, gap lists (top-5 clause indices) per resume."""
    out: dict[str, dict] = {}
    for it in items:
        w = [clause_weight(k, s, alpha, lam, beta) for k, s in enumerate(it["signals"], start=1)]
        ws = [wsgs(wk, s, tau) for wk, s in zip(w, it["s_hat"], strict=True)]
        ks = list(range(1, len(w) + 1))
        gaps = [ks[i] for i in gap_order(ks, ws)][:TOP]
        c = cri(it["M"], it["A"], gamma)
        jd = out.setdefault(it["jd_id"], {"res": [], "grade": [], "M_weighted": [], "CRI": [], "gaps": {}, "high": []})
        jd["res"].append(it["res_id"])
        jd["grade"].append(it["grade"])
        jd["M_weighted"].append(match_score_weighted(w, it["s_hat"]))
        jd["CRI"].append(c)
        jd["high"].append(readiness_label(c, threshold) == "high")
        jd["gaps"][it["res_id"]] = gaps
    return out


def compare(variant: dict, default: dict, score_key: str) -> dict[str, float]:
    ndcg, kt, jac, high = [], [], [], []
    for jd_id, v in variant.items():
        d = default[jd_id]
        ndcg.append(ndcg_at_k(v["grade"], v[score_key], TOP))
        if len(v["res"]) >= 2 and np.ptp(v[score_key]) > 0 and np.ptp(d[score_key]) > 0:
            kt.append(st.kendalltau(v[score_key], d[score_key]).statistic)
        jac += [jaccard(v["gaps"][r], d["gaps"][r]) for r in v["res"]]
        high += v["high"]
    return {"ndcg@5": float(np.nanmean(ndcg)), "kendall_tau_vs_default": float(np.mean(kt)) if kt else np.nan,
            "gap_top5_jaccard_vs_default": float(np.mean(jac)), "share_high_readiness": float(np.mean(high))}


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("sensitivity", data_dir, results_dir, run_id, config)
    cfg = run.cfg
    mc, defaults = cfg.matcher, {"alpha": cfg.matcher.alpha, "lambda": cfg.matcher.lambda_, "beta": cfg.matcher.beta,
                                 "tau": cfg.matcher.tau, "gamma": cfg.cri.gamma, "delta": cfg.interview.delta}
    items = precompute(run)
    thr = cfg.cri.high_readiness_threshold
    base = evaluate_params(items, mc.alpha, mc.lambda_, mc.beta, mc.tau, cfg.cri.gamma, thr)
    rows = []
    for param in ("alpha", "lambda", "beta", "tau", "gamma"):
        for value in GRID[param]:
            p = {**defaults, param: value}
            var = evaluate_params(items, p["alpha"], p["lambda"], p["beta"], p["tau"], p["gamma"], thr)
            key = "CRI" if param == "gamma" else "M_weighted"
            rows.append({"parameter": param, "value": value, "is_default": value == defaults[param],
                         "ranking_score": key, **compare(var, base, key)})

    interview_root = Path(data_dir) / "interview_study"
    if (interview_root / "sessions").is_dir():
        sessions = load_sessions(run, interview_root)
        wsgs_max = [t["answer_wsgs_max"] for rec in sessions for t in (rec.get("interview") or {}).get("turns", [])
                    if t.get("answer_wsgs_max") is not None]
        if not wsgs_max:
            raise DataMissingError("interview sessions contain no answer WSGS values")
        for value in GRID["delta"]:
            rows.append({"parameter": "delta", "value": value, "is_default": value == defaults["delta"],
                         "followup_trigger_rate": float(np.mean([w > value for w in wsgs_max])),
                         "n_answers": len(wsgs_max)})
        human = read_csv(interview_root / "human_ratings.csv", "human ratings", ["answer_id", "structure"])
        run.track(interview_root / "human_ratings.csv")
        hmean = human.groupby("answer_id")["structure"].mean()
        spans = {f"{rec['session_id']}:{f['answer_id']}": StarSpans(**f["star_spans"])
                 for rec in sessions for f in rec.get("feedback", []) if f["star_extraction_valid"]}
        ids = sorted(set(spans) & set(hmean.index))
        lo, hi = cfg.feedback.score_clip
        phi0 = dict(cfg.feedback.scs_weights)
        variants = [("default", phi0)] + [(f"{k}{d:+.2f}", perturbed_phi(phi0, k, d)) for k in STAR_KEYS for d in (-0.05, 0.05)]
        for name, phi in variants:
            d_str = [min(hi, max(lo, 10 * scs(spans[i], phi))) for i in ids]
            rho = float(st.spearmanr(d_str, [hmean[i] for i in ids]).statistic) if len(ids) >= 3 else np.nan
            rows.append({"parameter": "phi", "value": name, "is_default": name == "default",
                         "spearman_D_str_vs_human": rho, "n_answers": len(ids),
                         "weights": ";".join(f"{k}={v:.4f}" for k, v in phi.items())})
    else:
        run.warn("interview_study data missing: delta and phi sensitivity not run (not estimated)")
        rows.append({"parameter": "delta", "value": "not run", "note": "interview_study data missing"})
        rows.append({"parameter": "phi", "value": "not run", "note": "interview_study data missing"})
    run.write_csv("sensitivity.csv", pd.DataFrame(rows))
    run.write_text("README.md", f"<!-- {run.provenance()} -->\n# Sensitivity analysis\n\nOne parameter varied at a "
                                "time; all other parameters at their defaults. See docs/EVALUATION_PROTOCOL.md for how "
                                "the defaults were chosen.\n")
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Sensitivity analysis (spec 15.7)")
