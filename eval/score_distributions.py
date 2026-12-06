"""Distributions of M, A and CRI over the matching pool pairs (Phase P14b, analysis plan "additions after first run" 4).

For every (JD, resume) pair of ``matching/judgments.csv``: M (Stage 2), A without LLM advice (Stage 3) and
CRI = γ·M + (1 − γ)·A/100, computed exactly as in the fairness audit. Reported: min, Q1, median, Q3, max overall and by
grade, the share of pairs with CRI above the "high readiness" threshold, and the A that the largest observed M would
need to exceed it. If ``matching_eval`` ran in the same run, the recomputed M must equal its M for every pair.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage3_ats.scorer import ATSScorer

from .common import DataMissingError, cli, read_results_csv, start_run
from .fairness_audit import Scorer
from .matching_eval import load_matching_data

QUANTILES = {"min": 0.0, "q1": 0.25, "median": 0.5, "q3": 0.75, "max": 1.0}


def describe(df: pd.DataFrame, group: str) -> list[dict]:
    rows = []
    for score in ("M", "A", "CRI"):
        v = df[score].to_numpy(float)
        rows.append({"group": group, "score": score, "n": int(v.size), "mean": float(v.mean()),
                     **{k: float(np.quantile(v, q)) for k, q in QUANTILES.items()}})
    return rows


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("score_distributions", data_dir, results_dir, run_id, config)
    jds, files, judg = load_matching_data(run)
    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser = ResumeParser(cfg, nlp)
    scorer = Scorer(cfg, parser, ATSScorer(cfg, nlp),
                    CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)))
    judg = judg.assign(jd_id=judg["jd_id"].astype(str), res_id=judg["res_id"].astype(str))
    grades = judg.groupby(["jd_id", "res_id"])["grade"].median()
    # same order as matching_eval (JDs in loading order, each pool sorted): the cached embedder then sees the same
    # batches, so the recomputed M is bit-identical to matching_eval's
    parsed = {r: parser.parse(p.read_bytes(), p.name) for r, p in files.items()}
    rows = []
    for jd_id, jd_text in jds.items():
        for res_id in sorted(judg.loc[judg["jd_id"] == jd_id, "res_id"].unique()):
            s = scorer.score(parsed[res_id], jd_id, jd_text)
            rows.append({"jd_id": jd_id, "res_id": res_id, "grade": float(grades[(jd_id, res_id)]), "M": s["M"],
                         "A": s["A"], "CRI": s["CRI"], "readiness": s["readiness"]})
    per_pair = pd.DataFrame(rows)
    check = {"pairs": len(per_pair)}
    src = Path(results_dir) / run.run_id / "matching_eval" / "system_scores.csv"
    if src.is_file():
        run.track(src)
        ms = read_results_csv(src)
        ms = ms[ms["system"] == "mpnet_M"].assign(jd_id=lambda d: d["jd_id"].astype(str),
                                                    res_id=lambda d: d["res_id"].astype(str))
        merged = per_pair.merge(ms[["jd_id", "res_id", "score"]], on=["jd_id", "res_id"], how="left")
        if merged["score"].isna().any():
            raise DataMissingError("matching_eval scores missing for some pairs: cannot cross-check M")
        diff = float((merged["M"] - merged["score"]).abs().max())
        check["max_abs_diff_M_vs_matching_eval"] = diff
        if diff >= 1e-9:
            raise DataMissingError(f"recomputed M differs from matching_eval by {diff} (expected < 1e-9)")
    thr, gamma = cfg.cri.high_readiness_threshold, cfg.cri.gamma
    m_max = float(per_pair["M"].max())
    threshold = {"threshold": thr, "gamma": gamma, "share_cri_above": float((per_pair["CRI"] > thr).mean()),
                 "max_CRI": float(per_pair["CRI"].max()), "max_M": m_max, "max_A": float(per_pair["A"].max()),
                 "A_needed_at_max_M": float((thr - gamma * m_max) / (1 - gamma) * 100),
                 "max_CRI_possible_at_max_M_with_A_100": float(gamma * m_max + (1 - gamma)),
                 # Phase P15 §5: empirical percentile of the threshold (share of pairs with CRI <= threshold)
                 "percentile_of_threshold": float((per_pair["CRI"] <= thr).mean() * 100)}
    dist = describe(per_pair, "all")
    for mask, name in ((per_pair["grade"] > 0, "relevant: same category (grade > 0)"),
                       (per_pair["grade"] == 0, "not relevant: other category (grade 0)")):
        if mask.any():
            dist += describe(per_pair[mask], name)
    run.write_csv("per_pair_scores.csv", per_pair)
    run.write_csv("distributions.csv", pd.DataFrame(dist))
    run.write_json("cri_threshold.json", threshold)
    run.write_json("check.json", check)
    run.extra.update({"cross_check": check, **threshold})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Distributions of M, A and CRI over the matching pool pairs (Phase P14b)")
