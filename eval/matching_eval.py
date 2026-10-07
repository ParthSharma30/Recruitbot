"""Semantic matching evaluation (spec 15.2).

Systems: TF-IDF cosine (fitted on each JD's pool), BM25 Okapi (JD tokens as query), all-mpnet-base-v2 with
unweighted M (RecruitBot) and with M_weighted (ablation), intfloat/e5-base-v2 ("query: "/"passage: " prefixes)
and BAAI/bge-base-en-v1.5, both with the same clause-max-mean aggregation as M.
Metrics: NDCG@1/3/5 (gain 2^g − 1, log2 discount, tie-averaged exactly like sklearn.metrics.ndcg_score), Spearman ρ
between the system score and the mean rater grade per JD aggregated with Fisher z, bootstrap 95% CIs over JDs.
Agreement: consensus grade = median over raters; Krippendorff's α (ordinal).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy import stats as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.schemas import JDClause, ParsedResume
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.formulas import best_matches, match_score
from recruitbot.stage2_matcher.matcher import match_units
from recruitbot.stage2_matcher.units import jd_clauses, resume_units

from .common import DataMissingError, Run, cli, read_csv, require_dir, start_run
from .reliability import krippendorff_alpha
from .stats import bootstrap_ci, fisher_z_mean, holm

KS = (1, 3, 5)
E5_MODEL = "intfloat/e5-base-v2"
BGE_MODEL = "BAAI/bge-base-en-v1.5"
SYSTEMS = ["tfidf", "bm25", "mpnet_M", "mpnet_M_weighted", "e5", "bge"]
_TOKEN = re.compile(r"[a-z0-9+#]+")


# ---------------------------------------------------------------------------------------------- metrics


def _tie_averaged_dcg(gains: np.ndarray, scores: np.ndarray, k: int) -> float:
    """DCG@k with ties in ``scores`` averaged (sklearn's convention), log2 discount."""
    discount = 1.0 / np.log2(np.arange(len(gains)) + 2)
    discount[k:] = 0.0
    _, inv, counts = np.unique(-scores, return_inverse=True, return_counts=True)
    ranked = np.zeros(len(counts))
    np.add.at(ranked, inv, gains)
    ranked /= counts
    groups = np.cumsum(counts) - 1
    discount_sums = np.empty(len(counts))
    discount_sums[0] = discount[: groups[0] + 1].sum()
    for i in range(1, len(counts)):
        discount_sums[i] = discount[groups[i - 1] + 1: groups[i] + 1].sum()
    return float((ranked * discount_sums).sum())


def ndcg_at_k(grades, scores, k: int) -> float:
    """NDCG@k with gain 2^g − 1. Returns NaN when every gain is 0 (IDCG = 0)."""
    gains = np.power(2.0, np.asarray(grades, float)) - 1.0
    scores = np.asarray(scores, float)
    ideal = _tie_averaged_dcg(gains, gains, k)
    if ideal == 0:
        return float("nan")
    return _tie_averaged_dcg(gains, scores, k) / ideal


def expected_random_ndcg(n: int, r: int, k: int) -> float:
    """Phase P14b: analytic expected nDCG@k of a uniformly random ranking of n items, r of them relevant (grade 1):
    every position holds a relevant item with probability r/n, and IDCG@k is fixed."""
    if r == 0:
        return float("nan")
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    return float((r / n) * disc[: min(k, n)].sum() / disc[: min(k, r)].sum())


def random_baseline(judg: pd.DataFrame, n_perm: int = 1000, seed: int = 12345) -> pd.DataFrame:
    """Phase P14b: per JD (jd_id order) the analytic expected nDCG@k and the mean over ``n_perm`` random permutations
    (numpy default_rng(seed)), using the consensus (median) grade per resume."""
    rng = np.random.default_rng(seed)
    cons = judg.groupby(["jd_id", "res_id"])["grade"].median().reset_index()
    rows = []
    for jd_id in sorted(cons["jd_id"].unique()):
        g = cons.loc[cons["jd_id"] == jd_id, "grade"].to_numpy(float)
        n, r = g.size, int((g > 0).sum())
        sims = {k: [] for k in KS}
        for _ in range(n_perm):
            perm = rng.permutation(n).astype(float)
            for k in KS:
                sims[k].append(ndcg_at_k(g, perm, k))
        row = {"jd_id": jd_id, "n": n, "n_relevant": r}
        for k in KS:
            row[f"ndcg@{k}_analytic"] = expected_random_ndcg(n, r, k)
            row[f"ndcg@{k}_simulated"] = float(np.mean(sims[k]))
        rows.append(row)
    return pd.DataFrame(rows)


BASELINES = ("tfidf", "bm25", "e5", "bge")


def paired_vs_baselines(wide: pd.DataFrame, n_resamples: int, seed: int, system: str = "mpnet_M") -> pd.DataFrame:
    """Phase P14b: per-JD paired comparison of ``system`` against each baseline for nDCG@5 and Spearman: mean
    difference, bootstrap 95% CI, two-sided Wilcoxon signed-rank p (zero differences dropped), Holm across all rows."""
    rows = []
    for metric in ("ndcg@5", "spearman"):
        for base in BASELINES:
            a, b = f"{metric}__{system}", f"{metric}__{base}"
            sub = wide[[a, b]].dropna()
            d = (sub[a] - sub[b]).to_numpy(float)
            lo, hi = bootstrap_ci(d, n_resamples, seed)
            nonzero = d[d != 0]
            p = float(st.wilcoxon(nonzero).pvalue) if nonzero.size else float("nan")
            rows.append({"metric": metric, "system": system, "baseline": base, "n_jds": int(d.size),
                         "mean_system": float(sub[a].mean()), "mean_baseline": float(sub[b].mean()),
                         "mean_diff": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi,
                         "n_nonzero": int(nonzero.size), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    ok = out["wilcoxon_p"].notna()
    out["p_holm"] = float("nan")
    out.loc[ok, "p_holm"] = holm(out.loc[ok, "wilcoxon_p"].tolist())
    return out


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# ---------------------------------------------------------------------------------------------- systems


class PrefixedEmbedder:
    """Adds a model-specific instruction prefix before encoding (e5: 'query: ' / 'passage: ')."""

    def __init__(self, inner, prefix: str):
        self.inner, self.prefix, self.model_name = inner, prefix, inner.model_name

    def encode(self, texts):
        return self.inner.encode([self.prefix + t for t in texts])


def clause_max_mean(unit_texts: list[str], clauses: list[JDClause], unit_emb, clause_emb) -> float:
    R = unit_emb.encode(unit_texts).astype(np.float64)
    J = clause_emb.encode([c.text for c in clauses]).astype(np.float64)
    s_hat, _ = best_matches(R @ J.T, clip_negative=True)
    return match_score(s_hat.tolist())


def score_pool(jd_text: str, clauses: list[JDClause], resumes: dict[str, ParsedResume], cfg,
               embedders: dict[str, Callable]) -> dict[str, dict[str, float]]:
    ids = sorted(resumes)
    texts = [resumes[r].text for r in ids]
    out: dict[str, dict[str, float]] = {s: {} for s in SYSTEMS}
    vec = TfidfVectorizer().fit([jd_text, *texts])
    sims = cosine_similarity(vec.transform([jd_text]), vec.transform(texts))[0]
    bm = BM25Okapi([tokens(t) for t in texts]).get_scores(tokens(jd_text))
    for i, r in enumerate(ids):
        out["tfidf"][r] = float(sims[i])
        out["bm25"][r] = float(bm[i])
        units = resume_units(resumes[r], cfg)
        if not units:
            raise DataMissingError(f"resume {r} has no experience bullets or skills lines; M is undefined")
        res, internals = match_units(units, clauses, embedders["mpnet"], cfg)
        out["mpnet_M"][r] = res.M
        out["mpnet_M_weighted"][r] = internals.M_weighted
        unit_texts = [u.text for u in units]
        out["e5"][r] = clause_max_mean(unit_texts, clauses, embedders["e5_passage"], embedders["e5_query"])
        out["bge"][r] = clause_max_mean(unit_texts, clauses, embedders["bge"], embedders["bge"])
    return out


def default_embedders(cfg) -> dict[str, Callable]:
    e5 = CachedEmbedder(get_embedder(E5_MODEL))
    return {"mpnet": CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)),
            "e5_query": PrefixedEmbedder(e5, "query: "), "e5_passage": PrefixedEmbedder(e5, "passage: "),
            "bge": CachedEmbedder(get_embedder(BGE_MODEL))}


# ---------------------------------------------------------------------------------------------- data


def load_matching_data(run: Run):
    root = require_dir(Path(run.data_dir) / "matching", "matching evaluation data")
    jd_dir = require_dir(root / "jds", "matching JDs")
    res_dir = require_dir(root / "resumes", "matching resumes")
    judg = read_csv(root / "judgments.csv", "relevance judgments", ["rater_id", "jd_id", "res_id", "grade"])
    run.track(root / "judgments.csv")
    if not judg["grade"].isin([0, 1, 2]).all():
        raise DataMissingError("judgments.csv: grade must be 0, 1 or 2")
    jds = {}
    for jd_id in sorted(judg["jd_id"].astype(str).unique()):
        p = jd_dir / f"{jd_id}.txt"
        if not p.is_file():
            raise DataMissingError(f"JD {jd_id} is judged but {p} is missing")
        jds[jd_id] = run.track(p).read_text(encoding="utf-8")
    files = {}
    for res_id in sorted(judg["res_id"].astype(str).unique()):
        cand = [p for p in (res_dir / f"{res_id}.pdf", res_dir / f"{res_id}.docx") if p.is_file()]
        if not cand:
            raise DataMissingError(f"resume {res_id} is judged but no {res_id}.pdf/.docx exists in {res_dir}")
        files[res_id] = run.track(cand[0])
    n_jd, n_raters = len(jds), judg["rater_id"].nunique()
    if n_jd < 15:
        run.warn(f"only {n_jd} JDs judged (spec asks for at least 15)")
    if n_raters < 3:
        run.warn(f"only {n_raters} raters (spec asks for at least 3)")
    if not (root / "jd_selection.md").is_file():
        run.warn("matching/jd_selection.md is missing: document how the JDs were selected")
    else:
        run.track(root / "jd_selection.md")
    return jds, files, judg


def agreement(judg: pd.DataFrame) -> dict[str, float]:
    judg = judg.assign(item=judg["jd_id"].astype(str) + "|" + judg["res_id"].astype(str))
    table = judg.pivot_table(index="rater_id", columns="item", values="grade", aggfunc="first")
    alpha = (krippendorff_alpha(table.to_numpy(dtype=float), "ordinal")  # eval/reliability.py (P13.4)
             if table.shape[0] >= 2 else float("nan"))
    return {"krippendorff_alpha_ordinal": alpha, "n_raters": int(table.shape[0]), "n_items": int(table.shape[1])}


def evaluate(jd_scores: dict[str, dict[str, dict[str, float]]], judg: pd.DataFrame, n_resamples: int, seed: int):
    cons = judg.groupby(["jd_id", "res_id"])["grade"].agg(["median", "mean"]).reset_index()
    cons["jd_id"], cons["res_id"] = cons["jd_id"].astype(str), cons["res_id"].astype(str)
    rows = []
    for jd_id, sys_scores in jd_scores.items():
        c = cons[cons["jd_id"] == jd_id].set_index("res_id")
        for system, scores in sys_scores.items():
            ids = sorted(scores)
            s = np.array([scores[r] for r in ids])
            row = {"jd_id": jd_id, "system": system, "n_resumes": len(ids)}
            for k in KS:
                row[f"ndcg@{k}"] = ndcg_at_k(c.loc[ids, "median"].to_numpy(), s, k)
            mean_grade = c.loc[ids, "mean"].to_numpy()
            row["spearman"] = (float(st.spearmanr(s, mean_grade).statistic)
                               if np.ptp(s) > 0 and np.ptp(mean_grade) > 0 and len(ids) >= 3 else float("nan"))
            rows.append(row)
    per_jd = pd.DataFrame(rows)
    summary = []
    for system in SYSTEMS:
        sub = per_jd[per_jd["system"] == system]
        for metric in [f"ndcg@{k}" for k in KS]:
            vals = sub[metric].dropna().to_numpy()
            lo, hi = bootstrap_ci(vals, n_resamples, seed) if vals.size else (float("nan"), float("nan"))
            summary.append({"system": system, "metric": metric, "value": float(vals.mean()) if vals.size else float("nan"),
                            "ci95_lo": lo, "ci95_hi": hi, "n_jds": int(vals.size)})
        rhos = sub["spearman"].dropna().to_numpy()
        if rhos.size:
            agg = fisher_z_mean(rhos.tolist())
            lo, hi = bootstrap_ci(rhos, n_resamples, seed, stat=lambda a, axis: np.tanh(
                np.mean(np.arctanh(np.clip(a, -0.999999, 0.999999)), axis=axis)))
        else:
            agg, lo, hi = float("nan"), float("nan"), float("nan")
        summary.append({"system": system, "metric": "spearman_fisher_z", "value": agg, "ci95_lo": lo, "ci95_hi": hi,
                        "n_jds": int(rhos.size)})
    wide = per_jd.pivot(index="jd_id", columns="system", values=[f"ndcg@{k}" for k in KS] + ["spearman"])
    wide.columns = [f"{m}__{s}" for m, s in wide.columns]
    return per_jd, pd.DataFrame(summary), wide.reset_index()


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         embedders: dict[str, Callable] | None = None) -> Path:
    run = start_run("matching_eval", data_dir, results_dir, run_id, config)
    jds, files, judg = load_matching_data(run)
    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser = ResumeParser(cfg, nlp)
    parsed = {r: parser.parse(p.read_bytes(), p.name) for r, p in files.items()}
    embedders = embedders or default_embedders(cfg)
    judg = judg.assign(jd_id=judg["jd_id"].astype(str), res_id=judg["res_id"].astype(str))
    jd_scores = {}
    score_rows = []
    for jd_id, jd_text in jds.items():
        pool = sorted(judg.loc[judg["jd_id"] == jd_id, "res_id"].unique())
        clauses = jd_clauses(jd_text, nlp, cfg)
        jd_scores[jd_id] = score_pool(jd_text, clauses, {r: parsed[r] for r in pool}, cfg, embedders)
        for system, sc in jd_scores[jd_id].items():
            score_rows += [{"jd_id": jd_id, "res_id": r, "system": system, "score": v} for r, v in sc.items()]
    rp = cfg.reproducibility
    per_jd, summary, wide = evaluate(jd_scores, judg, rp.bootstrap_resamples, rp.global_seed)
    run.write_csv("system_scores.csv", pd.DataFrame(score_rows))
    run.write_csv("per_jd_metrics.csv", per_jd)
    run.write_csv("per_jd_wide.csv", wide)
    run.write_csv("summary.csv", summary)
    run.write_json("agreement.json", agreement(judg))
    run.write_csv("random_baseline.csv", random_baseline(judg, 1000, rp.global_seed))  # Phase P14b
    run.write_csv("paired_vs_baselines.csv", paired_vs_baselines(wide, rp.bootstrap_resamples, rp.global_seed))
    run.extra_models.update({"e5": E5_MODEL, "bge": BGE_MODEL, "bge_prefix": "none", "e5_prefixes": "query:/passage:"})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Semantic matching evaluation (spec 15.2)")
