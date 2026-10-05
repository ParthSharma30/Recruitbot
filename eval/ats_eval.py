"""ATS / resume study (spec 15.3): A, κ, M and CRI before and after revision per participant, blinded recruiter
ratings before and after, inter-rater ICC(2,k), and the correlation between A and the recruiter ratings.

The generated report states that the improvement in A is partly endogenous: the same rules produced the advice
and measured the outcome; the recruiter ratings are the independent measure.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats as st

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.matcher import match_resume
from recruitbot.stage2_matcher.units import jd_clauses
from recruitbot.stage3_ats.scorer import ATSScorer

from .common import DataMissingError, cli, read_csv, require_dir, start_run
from .stats import icc, paired_compare

ENDOGENEITY_CAVEAT = (
    "The improvement in the ATS score A is partly endogenous: the same rules that produced the corrective advice "
    "also measured the outcome, so a higher post-revision A is expected by construction. The blinded recruiter "
    "ratings are the independent measure of improvement.")


def score_file(path: Path, jd_text: str, parser: ResumeParser, scorer: ATSScorer, embedder, cfg) -> dict[str, float]:
    parsed = parser.parse(path.read_bytes(), path.name)
    clauses = jd_clauses(jd_text, parser.nlp, cfg)
    match, _ = match_resume(parsed, clauses, embedder, cfg)
    ats = scorer.score(parsed, jd_text, clauses, None, match.M, client=None)  # rules only; advice not needed
    return {"A": ats.A, "kappa": ats.kappa, "M": match.M, "CRI": ats.CRI}


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("ats_eval", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "resume_study", "resume study data")
    parts = read_csv(root / "participants.csv", "participants",
                     ["participant_id", "condition", "domain", "pre_file", "post_file", "jd_file"])
    key = read_csv(root / "rating_key.csv", "rating key", ["file_id", "participant_id", "phase"])
    ratings = read_csv(root / "recruiter_ratings.csv", "recruiter ratings", ["rater_id", "file_id", "rating_1_10"])
    for name in ("participants.csv", "rating_key.csv", "recruiter_ratings.csv"):
        run.track(root / name)
    if not ratings["rating_1_10"].between(1, 10).all():
        raise DataMissingError("recruiter_ratings.csv: rating_1_10 must be within 1–10")
    if not key["phase"].isin(["pre", "post"]).all():
        raise DataMissingError("rating_key.csv: phase must be 'pre' or 'post'")
    unknown = sorted(set(ratings["file_id"].astype(str)) - set(key["file_id"].astype(str)))
    if unknown:
        raise DataMissingError(f"ratings reference file_ids missing from rating_key.csv: {unknown[:5]}")

    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser, scorer = ResumeParser(cfg, nlp), ATSScorer(cfg, nlp)
    embedder = CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size))
    rated = ratings.assign(file_id=ratings["file_id"].astype(str)).merge(
        key.assign(file_id=key["file_id"].astype(str), participant_id=key["participant_id"].astype(str)), on="file_id")
    mean_rating = rated.groupby(["participant_id", "phase"])["rating_1_10"].mean()

    rows, file_rows = [], []
    for _, p in parts.iterrows():
        pid = str(p["participant_id"])
        jd_path = root / "jds" / str(p["jd_file"])
        if not jd_path.is_file():
            raise DataMissingError(f"participant {pid}: JD file {jd_path} missing")
        jd_text = run.track(jd_path).read_text(encoding="utf-8")
        row = {"participant_id": pid, "condition": p["condition"], "domain": p["domain"]}
        for phase in ("pre", "post"):
            fp = root / "files" / str(p[f"{phase}_file"])
            if not fp.is_file():
                raise DataMissingError(f"participant {pid}: {phase} file {fp} missing")
            scores = score_file(run.track(fp), jd_text, parser, scorer, embedder, cfg)
            for k, v in scores.items():
                row[f"{k}_{phase}"] = v
            row[f"rating_{phase}"] = mean_rating.get((pid, phase), float("nan"))
            file_rows.append({"participant_id": pid, "phase": phase, **scores,
                              "mean_recruiter_rating": row[f"rating_{phase}"]})
        rows.append(row)
    scores_df = pd.DataFrame(rows)
    files_df = pd.DataFrame(file_rows)
    run.write_csv("participant_scores.csv", scores_df)
    run.write_csv("file_scores.csv", files_df)

    rp = cfg.reproducibility
    tests = []
    for metric in ("A", "kappa", "M", "CRI", "rating"):
        sub = scores_df[[f"{metric}_post", f"{metric}_pre"]].dropna()
        if len(sub) >= 3:
            res = paired_compare(sub[f"{metric}_post"], sub[f"{metric}_pre"], rp.bootstrap_resamples, rp.global_seed)
            tests.append({"metric": metric, **res})
        else:
            run.warn(f"paired test for {metric} not run: fewer than 3 complete pairs")
    run.write_csv("paired_tests.csv", pd.DataFrame(tests))

    icc2k, icc2k_ci = icc(ratings.assign(file_id=ratings["file_id"].astype(str)), "file_id", "rater_id",
                          "rating_1_10", kind="2,k")
    both = files_df.dropna(subset=["mean_recruiter_rating"])
    corr = {"n_files": int(len(both)),
            "spearman_A_vs_rating": float(st.spearmanr(both["A"], both["mean_recruiter_rating"]).statistic)
            if len(both) >= 3 else float("nan"),
            "pearson_A_vs_rating": float(st.pearsonr(both["A"], both["mean_recruiter_rating"]).statistic)
            if len(both) >= 3 else float("nan")}
    run.write_json("agreement_and_correlation.json", {
        "icc2k_recruiters": icc2k, "icc2k_ci95": list(icc2k_ci),
        "n_raters": int(ratings["rater_id"].nunique()), **corr})
    run.write_text("README.md", f"<!-- {run.provenance()} -->\n# Resume study\n\n**Caveat.** {ENDOGENEITY_CAVEAT}\n")
    run.extra["caveat"] = ENDOGENEITY_CAVEAT
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "ATS / resume study analysis (spec 15.3)")
