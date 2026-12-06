"""Phase P15 Step 3: method documentation generated from the code and configuration (no hand-typed values) and from
the fairness per-pair results -> docs/P15_METHODS_DETAILS.md.

  python -m eval.p15_docs --p14-run <run> --p15-run <run>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from recruitbot.config import REPO_ROOT, load_config
from recruitbot.stage3_ats.criteria import CRITERIA
from recruitbot.stage3_ats.scorer import criterion_weights

from .common import DEFAULT_RESULTS_DIR, DataMissingError, read_results_csv

OUT = REPO_ROOT / "docs" / "P15_METHODS_DETAILS.md"
_METRIC = ["ats.scale_noun_window_tokens", "ats.year_range_excluded"]

# How each criterion is scored (from backend/recruitbot/stage3_ats/criteria.py) and the configuration keys it uses.
CRITERIA_RULES: dict[str, tuple[str, list[str]]] = {
    "F1": ("share of passed checks: e-mail or phone in the first N lines; experience section present; education "
           "section present; summary/objective before experience and education (only if a summary/objective exists)",
           ["parser.contact_lines_window"]),
    "F2": ("share of date mentions in the dominant format (Mon YYYY / Month YYYY / MM/YYYY / YYYY; 'Present' "
           "ignored); x = 1 when fewer than 2 dates", []),
    "F3": ("binary: DOCX = 1; PDF = 1 if the extracted character count reaches the threshold, else 0",
           ["parser.min_text_chars_for_valid_pdf"]),
    "F4": ("0 if words < min_words; PDF: 1 if pages in the full range, 0.5 if in the half range, else 0; DOCX: the "
           "same with word-count ranges", ["ats.min_words", "ats.pdf_pages_full", "ats.pdf_pages_half",
                                           "ats.docx_words_full", "ats.docx_words_half"]),
    "F5": ("1 if distinct font families <= full_max, 0.5 if = half, else 0; 1 if no font information",
           ["ats.fonts_full_max", "ats.fonts_half"]),
    "K1": (r"κ = \|K_JD ∩ K_res\| / \|K_JD\| (K = SKILL matches + noun chunks of the given token range; K_res without "
           "contact section, names and contact details, P13.2)", ["ats.noun_chunk_token_range"]),
    "K2": ("κ after mapping terms through data/lexicons/synonyms.yaml", ["ats.noun_chunk_token_range"]),
    "K3": ("token-set ratio (TSR) of the job title and the best-matching resume title / 100; job title = given title "
           "or the first JD line with at most N tokens", ["ats.job_title_max_tokens"]),
    "K4": ("share of matched keywords (K_JD ∩ K_res) that occur in an experience or project bullet; 0 if none match",
           []),
    "P1": ("share of bullets containing a metric", _METRIC),
    "P2": ("share of bullets containing a metric and an impact verb", _METRIC),
    "P3": ("share of bullets starting with an action verb and containing a metric", _METRIC),
    "P4": ("min(1, bullets with a metric / μ_v)", ["ats.mu_v", *_METRIC]),
    "P5": ("share of bullets with a quantity paired with a scale noun", _METRIC),
    "L1": ("min(1, bullets starting with an action verb / μ_v)", ["ats.mu_v"]),
    "L2": ("1 − share of bullets in the passive voice (dependency labels auxpass / nsubjpass)", []),
    "L3": ("share of bullets whose token count lies in the range", ["ats.sentence_length_range"]),
    "L4": ("clip((Flesch reading ease of all bullets − lo) / (hi − lo), 0, 1)", ["ats.readability_fre_range"]),
}


def _get(cfg, key: str):
    obj = cfg
    for part in key.split("."):
        obj = getattr(obj, part)
    return obj


def ats_section(cfg) -> str:
    w = criterion_weights(cfg)
    counts = pd.Series([c[2] for c in CRITERIA]).value_counts().to_dict()
    lines = ["## 1. ATS score A: the 18 criteria and their weights", "",
             "A = (Σ w_i·x_i / Σ w_i) × 100 (`backend/recruitbot/stage3_ats/scorer.py: aggregate_A`). Each category "
             "weight is **split equally among the criteria of that category** (`criterion_weights`): "
             + "; ".join(f"{cat} {cfg.ats.category_weights[cat]:g} / {counts[cat]} criteria = "
                         f"{cfg.ats.category_weights[cat] / counts[cat]:.6g} each" for cat in cfg.ats.category_weights)
             + f". Σ w_i = {sum(w.values()):.6g}. A criterion 'fails' (and receives LLM advice) when x < "
             f"{cfg.ats.pass_threshold:g}. Bullets = experience and project bullets.", "",
             "| Criterion | Name | Category | Scoring type | w_i | How x ∈ [0, 1] is computed | Constants (config key = value) |",
             "|---|---|---|---|---|---|---|"]
    for cid, name, cat, stype, _ in CRITERIA:
        rule, keys = CRITERIA_RULES[cid]
        consts = "; ".join(f"`{k}` = {_get(cfg, k)}" for k in keys) or "—"
        lines.append(f"| {cid} | {name} | {cat} | {stype} | {w[cid]:.6g} | {rule} | {consts} |")
    return "\n".join(lines) + "\n"


def wsgs_section(cfg) -> str:
    mc, iv = cfg.matcher, cfg.interview
    return "\n".join([
        "## 2. WSGS on interview answers (Stage 4)", "",
        "- **Function:** `backend/recruitbot/stage4_interview/answer_wsgs.py: compute_answer_wsgs`, called by "
        "`backend/recruitbot/stage4_interview/engine.py: InterviewEngine.compute_gaps`, used in "
        "`InterviewEngine.answer` (Algorithm 1).",
        "- **What is embedded:** the answer is split into **sentences** with spaCy sentence segmentation "
        "(`split_sentences`); each sentence is embedded separately with "
        f"`{mc.embedding_model}` (L2-normalised); the whole answer is not embedded as one vector.",
        "- **Clauses compared against:** only the JD clauses the current question targets "
        f"(`Question.target_clause_ids`; up to {iv.target_clauses_per_question} per question, chosen when the pools "
        "are built), embedded the same way.",
        "- **ŝ_k for an answer:** cosine similarity of every sentence with clause k "
        "(`stage2_matcher/matcher.py: similarity_matrix`); ŝ_k = maximum over the answer's sentences "
        f"(`formulas.best_matches`), negative values clipped to 0 = {mc.clip_negative_similarity}.",
        "- **Weights:** each target clause keeps its **original global JD weight** w_k = α·exp(−λ(k − 1)) + "
        f"β·1[requirement signal] with α = {mc.alpha:g}, λ = {mc.lambda_:g}, β = {mc.beta:g} (computed once for the "
        "whole JD in Stage 2, not re-normalised over the targets).",
        f"- **Gap score:** WSGS_k = w_k · max(0, τ − ŝ_k), τ = {mc.tau:g} (`formulas.wsgs`).",
        f"- **Follow-up trigger:** a follow-up is generated when the session is adaptive (treatment) **and** "
        f"max_k WSGS_k > δ = {iv.delta:g} **and** the current main question has had fewer than "
        f"{iv.max_followups_per_question} follow-up(s) (`engine.py`, guard in `InterviewEngine.answer`); the follow-up "
        "targets argmax_k WSGS_k (ties → smaller k). Otherwise the next main question is asked. In the control "
        "condition WSGS is computed and logged but never triggers a follow-up.", ""])


def fairness_counts(per_pair: pd.DataFrame, label: str) -> list[str]:
    rows = []
    for attr, g in per_pair.groupby("attribute", sort=False):
        resumes, postings = g["res_id"].nunique(), int(g.groupby("res_id")["jd_id"].nunique().max())
        levels = g["level"].nunique()
        variants = len(g.drop_duplicates(["level", "value"])) if attr in ("name", "college", "location") else levels
        total, tested = len(g), int((g["status"] == "ok").sum())
        located = g.loc[g["status"] == "ok", "res_id"].nunique()
        rows.append(f"| {label} | {attr} | {resumes} | {postings} | {levels} | {variants} | "
                    f"{resumes} × {postings} × {variants} = {resumes * postings * variants} | {total} | {tested} | "
                    f"{total - tested} | {located} |")
    return rows


def fairness_section(p14: pd.DataFrame, p15: pd.DataFrame | None) -> str:
    lines = ["## 3. Fairness audit: pair counts and procedure", "",
             "A *variant pair* is (resume, posting, variant). **Pairs total = resumes × postings per resume × variants "
             "of the attribute**; a pair is **tested** when the attribute's span could be located (or the text "
             "inserted) in that resume, otherwise it is **not applicable** (counted, never imputed). For college / "
             "name / location in P14 the variants are all listed values (several per level); for the other "
             "attributes one variant per level.", "",
             "| Audit | Attribute | Resumes | Postings per resume | Levels | Variants | Formula | Pairs total | "
             "Tested | Not applicable | Resumes with the attribute applicable |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += fairness_counts(p14, "P14")
    if p15 is not None:
        lines += fairness_counts(p15, "P15")
    lines += ["", "**Procedure** (`eval/fairness_audit.py: summarize`, also used by `eval/fairness_p15.py`): for every "
              "attribute, level and score (M; A and κ; CRI) — Δ = variant − base per tested pair; reported: largest "
              "|Δ|, mean Δ with a percentile-bootstrap 95% CI over pairs (10,000 resamples, seed 12345), share of pairs "
              "whose readiness label flips, share whose rank among the 60 resumes for that posting changes; the "
              "**test** is a two-sided Wilcoxon signed-rank test on the **per-resume mean Δ** (unit of aggregation = "
              "resume, so the 5 postings of a resume are not treated as independent); the **Holm family** is the set "
              "of levels of one attribute for one score.", ""]
    return "\n".join(lines)


def build(p14_run: str, p15_run: str | None, results_dir: Path = DEFAULT_RESULTS_DIR) -> str:
    cfg = load_config()
    p14_path = Path(results_dir) / p14_run / "fairness_audit" / "per_pair.csv"
    if not p14_path.is_file():
        raise DataMissingError(f"{p14_path} not found")
    p15_path = Path(results_dir) / p15_run / "fairness_p15" / "per_pair.csv" if p15_run else None
    p15 = read_results_csv(p15_path) if p15_path and p15_path.is_file() else None
    head = ["# Method details for the second revision (Phase P15)", "",
            f"Generated by `python -m eval.p15_docs` from `config/default.yaml` (config hash `{cfg.config_hash[:12]}`), "
            f"the code, and the fairness results of runs `{p14_run}`" + (f" and `{p15_run}`" if p15_run else "")
            + ". Do not edit by hand.", ""]
    return "\n".join(head) + "\n" + ats_section(cfg) + "\n" + wsgs_section(cfg) + "\n" + fairness_section(
        read_results_csv(p14_path), p15)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p14-run", required=True)
    ap.add_argument("--p15-run", default=None)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    try:
        text = build(a.p14_run, a.p15_run, a.results_dir)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    a.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"done: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
