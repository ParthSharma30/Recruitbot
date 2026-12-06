"""Phase P15 (second revision): larger matching benchmark on the same public data, following
docs/ANALYSIS_PLAN_P15.md §1 exactly.

  python -m eval.public_p15 prepare    -> data/eval/public_p15/ (+ data/eval/public_p15_unique/ if feasible)

Reuses the P14 resume eligibility (``data/eval/public/selection/resume_eligibility.csv``, cached by PDF SHA-256) and
the P14 pool builder. No label is created: relevance is the dataset's resume category.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from recruitbot.config import REPO_ROOT, AppConfig, load_config

from .common import DataMissingError
from .public_data import (
    PUBLIC_DIR,
    SEED,
    TITLE_KEYWORDS,
    JDCandidate,
    _copy,
    _id_key,
    _pdf_root,
    _postings_csv,
    _reset,
    _write,
    build_pools,
    jd_candidates,
)

P15_DIR = REPO_ROOT / "data" / "eval" / "public_p15"
P15_UNIQUE_DIR = REPO_ROOT / "data" / "eval" / "public_p15_unique"
PER_CATEGORY = 10
MIN_PER_CATEGORY = 10
MIN_CLAUSES = 3

# Plan §1.1 (fixed before selection). The first six rows are the P14 table unchanged.
P15_TITLE_KEYWORDS: dict[str, list[str]] = {
    **TITLE_KEYWORDS,
    "SALES": ["sales", "account executive"],
    "HR": ["human resources", "hr", "recruiter", "recruiting", "talent acquisition"],
    "ACCOUNTANT": ["accountant", "accounting", "bookkeeper", "bookkeeping", "payroll"],
    "DESIGNER": ["designer", "ux", "ui", "graphic design"],
    "TEACHER": ["teacher", "tutor", "instructor", "teaching", "esl"],
    "HEALTHCARE": ["nurse", "nursing", "medical", "healthcare", "clinical", "physician", "pharmacist", "caregiver",
                   "therapist"],
    "DIGITAL-MEDIA": ["digital media", "social media", "digital marketing", "seo", "content marketing", "copywriter",
                      "content writer"],
    "PUBLIC-RELATIONS": ["public relations", "pr", "communications"],
    "BPO": ["customer service", "call center", "customer support", "customer care", "contact center"],
    "CHEF": ["chef", "cook", "culinary", "kitchen"],
    "CONSTRUCTION": ["construction", "foreman", "carpenter"],
    "AVIATION": ["pilot", "aviation", "aircraft", "flight attendant"],
    "AUTOMOBILE": ["automotive", "mechanic", "auto technician"],
    "FITNESS": ["fitness", "personal trainer", "gym", "yoga"],
    "AGRICULTURE": ["agriculture", "agricultural", "farm", "agronomist"],
    "APPAREL": ["apparel", "fashion", "garment"],
    "ARTS": ["artist", "illustrator", "art director", "musician"],
    "ADVOCATE": ["lawyer", "attorney", "paralegal", "legal counsel", "advocate"],
}
P15_CATEGORIES = list(P15_TITLE_KEYWORDS)


def _kw(kw: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(kw.lower()).replace(r"\ ", r"\s+") + r"(?![a-z0-9])")


_P15_PATTERNS = {cat: [_kw(k) for k in kws] for cat, kws in P15_TITLE_KEYWORDS.items()}

NOT_RUN = {
    "ner_eval": "not run: no public resume NER dataset with both a clear research licence and documented human "
                "annotation (unchanged from P14)",
    "ats_eval": "not run: requires human participants and recruiter ratings (resume study)",
    "interview_eval": "not run: requires human participants",
    "llm_reliability": "not run: requires logged answers from interview participants",
    "sensitivity": "not run on the P15 benchmark: not requested by the P15 plan (P14 reports sensitivity)",
    "fairness_audit": "not run on the P15 benchmark: the P15 fairness extension uses the P14 sample "
                      "(eval.fairness_p15, plan §4)",
    "fairness_explain": "not run on the P15 benchmark: depends on fairness_audit (see above)",
    "latency_eval": "not run on the P15 benchmark: not requested by the P15 plan (P14 reports latency)",
    "participant_flow": "not run: requires human participants",
    "sus": "not run: requires human participants",
    "stats": "not run: the pre-declared hypotheses require study data; the P15 comparisons are computed by "
             "eval.p15_stats",
}


def title_categories_p15(title: str) -> set[str]:
    t = (title or "").lower()
    return {cat for cat, pats in _P15_PATTERNS.items() if any(p.search(t) for p in pats)}


def select_jds_p15(cands: list[JDCandidate], n_clauses, seed: int = SEED) -> tuple[list[JDCandidate], list[dict]]:
    """Plan §1.1: per category in table order, K >= 3; kept if >= 10 eligible; sorted by job_id, rng.shuffle with one
    shared random.Random(seed), first 10 taken. Dropped categories use no posting."""
    rng = random.Random(seed)
    chosen, notes = [], []
    for cat in P15_CATEGORIES:
        pool = sorted((c for c in cands if c.category == cat), key=lambda c: c.job_id)
        eligible = [c for c in pool if n_clauses(c.text) >= MIN_CLAUSES]
        kept = len(eligible) >= MIN_PER_CATEGORY
        if kept:
            rng.shuffle(eligible)
            chosen += eligible[:PER_CATEGORY]
        notes.append({"category": cat, "candidates": len(pool), "eligible_K>=3": len(eligible),
                      "kept": kept, "selected": PER_CATEGORY if kept else 0,
                      "reason": "" if kept else f"fewer than {MIN_PER_CATEGORY} eligible postings"})
    return chosen, notes


def unique_pools(jds: list[tuple[str, str]], resumes: pd.DataFrame, seed: int = SEED, n_same: int = 5,
                 n_other: int = 15) -> tuple[pd.DataFrame | None, dict]:
    """Plan §1.2 sensitivity check: each resume in at most one pool. Greedy with a new random.Random(seed): phase 1
    same-category draws, phase 2 other-category draws, postings in jd_id order. Returns (judgments, info); judgments is
    None and info['status'] = 'not possible' when a draw lacks unused resumes."""
    rng = random.Random(seed)
    elig = resumes[resumes["eligible"]].copy()
    elig["res_id"] = elig["res_id"].astype(str)
    cats = dict(zip(elig["res_id"], elig["category"], strict=True))
    order = sorted(jds)
    used: set[str] = set()
    picks: dict[str, list[str]] = {}
    for jd_id, cat in order:
        free = sorted((r for r, c in cats.items() if c == cat and r not in used), key=_id_key)
        if len(free) < n_same:
            return None, {"status": "not possible", "step": "same-category", "jd_id": jd_id, "category": cat,
                          "needed": n_same, "available_unused": len(free)}
        chosen = rng.sample(free, n_same)
        used.update(chosen)
        picks[jd_id] = chosen
    for jd_id, cat in order:
        free = sorted((r for r, c in cats.items() if c != cat and r not in used), key=lambda r: (cats[r], _id_key(r)))
        if len(free) < n_other:
            return None, {"status": "not possible", "step": "other-category", "jd_id": jd_id, "category": cat,
                          "needed": n_other, "available_unused": len(free),
                          "resumes_needed_total": (n_same + n_other) * len(order), "eligible_resumes": len(cats)}
        chosen = rng.sample(free, n_other)
        used.update(chosen)
        picks[jd_id] += chosen
    jd_cat = dict(order)
    rows = [{"rater_id": "category_label", "jd_id": j, "res_id": r, "grade": int(cats[r] == jd_cat[j]),
             "resume_category": cats[r], "jd_category": jd_cat[j]} for j, rs in picks.items() for r in rs]
    return pd.DataFrame(rows), {"status": "possible", "resumes_used": len(used), "eligible_resumes": len(cats)}


def reuse_summary(judg: pd.DataFrame) -> dict:
    counts = judg.groupby("res_id").size()
    return {"pairs": int(len(judg)), "distinct_resumes": int(counts.size), "reused_resumes": int((counts > 1).sum()),
            "appearances_min": int(counts.min()), "appearances_median": float(counts.median()),
            "appearances_max": int(counts.max())}


def _write_matching(out: Path, judg: pd.DataFrame, texts: dict[str, str], pdf_root: Path, paths: dict[str, str],
                    notes_md: str) -> None:
    m = out / "matching"
    _reset(m)
    for jd_id in sorted(set(judg["jd_id"])):
        _write(m / "jds" / f"{jd_id}.txt", texts[jd_id])
    for rid in sorted(set(judg["res_id"])):
        _copy(pdf_root / paths[rid], m / "resumes" / f"{rid}.pdf")
    judg[["rater_id", "jd_id", "res_id", "grade"]].to_csv(m / "judgments.csv", index=False, lineterminator="\n")
    _write(m / "jd_selection.md", notes_md)


def prepare_p15(public_dir: Path = PUBLIC_DIR, out_dir: Path = P15_DIR, unique_dir: Path = P15_UNIQUE_DIR,
                cfg: AppConfig | None = None) -> Path:
    from recruitbot.nlp import get_nlp
    from recruitbot.stage2_matcher.units import MatchValidationError, jd_clauses

    cfg = cfg or load_config()
    elig_path = public_dir / "selection" / "resume_eligibility.csv"
    if not elig_path.is_file():
        raise DataMissingError(f"{elig_path} not found: run `python -m eval.public_data prepare` first")
    resumes = pd.read_csv(elig_path, dtype={"res_id": str})
    resumes["eligible"] = resumes["eligible"].astype(str).str.lower().eq("true")
    pdf_root = _pdf_root(public_dir)
    paths = dict(zip(resumes["res_id"], resumes["path"], strict=True))

    postings = pd.read_csv(_postings_csv(public_dir))
    cands, log = jd_candidates(postings, categorize=title_categories_p15)
    nlp = get_nlp(cfg)
    k_cache: dict[int, int] = {}

    def n_clauses(text: str) -> int:
        if hash(text) not in k_cache:
            try:
                k_cache[hash(text)] = len(jd_clauses(text, nlp, cfg))
            except MatchValidationError:
                k_cache[hash(text)] = 0
        return k_cache[hash(text)]

    chosen, notes = select_jds_p15(cands, n_clauses)
    if not chosen:
        raise DataMissingError("no category reached 10 eligible postings")
    sel = out_dir / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    log.to_csv(sel / "posting_log.csv", index=False, lineterminator="\n")
    pd.DataFrame(notes).to_csv(sel / "category_counts.csv", index=False, lineterminator="\n")
    pd.DataFrame([{"category": c, "keywords": "; ".join(k)} for c, k in P15_TITLE_KEYWORDS.items()]).to_csv(
        sel / "title_keyword_table.csv", index=False, lineterminator="\n")
    jds = [(f"emscad_{c.job_id}", c.category) for c in chosen]
    texts = {f"emscad_{c.job_id}": c.text for c in chosen}
    p14_sel = public_dir / "selection" / "selected_jds.csv"
    p14_ids = set(pd.read_csv(p14_sel)["jd_id"]) if p14_sel.is_file() else set()
    pd.DataFrame([{"jd_id": f"emscad_{c.job_id}", "job_id": c.job_id, "category": c.category, "title": c.title,
                   "n_clauses": n_clauses(c.text), "in_p14": f"emscad_{c.job_id}" in p14_ids} for c in chosen]).to_csv(
        sel / "selected_jds.csv", index=False, lineterminator="\n")

    judg = build_pools(jds, resumes)
    judg.to_csv(sel / "pools_with_categories.csv", index=False, lineterminator="\n")
    kept = [n["category"] for n in notes if n["kept"]]
    notes_md = ("# JD selection (generated by `python -m eval.public_p15 prepare`)\n\nProcedure fixed in "
                "`docs/ANALYSIS_PLAN_P15.md` §1.1 before selection; selected by code, not by a person.\n")
    _write_matching(out_dir, judg, texts, pdf_root, paths, notes_md)
    _write(out_dir / "NOT_RUN.yaml", yaml.safe_dump(NOT_RUN, sort_keys=True, width=1000))

    uj, uinfo = unique_pools(jds, resumes)
    if uj is not None:
        uj.to_csv(sel / "unique_pools_with_categories.csv", index=False, lineterminator="\n")
        _write_matching(unique_dir, uj, texts, pdf_root, paths, notes_md + "\nUnique-resume pools (plan §1.2).\n")
        _write(unique_dir / "NOT_RUN.yaml", yaml.safe_dump(NOT_RUN, sort_keys=True, width=1000))
    summary = {"plan": "docs/ANALYSIS_PLAN_P15.md", "seed": SEED, "categories_tried": len(notes),
               "categories_kept": kept, "categories_dropped": [n["category"] for n in notes if not n["kept"]],
               "postings_selected": len(chosen), "postings_also_in_p14": int(sum(j in p14_ids for j, _ in jds)),
               "reuse": reuse_summary(judg), "unique_pools": uinfo,
               "prepared_at": datetime.now(UTC).isoformat()}
    _write(sel / "summary.json", json.dumps(summary, indent=1, default=str))
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare"])
    ap.add_argument("--public-dir", type=Path, default=PUBLIC_DIR)
    ap.add_argument("--out-dir", type=Path, default=P15_DIR)
    ap.add_argument("--unique-dir", type=Path, default=P15_UNIQUE_DIR)
    a = ap.parse_args(argv)
    try:
        out = prepare_p15(a.public_dir, a.out_dir, a.unique_dir)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
