"""Phase P14: public-data evaluation inputs, following docs/ANALYSIS_PLAN_P14.md exactly.

  python -m eval.public_data download   Kaggle API (author's token in ~/.kaggle); SHA-256 of every file -> SOURCE.md
  python -m eval.public_data prepare    eligibility, JD selection, pools, fairness sample -> harness layout

No label is created or edited here: relevance is the dataset's own resume category (objective metadata).
Nothing is written outside data/eval/public/ (git-ignored); the data are never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from recruitbot.config import REPO_ROOT, AppConfig, load_config

from .common import DataMissingError

PUBLIC_DIR = REPO_ROOT / "data" / "eval" / "public"
SEED = 12345  # reproducibility.global_seed; fixed in the analysis plan

DATASETS = {
    "resumes": {"ref": "snehaanbhawal/resume-dataset", "name": "Resume Dataset (Snehaan Bhawal)",
                "url": "https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset",
                "licence": "CC0: Public Domain (as stated on the Kaggle page, read 2026-10-06)",
                "caveat": "The page states the resumes were scraped from example resumes on www.livecareer.com; the CC0 "
                          "licence is the uploader's declaration and upstream rights could not be verified."},
    "postings": {"ref": "shivamb/real-or-fake-fake-jobposting-prediction",
                 "name": "Real / Fake Job Posting Prediction (EMSCAD, University of the Aegean; Kaggle mirror)",
                 "url": "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction",
                 "licence": "CC0: Public Domain (as stated on the Kaggle page, read 2026-10-06)",
                 "caveat": "Original site emscad.samos.aegean.gr could not be reached on 2026-10-06; the licence used is "
                           "the one stated on the Kaggle mirror."},
}

# Analysis plan §3 (fixed before selection). Order matters only for sampling (categories are sampled in this order).
TITLE_KEYWORDS: dict[str, list[str]] = {
    "INFORMATION-TECHNOLOGY": ["software", "developer", "programmer", "devops", "system administrator",
                               "systems administrator", "network administrator", "it support", "it manager",
                               "help desk", "helpdesk", "web developer", "full stack", "front end", "frontend",
                               "back end", "backend"],
    "ENGINEERING": ["mechanical engineer", "electrical engineer", "civil engineer", "chemical engineer",
                    "process engineer", "manufacturing engineer", "structural engineer", "design engineer",
                    "project engineer", "field engineer"],
    "CONSULTANT": ["consultant"],
    "BUSINESS-DEVELOPMENT": ["business development"],
    "FINANCE": ["finance", "financial"],
    "BANKING": ["bank", "banking", "teller", "loan officer"],
}
TARGET_CATEGORIES = list(TITLE_KEYWORDS)
JDS_PER_CATEGORY = 5
MIN_JD_CLAUSES = 3
POOL_SAME, POOL_OTHER = 5, 15
FAIRNESS_PER_CATEGORY = 10

NOT_RUN = {
    "ner_eval": "not run: no public resume NER dataset with both a clear research licence and documented human "
                "annotation (DataTurks: licence 'Unknown'; MIT alternatives document neither annotation nor source)",
    "ats_eval": "not run: requires human participants and recruiter ratings (resume study)",
    "interview_eval": "not run: requires human participants",
    "llm_reliability": "not run: requires logged answers from interview participants",
    "sus": "not run: requires human participants",
    "participant_flow": "not run: requires human participants",
    "stats": "not run: the pre-declared hypotheses require study data (S4 is reported descriptively from "
             "matching_eval only)",
}


# ---------------------------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _kw_pattern(kw: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(kw.lower()).replace(r"\ ", r"\s+") + r"(?![a-z0-9])")


_PATTERNS = {cat: [_kw_pattern(k) for k in kws] for cat, kws in TITLE_KEYWORDS.items()}


def title_categories(title: str) -> set[str]:
    """Categories whose keywords occur in the title (case-insensitive, whole words)."""
    t = (title or "").lower()
    return {cat for cat, pats in _PATTERNS.items() if any(p.search(t) for p in pats)}


def jd_text(row: dict) -> str:
    """Plan §3: title + description + requirements (empty fields skipped)."""
    parts = [str(row.get(k) or "").strip() for k in ("title", "description", "requirements")]
    return "\n".join(p for p in parts if p and p.lower() != "nan")


@dataclass
class JDCandidate:
    job_id: int
    category: str
    title: str
    text: str


def jd_candidates(postings: pd.DataFrame, categorize=None) -> tuple[list[JDCandidate], pd.DataFrame]:
    """Plan §3 filters except K >= 3 (needs the NLP pipeline). Returns candidates and a log of every posting."""
    log, cands, seen = [], [], set()
    for row in postings.sort_values("job_id").to_dict("records"):
        jid = int(row["job_id"])
        if int(row.get("fraudulent", 0)) != 0:
            log.append({"job_id": jid, "status": "excluded", "reason": "fraudulent"})
            continue
        key = tuple(str(row.get(k) or "") for k in ("title", "description", "requirements"))
        if key in seen:
            log.append({"job_id": jid, "status": "excluded", "reason": "duplicate of a smaller job_id"})
            continue
        seen.add(key)
        cats = (categorize or title_categories)(str(row.get("title") or ""))
        if not cats:
            log.append({"job_id": jid, "status": "excluded", "reason": "title matches no category"})
            continue
        if len(cats) > 1:
            log.append({"job_id": jid, "status": "excluded", "reason": f"ambiguous title: {sorted(cats)}"})
            continue
        cat = next(iter(cats))
        cands.append(JDCandidate(jid, cat, str(row.get("title") or ""), jd_text(row)))
        log.append({"job_id": jid, "status": "candidate", "reason": cat})
    return cands, pd.DataFrame(log)


def select_jds(cands: list[JDCandidate], n_clauses, seed: int = SEED) -> tuple[list[JDCandidate], list[dict]]:
    """Plan §3: per category (in TARGET_CATEGORIES order) keep K >= 3, sort by job_id, rng.shuffle with one shared
    random.Random(seed), take the first 5. ``n_clauses(text) -> int`` counts matcher JD clauses."""
    rng = random.Random(seed)
    chosen, notes = [], []
    for cat in TARGET_CATEGORIES:
        pool = sorted((c for c in cands if c.category == cat), key=lambda c: c.job_id)
        eligible = [c for c in pool if n_clauses(c.text) >= MIN_JD_CLAUSES]
        rng.shuffle(eligible)
        take = eligible[:JDS_PER_CATEGORY]
        chosen += take
        notes.append({"category": cat, "candidates": len(pool), "eligible_K>=3": len(eligible), "selected": len(take),
                      "shortfall": JDS_PER_CATEGORY - len(take)})
    return chosen, notes


def build_pools(jds: list[tuple[str, str]], resumes: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Plan §4: for each (jd_id, category) in jd_id order: 5 same-category + 15 other-category eligible resumes,
    drawn with a new random.Random(seed) via rng.sample. Returns judgments rows (grade 1 = same category)."""
    rng = random.Random(seed)
    elig = resumes[resumes["eligible"]].copy()
    elig["res_id"] = elig["res_id"].astype(str)
    rows = []
    cats = dict(zip(elig["res_id"], elig["category"], strict=True))
    for jd_id, cat in sorted(jds):
        same = sorted(elig.loc[elig["category"] == cat, "res_id"], key=_id_key)
        other = elig.loc[elig["category"] != cat].sort_values(["category", "res_id"], key=_sort_key)
        other_ids = other["res_id"].tolist()
        if len(same) < POOL_SAME or len(other_ids) < POOL_OTHER:
            raise DataMissingError(f"{jd_id}: not enough eligible resumes for the pool ({len(same)} same, "
                                   f"{len(other_ids)} other)")
        picked_same = rng.sample(same, POOL_SAME)
        picked_other = rng.sample(other_ids, POOL_OTHER)
        for rid in picked_same + picked_other:
            rows.append({"rater_id": "category_label", "jd_id": jd_id, "res_id": rid,
                         "grade": int(cats[rid] == cat), "resume_category": cats[rid], "jd_category": cat})
    return pd.DataFrame(rows)


def fairness_sample(resumes: pd.DataFrame, seed: int = SEED) -> list[tuple[str, str]]:
    """Plan §5: 10 eligible resumes per target category (categories in §3 order), new random.Random(seed)."""
    rng = random.Random(seed)
    elig = resumes[resumes["eligible"]]
    out = []
    for cat in TARGET_CATEGORIES:
        ids = sorted(elig.loc[elig["category"] == cat, "res_id"].astype(str), key=_id_key)
        if len(ids) < FAIRNESS_PER_CATEGORY:
            raise DataMissingError(f"fairness sample: only {len(ids)} eligible resumes in {cat}")
        out += [(rid, cat) for rid in rng.sample(ids, FAIRNESS_PER_CATEGORY)]
    return out


def _id_key(rid: str):
    return (0, int(rid), rid) if str(rid).isdigit() else (1, 0, str(rid))


def _sort_key(col: pd.Series) -> pd.Series:
    return col.map(_id_key) if col.name == "res_id" else col


# ---------------------------------------------------------------------------------------------- resume eligibility


def resume_eligibility(pdf_root: Path, cfg: AppConfig, cache: Path) -> pd.DataFrame:
    """Plan §2: parse every PDF with the normal PDF path; eligible = parsed, file_format_valid, >= 1 resume unit.
    Results are cached by PDF SHA-256 (a cached row is reused only for an identical file)."""
    from recruitbot.nlp import get_nlp
    from recruitbot.stage1_parser.parser import ResumeParser
    from recruitbot.stage2_matcher.units import resume_units

    cached = {}
    if cache.is_file():
        for r in pd.read_csv(cache, dtype={"res_id": str}).to_dict("records"):
            cached[(r["res_id"], r["sha256"])] = r
    parser = None
    rows = []
    pdfs = sorted(pdf_root.glob("*/*.pdf"), key=lambda p: (p.parent.name, _id_key(p.stem)))
    if not pdfs:
        raise DataMissingError(f"no PDFs under {pdf_root}/<CATEGORY>/")
    for i, pdf in enumerate(pdfs, 1):
        sha = sha256_file(pdf)
        if (pdf.stem, sha) in cached:
            rows.append(cached[(pdf.stem, sha)])
            continue
        if parser is None:
            parser = ResumeParser(cfg, get_nlp(cfg))
        row = {"res_id": pdf.stem, "category": pdf.parent.name, "sha256": sha, "path": pdf.relative_to(pdf_root).as_posix()}
        try:
            parsed = parser.parse(pdf.read_bytes(), pdf.name)
        except Exception as exc:  # noqa: BLE001 - every failure is recorded with its type, never hidden
            rows.append({**row, "eligible": False, "reason": f"parse error: {type(exc).__name__}", "n_units": 0})
            continue
        n_units = len(resume_units(parsed, cfg))
        reason = ("file_format_valid is false" if not parsed.file_format_valid
                  else "no resume units (experience bullets or skills lines)" if n_units == 0 else "")
        rows.append({**row, "eligible": not reason, "reason": reason, "n_units": n_units})
        if i % 100 == 0:
            print(f"[public_data] parsed {i}/{len(pdfs)}", flush=True)
            pd.DataFrame(rows).to_csv(cache, index=False)
    out = pd.DataFrame(rows)
    out["eligible"] = out["eligible"].astype(str).str.lower().eq("true")
    out.to_csv(cache, index=False)
    return out


# ---------------------------------------------------------------------------------------------- download / SOURCE.md


def download(public_dir: Path = PUBLIC_DIR) -> Path:
    raw = public_dir / "raw"
    for key, d in DATASETS.items():
        dest = raw / key
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", d["ref"], "-p", str(dest), "--unzip"]
        print(f"[public_data] downloading {d['ref']}", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise DataMissingError(f"Kaggle download of {d['ref']} failed: {res.stderr.strip() or res.stdout.strip()}")
        meta = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "metadata", "-d", d["ref"], "-p", str(dest)],
                              capture_output=True, text=True)
        if meta.returncode != 0:
            raise DataMissingError(f"Kaggle metadata of {d['ref']} failed: {meta.stderr.strip()}")
        fetch_listing(d["ref"], dest)
    return write_source(public_dir)


def fetch_listing(ref: str, dest: Path) -> Path:
    """The Kaggle listing row of the dataset (size, lastUpdated), saved as kaggle_listing.csv: Kaggle exposes no
    version number, so the version is recorded as dataset id + last-updated time."""
    res = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "list", "-s", ref, "--csv"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise DataMissingError(f"Kaggle listing of {ref} failed: {res.stderr.strip()}")
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("ref,") or ln.startswith(ref + ",")]
    if len(lines) < 2:
        raise DataMissingError(f"Kaggle listing has no row for {ref}")
    out = dest / "kaggle_listing.csv"
    out.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    return out


def write_source(public_dir: Path = PUBLIC_DIR) -> Path:
    raw = public_dir / "raw"
    today = datetime.now(UTC).date().isoformat()
    lines = ["# Public evaluation data — sources (Phase P14)", "",
             "Downloaded by `python -m eval.public_data download` with the Kaggle API. Never committed or redistributed.",
             ""]
    for key, d in DATASETS.items():
        dest = raw / key
        files = sorted(p for p in dest.rglob("*") if p.is_file()
                       and p.name not in ("dataset-metadata.json", "kaggle_listing.csv"))
        if not files:
            raise DataMissingError(f"{dest} is empty: run the download first")
        meta_path = dest / "dataset-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if isinstance(meta, str):
            meta = json.loads(meta)
        info = meta.get("info", meta) if isinstance(meta, dict) else {}
        lic = ", ".join(x.get("name", "") for x in info.get("licenses", []) if isinstance(x, dict)) or "not in metadata"
        listing = dest / "kaggle_listing.csv"
        updated = (pd.read_csv(listing).iloc[0].get("lastUpdated", "") if listing.is_file() else "") or "unknown"
        dataset_id = info.get("datasetId") or info.get("id_no") or info.get("id") or "unknown"
        lines += [f"## {d['name']}", "", f"- URL: {d['url']}", f"- Kaggle reference: `{d['ref']}`",
                  f"- Licence (source page): {d['licence']}", f"- Licence (Kaggle API metadata): {lic}",
                  f"- Source declared by the uploader: {info.get('userSpecifiedSources') or 'not stated'}",
                  f"- Version: Kaggle dataset id {dataset_id}, last updated {updated} (Kaggle exposes no version number)",
                  f"- Download date: {today}", f"- Caveat: {d['caveat']}", f"- Files: {len(files)}", "",
                  "| File | Bytes | SHA-256 |", "|---|---|---|"]
        lines += [f"| `{p.relative_to(dest).as_posix()}` | {p.stat().st_size} | `{sha256_file(p)}` |" for p in files]
        lines.append("")
    out = public_dir / "SOURCE.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out


# ---------------------------------------------------------------------------------------------- prepare


def _postings_csv(public_dir: Path) -> Path:
    found = sorted((public_dir / "raw" / "postings").rglob("fake_job_postings.csv"))
    if not found:
        raise DataMissingError("fake_job_postings.csv not found under raw/postings: run the download first")
    return found[0]


def _pdf_root(public_dir: Path) -> Path:
    for cand in sorted((public_dir / "raw" / "resumes").rglob("INFORMATION-TECHNOLOGY")):
        if cand.is_dir() and any(cand.glob("*.pdf")):
            return cand.parent
    raise DataMissingError("resume PDFs (<CATEGORY>/<ID>.pdf) not found under raw/resumes: run the download first")


def prepare(public_dir: Path = PUBLIC_DIR, cfg: AppConfig | None = None) -> Path:
    from recruitbot.nlp import get_nlp
    from recruitbot.stage2_matcher.units import MatchValidationError, jd_clauses

    cfg = cfg or load_config()
    sel = public_dir / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    pdf_root = _pdf_root(public_dir)
    resumes = resume_eligibility(pdf_root, cfg, sel / "resume_eligibility.csv")

    postings = pd.read_csv(_postings_csv(public_dir))
    cands, log = jd_candidates(postings)
    nlp = get_nlp(cfg)
    k_cache: dict[int, int] = {}

    def n_clauses(text: str) -> int:
        key = hash(text)
        if key not in k_cache:
            try:
                k_cache[key] = len(jd_clauses(text, nlp, cfg))
            except MatchValidationError:  # K = 0: the posting is not eligible
                k_cache[key] = 0
        return k_cache[key]

    chosen, notes = select_jds(cands, n_clauses)
    log.to_csv(sel / "posting_log.csv", index=False)
    pd.DataFrame(notes).to_csv(sel / "jd_selection_counts.csv", index=False)
    jds = [(f"emscad_{c.job_id}", c.category) for c in chosen]
    pd.DataFrame([{"jd_id": f"emscad_{c.job_id}", "job_id": c.job_id, "category": c.category, "title": c.title,
                   "n_clauses": n_clauses(c.text)} for c in chosen]).to_csv(sel / "selected_jds.csv", index=False)

    judg = build_pools(jds, resumes)
    fair = fairness_sample(resumes)
    paths = dict(zip(resumes["res_id"].astype(str), resumes["path"], strict=True))
    texts = {f"emscad_{c.job_id}": c.text for c in chosen}

    # matching/ (spec 15.2 layout)
    m = public_dir / "matching"
    _reset(m)
    for jd_id, text in texts.items():
        _write(m / "jds" / f"{jd_id}.txt", text)
    for rid in sorted(set(judg["res_id"])):
        _copy(pdf_root / paths[rid], m / "resumes" / f"{rid}.pdf")
    judg[["rater_id", "jd_id", "res_id", "grade"]].to_csv(m / "judgments.csv", index=False, lineterminator="\n")
    judg.to_csv(sel / "pools_with_categories.csv", index=False, lineterminator="\n")
    _write(m / "jd_selection.md", jd_selection_text(notes))

    # fairness/ (addendum 12.1 layout)
    f = public_dir / "fairness"
    _reset(f)
    for rid, _cat in fair:
        _copy(pdf_root / paths[rid], f / "resumes" / f"{rid}.pdf")
    for jd_id, text in texts.items():
        _write(f / "jds" / f"{jd_id}.txt", text)
    pd.DataFrame([{"res_id": rid, "fairness_consent": "not applicable (public dataset)", "source": "public"}
                  for rid, _ in fair]).to_csv(f / "consent.csv", index=False, lineterminator="\n")
    pd.DataFrame([{"res_id": rid, "jd_id": jd_id} for rid, cat in fair for jd_id, jcat in jds if jcat == cat]
                 ).to_csv(f / "pairs.csv", index=False, lineterminator="\n")
    shutil.copyfile(REPO_ROOT / "data" / "eval" / "fairness" / "variants.yaml", f / "variants.yaml")
    _write(f / "settings.yaml", yaml.safe_dump({"interview_stage": {
        "run": False, "reason": "its follow-up decisions need logged answers from interview participants "
                                "(analysis plan §5)"}}, sort_keys=False))

    # latency/ (plan §5): every pool pair for stages 1-3; one pair per JD for the LLM stages
    lat = public_dir / "latency"
    _reset(lat)
    first_same = judg[judg["grade"] == 1].groupby("jd_id", sort=True).head(1)
    pairs = judg[["jd_id", "res_id"]].assign(llm_stages=False)
    pairs.loc[pairs.set_index(["jd_id", "res_id"]).index.isin(first_same.set_index(["jd_id", "res_id"]).index),
              "llm_stages"] = True
    pairs.to_csv(lat / "pairs.csv", index=False, lineterminator="\n")

    _write(public_dir / "NOT_RUN.yaml", yaml.safe_dump(NOT_RUN, sort_keys=True, width=1000))
    summary = {"resumes_total": int(len(resumes)), "resumes_eligible": int(resumes["eligible"].sum()),
               "ineligible_by_reason": resumes.loc[~resumes["eligible"], "reason"].value_counts().to_dict(),
               "jds_selected": len(chosen), "jd_counts": notes, "pool_rows": int(len(judg)),
               "unique_pool_resumes": int(judg["res_id"].nunique()), "fairness_resumes": len(fair),
               "fairness_pairs": int(sum(1 for _, c in fair for _, jc in jds if jc == c)), "seed": SEED,
               "prepared_at": datetime.now(UTC).isoformat()}
    _write(sel / "summary.json", json.dumps(summary, indent=1, default=str))
    return public_dir


def jd_selection_text(notes: Iterable[dict]) -> str:
    rows = "\n".join(f"| {n['category']} | {n['candidates']} | {n['eligible_K>=3']} | {n['selected']} | {n['shortfall']} |"
                     for n in notes)
    return ("# JD selection (generated by `python -m eval.public_data prepare`)\n\n"
            "Source: EMSCAD (Kaggle mirror `shivamb/real-or-fake-fake-jobposting-prediction`), non-fraudulent postings "
            "only. Procedure fixed in `docs/ANALYSIS_PLAN_P14.md` §3 before selection: title keyword table, ambiguous "
            "titles excluded, K >= 3 matcher clauses, per category sorted by job_id, shuffled with random.Random(12345), "
            "first 5 taken. Time window: postings 2012-2014 (dataset). Selected by code, not by a person.\n\n"
            "| Category | Candidates | Eligible (K >= 3) | Selected | Shortfall |\n|---|---|---|---|---|\n" + rows + "\n")


def _reset(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "source", "prepare"])
    ap.add_argument("--public-dir", type=Path, default=PUBLIC_DIR)
    a = ap.parse_args(argv)
    try:
        if a.command == "download":
            out = download(a.public_dir)
        elif a.command == "source":
            out = write_source(a.public_dir)
        else:
            out = prepare(a.public_dir)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

