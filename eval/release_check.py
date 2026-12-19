"""Phase P15 Step 6: is the repository ready for a public link? Nothing is published.

  python -m eval.release_check [--gitleaks PATH] [--export-ids]

--export-ids writes the selected posting and resume IDs (IDs only: no text, no categories, no grades) to
eval/selections/. The report goes to docs/PUBLIC_RELEASE_REPORT.md.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from recruitbot.config import REPO_ROOT

SEL = REPO_ROOT / "eval" / "selections"
REPORT = REPO_ROOT / "docs" / "PUBLIC_RELEASE_REPORT.md"
ALLOWED_DATA = {"data/eval/README.md", "data/eval/fairness/variants.yaml", "data/sessions/.gitkeep", "results/.gitkeep"}
DATA_EXT = (".pdf", ".docx", ".doc", ".csv", ".jsonl", ".xlsx", ".parquet", ".zip")


def export_ids(root: Path = REPO_ROOT) -> list[Path]:
    """IDs only, from the prepared (git-ignored) public data folders."""
    SEL.mkdir(parents=True, exist_ok=True)
    out = []
    pub, p15, p15u = (root / "data" / "eval" / d for d in ("public", "public_p15", "public_p15_unique"))
    specs = [(pub / "selection" / "selected_jds.csv", ["jd_id", "job_id"], "p14_postings.csv"),
             (pub / "matching" / "judgments.csv", ["jd_id", "res_id"], "p14_pools.csv"),
             (pub / "fairness" / "pairs.csv", ["res_id", "jd_id"], "p14_fairness_pairs.csv"),
             (p15 / "selection" / "selected_jds.csv", ["jd_id", "job_id"], "p15_postings.csv"),
             (p15 / "matching" / "judgments.csv", ["jd_id", "res_id"], "p15_pools.csv"),
             (p15u / "matching" / "judgments.csv", ["jd_id", "res_id"], "p15_unique_pools.csv")]
    for src, cols, name in specs:
        if src.is_file():
            df = pd.read_csv(src, dtype=str)[cols]
            df.to_csv(SEL / name, index=False, lineterminator="\n")
            out.append(SEL / name)
    return out


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def history_files() -> list[str]:
    return sorted({ln.strip() for ln in _git("log", "--all", "--name-only", "--pretty=format:").splitlines()
                   if ln.strip()})


def flag_data_files(paths: list[str]) -> list[str]:
    flagged = []
    for p in paths:
        if p in ALLOWED_DATA or p.startswith("backend/tests/fixtures/") or p.startswith("eval/selections/"):
            continue
        low = p.lower()
        if (low.startswith(("data/eval/", "data/sessions/", "results/")) or re.search(r"(^|/)\.env$", low)
                or (low.endswith(DATA_EXT) and not low.startswith(("data/lexicons/", "frontend/"))
                    and "lock" not in low)):
            flagged.append(p)
    return flagged


def run_gitleaks(binary: Path | None) -> dict:
    if binary is None or not Path(binary).is_file():
        return {"status": "not run: gitleaks binary not available (pass --gitleaks PATH)"}
    res = subprocess.run([str(binary), "detect", "--source", str(REPO_ROOT), "--log-opts=--all", "--redact",
                          "--no-banner", "--exit-code", "3"], capture_output=True, text=True)
    text = (res.stdout + res.stderr)
    commits = re.search(r"(\d+) commits scanned", text)
    return {"status": "no leaks found" if res.returncode == 0 else f"LEAKS FOUND (exit {res.returncode})",
            "commits_scanned": int(commits.group(1)) if commits else None}


def checks(root: Path = REPO_ROOT) -> list[dict]:
    def has(rel: str, pattern: str | None = None) -> bool:
        p = root / rel
        return p.is_file() and (pattern is None or re.search(pattern, p.read_text(encoding="utf-8")) is not None)

    sel_files = sorted(p.name for p in (root / "eval" / "selections").glob("*.csv")) if (root / "eval" /
                                                                                         "selections").is_dir() else []
    return [
        {"item": "pool-construction scripts", "ok": has("eval/public_data.py", r"def build_pools")
         and has("eval/public_p15.py", r"def unique_pools"), "where": "eval/public_data.py, eval/public_p15.py"},
        {"item": "fixed title-keyword tables", "ok": has("eval/public_data.py", r"TITLE_KEYWORDS")
         and has("eval/public_p15.py", r"P15_TITLE_KEYWORDS"),
         "where": "eval/public_data.py (P14), eval/public_p15.py (P15); also docs/ANALYSIS_PLAN_P14.md / _P15.md"},
        {"item": "selected posting and resume IDs (IDs only)", "ok": len(sel_files) >= 3,
         "where": "eval/selections/: " + (", ".join(sel_files) or "missing")},
        {"item": "baseline configurations", "ok": has("eval/matching_eval.py", r"E5_MODEL")
         and has("eval/matching_eval.py", r"BGE_MODEL") and has("docs/REPRODUCIBILITY.md"),
         "where": "eval/matching_eval.py (TF-IDF, BM25, e5, bge settings), docs/REPRODUCIBILITY.md (revisions)"},
        {"item": "statistics scripts", "ok": has("eval/stats.py") and has("eval/p15_stats.py")
         and has("eval/reliability.py"), "where": "eval/stats.py, eval/p15_stats.py, eval/reliability.py"},
        {"item": "one command for every table and figure", "ok": has("Makefile", r"(?m)^paper:"),
         "where": "make paper (eval/paper_all.py)"},
    ]


# The author decided (2026-12-19) that the commit e-mail address may be public; the history is pushed unchanged.
EMAILS_PUBLIC_APPROVED = True


def report(gitleaks: Path | None) -> str:
    rows = checks()
    hist = history_files()
    flagged = flag_data_files(hist)
    gl = run_gitleaks(gitleaks)
    emails = sorted({e for e in _git("log", "--all", "--format=%ae%n%ce").split() if e})
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    must = []
    if flagged:
        must.append(f"Remove {len(flagged)} data file(s) from the git history (e.g. with git filter-repo): "
                    + ", ".join(f"`{p}`" for p in flagged[:20]))
    if "LEAKS FOUND" in gl["status"]:
        must.append("Remove the secrets gitleaks reports from the history and rotate them.")
    for r in rows:
        if not r["ok"]:
            must.append(f"Add: {r['item']} ({r['where']}).")
    if "REPLACE-WITH-ORG" in cff:
        must.append("Replace the placeholder repository URL in `CITATION.cff` and `docs/PAPER_TEXT_SNIPPETS.md`.")
    if emails and not EMAILS_PUBLIC_APPROVED:
        must.append(f"Decide whether the {len(emails)} author/committer e-mail address(es) recorded in every commit may "
                    "become public (otherwise rewrite them, e.g. git filter-repo --mailmap, or publish a squashed "
                    "history).")
    must.append("Regenerate the Kaggle API token that was shared in a chat (it is not in the repository; gitleaks "
                "checks the history).")
    lines = ["# Public release readiness (Phase P15 Step 6)", "",
             f"Generated by `python -m eval.release_check` on {datetime.now(UTC).date().isoformat()} at commit "
             f"`{_git('rev-parse', '--short', 'HEAD').strip()}`. Nothing was published.", "",
             "## Required contents", "", "| Item | Present | Where |", "|---|---|---|"]
    lines += [f"| {r['item']} | {'yes' if r['ok'] else '**no**'} | {r['where']} |" for r in rows]
    lines += ["", "## History scan", "",
              f"- gitleaks over all commits: {gl['status']}"
              + (f" ({gl['commits_scanned']} commits)" if gl.get("commits_scanned") else ""),
              f"- files ever committed: {len(hist)}; data-like files (study data, results, PDFs/DOCX/CSV outside the "
              f"synthetic test fixtures and lexicons, .env): **{len(flagged)}**"
              + ("" if not flagged else " — " + ", ".join(f"`{p}`" for p in flagged[:20])),
              "- the public datasets (`data/eval/public*`) and `results/` are git-ignored and were never committed"
              if not any(p.startswith(("data/eval/public", "results/")) and p not in ALLOWED_DATA for p in hist)
              else "- **some public-data or results files appear in the history (see above)**", "",
              f"- author/committer e-mail addresses in the history: {len(emails)}"
              + ("; the author approved making them public" if EMAILS_PUBLIC_APPROVED else ""), "",
              "## Must change before a public link", ""] + [f"{i}. {m}" for i, m in enumerate(must, 1)] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gitleaks", type=Path, default=None)
    ap.add_argument("--export-ids", action="store_true")
    ap.add_argument("--out", type=Path, default=REPORT)
    a = ap.parse_args(argv)
    if a.export_ids:
        for p in export_ids():
            print(f"wrote {p}")
    a.out.write_text(report(a.gitleaks), encoding="utf-8", newline="\n")
    print(f"done: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

