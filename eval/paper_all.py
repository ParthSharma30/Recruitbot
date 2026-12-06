"""One command for every table and figure of the paper (`make paper`), from the downloaded public data.

Order: P14 (prepare + reproduce, or reuse --p14-run) -> P15 benchmark (prepare + reproduce) -> unique-resume pools
(if feasible) -> extended fairness audit -> P15 statistics -> IDs export, method docs, release report ->
RESULTS_FOR_PAPER.md. Requires `python -m eval.public_data download` once (Kaggle token).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recruitbot.config import REPO_ROOT

from . import (
    fairness_p15,
    matching_eval,
    p15_docs,
    p15_stats,
    public_data,
    public_p15,
    release_check,
    reproduce,
)
from . import results_for_paper as rfp
from .common import DEFAULT_RESULTS_DIR, DataMissingError


def run(p14_run: str | None, results_dir: Path, gitleaks: Path | None) -> dict[str, str | None]:
    pub, p15d, p15u = public_data.PUBLIC_DIR, public_p15.P15_DIR, public_p15.P15_UNIQUE_DIR
    if p14_run is None:
        public_data.prepare(pub)
        p14_run = reproduce.run_all(pub, results_dir)
    public_p15.prepare_p15(pub, p15d, p15u)
    p15_run = reproduce.run_all(p15d, results_dir)
    unique_run = None
    if (p15u / "matching" / "judgments.csv").is_file():
        unique_run = f"{p15_run}-unique"
        matching_eval.main(p15u, results_dir, unique_run)
    fairness_p15.main(pub, results_dir, p15_run)
    p15_stats.main(p15d, results_dir, p15_run, p14_run, unique_run)
    release_check.export_ids()
    p15_docs.OUT.write_text(p15_docs.build(p14_run, p15_run, results_dir), encoding="utf-8", newline="\n")
    release_check.REPORT.write_text(release_check.report(gitleaks), encoding="utf-8", newline="\n")
    text = rfp.build(p14_run, results_dir, pub, p15_run, unique_run, p15d)
    (REPO_ROOT / "RESULTS_FOR_PAPER.md").write_text(text, encoding="utf-8", newline="\n")
    return {"p14_run": p14_run, "p15_run": p15_run, "p15_unique_run": unique_run}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p14-run", default=None, help="reuse an existing P14 run instead of recomputing it")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--gitleaks", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        ids = run(a.p14_run, a.results_dir, a.gitleaks)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    print(f"done: {ids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

