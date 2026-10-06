"""`make reproduce` (spec 15.9): reruns every evaluation end to end from data/eval/ under ONE run_id and regenerates
all results, figures and LaTeX tables. Stops with a clear error at the first analysis whose real data is missing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import (
    ablations,
    ats_eval,
    fairness_audit,
    figures,
    interview_eval,
    llm_reliability,
    make_paper_tables,
    matching_eval,
    ner_eval,
    participant_flow,
    sensitivity,
    stats,
    sus,
)
from .common import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, DataMissingError
from .manifest import new_run_id

PIPELINE = [("ner_eval", ner_eval.main), ("matching_eval", matching_eval.main), ("ats_eval", ats_eval.main),
            ("interview_eval", interview_eval.main), ("llm_reliability", llm_reliability.main),
            ("ablations", ablations.main), ("sensitivity", sensitivity.main),
            ("fairness_audit", fairness_audit.main), ("participant_flow", participant_flow.main), ("sus", sus.main),
            ("stats", stats.main), ("figures", figures.main), ("make_paper_tables", make_paper_tables.main)]


def run_all(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
            allow_cloud_eval: bool = False) -> str:
    run_id = run_id or new_run_id()
    for name, fn in PIPELINE:
        print(f"[reproduce] {name} (run_id={run_id})", flush=True)
        kwargs = {"allow_cloud_eval": allow_cloud_eval} if name == "llm_reliability" else {}
        fn(data_dir=data_dir, results_dir=results_dir, run_id=run_id, config=config, **kwargs)
    print(f"[reproduce] complete: {results_dir / run_id}")
    return run_id


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--allow-cloud-eval", action="store_true")
    a = ap.parse_args()
    try:
        run_all(a.data_dir, a.results_dir, a.run_id, a.config, a.allow_cloud_eval)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
