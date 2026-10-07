"""`make reproduce` (spec 15.9): reruns every evaluation end to end from data/eval/ under ONE run_id and regenerates
all results, figures and LaTeX tables. Stops with a clear error at the first analysis whose real data is missing,
except for steps that the data folder's NOT_RUN.yaml lists with a reason (Phase P14): those are recorded as "not run"."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import (
    ablations,
    ats_eval,
    fairness_audit,
    fairness_explain,
    figures,
    interview_eval,
    latency_eval,
    llm_reliability,
    make_paper_tables,
    matching_eval,
    ner_eval,
    participant_flow,
    power_planning,
    score_distributions,
    sensitivity,
    stats,
    sus,
)
from .common import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, NOT_RUN_FILE, DataMissingError, start_run
from .common import load_not_run as common_load_not_run
from .manifest import new_run_id
from .stats import HypothesesNotFrozenError

PIPELINE = [("power_planning", power_planning.main), ("ner_eval", ner_eval.main), ("matching_eval", matching_eval.main), ("score_distributions", score_distributions.main), ("ats_eval", ats_eval.main),
            ("interview_eval", interview_eval.main), ("llm_reliability", llm_reliability.main),
            ("ablations", ablations.main), ("sensitivity", sensitivity.main),
            ("fairness_audit", fairness_audit.main), ("fairness_explain", fairness_explain.main), ("latency_eval", latency_eval.main), ("participant_flow", participant_flow.main), ("sus", sus.main),
            ("stats", stats.main), ("figures", figures.main), ("make_paper_tables", make_paper_tables.main)]


def load_not_run(data_dir: Path) -> dict[str, str]:
    """Phase P14: see ``common.load_not_run``; validated here against the pipeline step names."""
    return common_load_not_run(data_dir, {n for n, _ in PIPELINE})


def record_not_run(name: str, reason: str, data_dir: Path, results_dir: Path, run_id: str, config: Path | None) -> None:
    run = start_run(name, data_dir, results_dir, run_id, config)
    run.track(Path(data_dir) / NOT_RUN_FILE)
    run.write_json("not_run.json", {"status": "not run", "reason": reason})
    run.extra.update({"status": "not run", "reason": reason})
    run.finish()


def run_all(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
            allow_cloud_eval: bool = False, exploratory: bool = False) -> str:
    run_id = run_id or new_run_id()
    not_run = load_not_run(data_dir)
    for name, fn in PIPELINE:
        if name in not_run:
            shown = not_run[name] if not_run[name].lower().startswith("not run") else f"not run: {not_run[name]}"
            print(f"[reproduce] {name}: {shown}", flush=True)
            record_not_run(name, not_run[name], data_dir, results_dir, run_id, config)
            continue
        print(f"[reproduce] {name} (run_id={run_id})", flush=True)
        kwargs = ({"allow_cloud_eval": allow_cloud_eval} if name == "llm_reliability"
                  else {"exploratory": exploratory} if name == "stats" else {})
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
    ap.add_argument("--exploratory", action="store_true",
                    help="run the hypothesis tests although config/hypotheses.yaml is not frozen (outputs labelled)")
    a = ap.parse_args()
    try:
        run_all(a.data_dir, a.results_dir, a.run_id, a.config, a.allow_cloud_eval, a.exploratory)
    except (DataMissingError, HypothesesNotFrozenError) as exc:
        print(exc.code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
