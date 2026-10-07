"""Random-ranking baseline and paired comparisons for an existing matching run (Phase P14b).

``matching_eval`` writes these two tables itself since P14b; this script computes the same tables (same functions) for
a run whose matching_eval finished before they existed, from its saved per-JD values and the run's judgments.
"""

from __future__ import annotations

from pathlib import Path

from .common import DataMissingError, cli, read_csv, read_results_csv, require_dir, start_run
from .matching_eval import paired_vs_baselines, random_baseline


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    if run_id is None:
        raise DataMissingError("matching_addons needs --run-id of a run in which matching_eval already ran")
    run = start_run("matching_addons", data_dir, results_dir, run_id, config)
    wide_path = Path(results_dir) / run.run_id / "matching_eval" / "per_jd_wide.csv"
    if not wide_path.is_file():
        raise DataMissingError(f"{wide_path} not found: run matching_eval with the same --run-id first")
    wide = read_results_csv(run.track(wide_path))
    root = require_dir(Path(data_dir) / "matching", "matching evaluation data")
    judg = read_csv(run.track(root / "judgments.csv"), "relevance judgments", ["rater_id", "jd_id", "res_id", "grade"])
    judg = judg.assign(jd_id=judg["jd_id"].astype(str), res_id=judg["res_id"].astype(str))
    rp = run.cfg.reproducibility
    run.write_csv("random_baseline.csv", random_baseline(judg, 1000, rp.global_seed))
    run.write_csv("paired_vs_baselines.csv", paired_vs_baselines(wide, rp.bootstrap_resamples, rp.global_seed))
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Random baseline and paired comparisons for an existing matching run (Phase P14b)")
