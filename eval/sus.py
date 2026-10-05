"""System Usability Scale (spec 15.8): odd items contribute (score − 1), even items (5 − score); sum × 2.5.
Reports the mean, SD, median and bootstrap 95% CI, overall and per condition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from recruitbot.study import sus_score

from .common import DataMissingError, cli, read_csv, require_dir, start_run
from .stats import sus_summary

ITEMS = [f"item_{i}" for i in range(1, 11)]


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("sus", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "sus", "SUS responses")
    df = read_csv(root / "responses.csv", "SUS responses", ["participant_id", "condition", *ITEMS])
    run.track(root / "responses.csv")
    try:
        df["sus_score"] = [sus_score([int(v) for v in row]) for row in df[ITEMS].itertuples(index=False)]
    except ValueError as exc:
        raise DataMissingError(f"sus/responses.csv: {exc}") from exc
    rp = run.cfg.reproducibility
    rows = [{"group": "all", **sus_summary(df["sus_score"], rp.bootstrap_resamples, rp.global_seed)}]
    for cond, sub in df.groupby("condition"):
        rows.append({"group": str(cond), **sus_summary(sub["sus_score"], rp.bootstrap_resamples, rp.global_seed)})
    run.write_csv("sus_scores.csv", df[["participant_id", "condition", "sus_score"]])
    run.write_csv("sus_summary.csv", pd.DataFrame(rows))
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "SUS scoring and summary (spec 15.8)")
