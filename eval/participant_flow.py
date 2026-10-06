"""Participant flow (addendum 12.2): counts per stage and arm, dropout reasons, and a CONSORT-style flow diagram.

Inputs: ``flow.csv`` (participant_id, study, stage, status, date, reason) written with ``study_tools log-flow``;
optional ``assignments.csv`` (participant_id, condition) for the arm; optional ``screening_log.csv`` (anonymous
records of ineligible screenings written by the app)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .common import DataMissingError, Run, cli, read_csv, start_run  # noqa: E402
from .figures import save  # noqa: E402

STAGES = ["screened", "eligible", "consented", "randomised", "visit_1", "visit_2", "visit_3", "visit_4", "analysed"]
STATUSES = ["done", "dropped", "withdrawn", "excluded"]
STUDIES = ["interview", "resume"]
FLOW_COLUMNS = ["participant_id", "study", "stage", "status", "date", "reason"]


def validate_flow(df: pd.DataFrame, source: str) -> pd.DataFrame:
    bad_stage = sorted(set(df["stage"]) - set(STAGES))
    bad_status = sorted(set(df["status"]) - set(STATUSES))
    bad_study = sorted(set(df["study"]) - set(STUDIES))
    for name, bad, allowed in (("stage", bad_stage, STAGES), ("status", bad_status, STATUSES),
                               ("study", bad_study, STUDIES)):
        if bad:
            raise DataMissingError(f"{source}: unknown {name} value(s) {bad}; allowed: {allowed}")
    return df


def counts(flow: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (study, arm), g in flow.groupby(["study", "arm"]):
        for stage in STAGES:
            s = g[g["stage"] == stage]
            if s.empty:
                continue
            row = {"study": study, "arm": arm, "stage": stage}
            for status in STATUSES:
                row[status] = int(s.loc[s["status"] == status, "participant_id"].nunique())
            rows.append(row)
    return pd.DataFrame(rows)


def dropout_reasons(flow: pd.DataFrame) -> pd.DataFrame:
    lost = flow[flow["status"] != "done"].copy()
    lost["reason"] = lost["reason"].fillna("(no reason recorded)").replace("", "(no reason recorded)")
    return (lost.groupby(["study", "arm", "stage", "status", "reason"])["participant_id"].nunique()
            .rename("n").reset_index())


def diagram(run: Run, table: pd.DataFrame, reasons: pd.DataFrame, study: str, ineligible: int) -> list[Path]:
    sub = table[table["study"] == study]
    shared = ["screened", "eligible", "consented", "randomised"]
    per_arm = ["visit_1", "visit_2", "visit_3", "visit_4", "analysed"]
    # only arms that reach a post-randomisation stage get a column (people excluded earlier have no arm)
    arms = [a for a in dict.fromkeys(sub["arm"]) if sub[(sub["arm"] == a) & sub["stage"].isin(per_arm)].shape[0]]
    fig, ax = plt.subplots(figsize=(3.2 + 3.2 * max(1, len(arms)), 9))
    ax.axis("off")
    study_reasons = reasons[reasons["study"] == study]

    def box(x, y, text, w=2.8, h=0.62):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04", fc="white", ec="black"))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.5, wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1 + 0.33), xytext=(x0, y0 - 0.33), arrowprops={"arrowstyle": "->", "lw": 0.8})

    def lost_text(rows: pd.DataFrame) -> str:
        return "; ".join(f"{r.reason} ({r.n})" for r in rows.itertuples())[:60]

    width = 3.2 * max(1, len(arms))
    cx, y = width / 2, 10.0
    total = sub.groupby("stage")[["done", "dropped", "withdrawn", "excluded"]].sum()
    prev = None
    for stage in shared:
        if stage not in total.index:
            continue
        n = int(total.loc[stage, "done"])
        extra = f"\n(+{ineligible} ineligible, anonymous)" if stage == "screened" and ineligible else ""
        lost = int(total.loc[stage, ["dropped", "withdrawn", "excluded"]].sum())
        why = lost_text(study_reasons[study_reasons["stage"] == stage])
        box(cx, y, f"{stage}: n = {n}{extra}" + (f"\nnot continuing {lost}: {why}" if lost else ""))
        if prev is not None:
            arrow(cx, prev, cx, y)
        prev = y
        y -= 1.0
    for i, arm in enumerate(arms):
        x = 1.6 + i * 3.2
        yy = y
        a = sub[sub["arm"] == arm].set_index("stage")
        box(x, yy, f"arm: {arm}")
        if prev is not None:
            arrow(cx, prev, x, yy)
        last = yy
        yy -= 1.0
        for stage in per_arm:
            if stage not in a.index:
                continue
            lost = int(a.loc[stage, ["dropped", "withdrawn", "excluded"]].sum())
            why = lost_text(study_reasons[(study_reasons["arm"] == arm) & (study_reasons["stage"] == stage)])
            box(x, yy, f"{stage}: n = {int(a.loc[stage, 'done'])}" + (f"\nlost {lost}: {why}" if lost else ""))
            arrow(x, last, x, yy)
            last = yy
            yy -= 1.0
    ax.set_xlim(0, width)
    ax.set_ylim(y - 6, 10.6)
    ax.set_title(f"Participant flow — {study} study", fontsize=10)
    return save(fig, run, f"consort_{study}")


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("participant_flow", data_dir, results_dir, run_id, config)
    flow_path = Path(data_dir) / "flow.csv"
    flow = validate_flow(read_csv(flow_path, "participant flow", FLOW_COLUMNS), str(flow_path))
    run.track(flow_path)
    flow["participant_id"] = flow["participant_id"].astype(str)
    assign_path = Path(data_dir) / "assignments.csv"
    if assign_path.is_file():
        arms = read_csv(assign_path, "assignments", ["participant_id", "condition"])
        run.track(assign_path)
        flow = flow.merge(arms.assign(participant_id=arms["participant_id"].astype(str))
                          .rename(columns={"condition": "arm"})[["participant_id", "arm"]], on="participant_id", how="left")
        flow["arm"] = flow["arm"].fillna("unassigned")
    else:
        run.warn("assignments.csv not found: arms are reported as 'unassigned'")
        flow["arm"] = "unassigned"
    screen_path = Path(data_dir) / "screening_log.csv"
    ineligible = {}
    if screen_path.is_file():
        log = pd.read_csv(run.track(screen_path))
        ineligible = log.groupby("study").size().to_dict()
    table, reasons = counts(flow), dropout_reasons(flow)
    run.write_csv("counts_per_stage_and_arm.csv", table)
    run.write_csv("dropout_reasons.csv", reasons)
    run.write_json("ineligible_screenings.json", ineligible)
    figs = []
    for study in dict.fromkeys(flow["study"]):
        figs += [p.name for p in diagram(run, table, reasons, study, int(ineligible.get(study, 0)))]
    run.extra["figures"] = figs
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Participant flow and CONSORT diagram (addendum 12.2)")
