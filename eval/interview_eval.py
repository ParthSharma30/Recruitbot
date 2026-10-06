"""Interview study (spec 15.4).

Inputs: session folders (session.json with participant_id, condition, session_index) and blinded human ratings.
Outputs: every dimension, SCS (all answers and behavioral answers separately) and BERTScore by session and group;
per-participant trajectories; between-group comparison of gains (first -> final session); formula-vs-human
agreement (Spearman ρ, ICC(2,1), quadratic-weighted κ after rounding); inter-rater ICC.
BERTScore is reported as "semantic similarity to the reference answer", not as independent quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import cohen_kappa_score

from .common import DataMissingError, Run, cli, read_csv, require_dir, start_run
from .stats import between_compare, icc

DIMS = ["D_str", "D_rel", "D_spc", "D_con", "D_comp"]
HUMAN_TO_FORMULA = {"structure": "D_str", "relevance": "D_rel", "specificity": "D_spc", "confidence": "D_con",
                    "overall": "D_comp"}
BERTSCORE_WORDING = "BERTScore F1 is semantic similarity to the reference answer, not an independent quality measure."


def load_sessions(run: Run, root: Path) -> list[dict]:
    sess_dir = require_dir(root / "sessions", "interview study session folders")
    out = []
    for d in sorted(p for p in sess_dir.iterdir() if p.is_dir()):
        f = d / "session.json"
        if not f.is_file():
            raise DataMissingError(f"{d} has no session.json")
        rec = json.loads(run.track(f).read_text(encoding="utf-8"))
        for field in ("participant_id", "condition", "session_index"):
            if rec.get(field) in (None, ""):
                raise DataMissingError(f"{f}: '{field}' is missing (create sessions in study mode)")
        if rec["condition"] not in ("treatment", "control"):
            raise DataMissingError(f"{f}: condition must be treatment or control")
        calls = d / "llm_calls.jsonl"
        if calls.is_file():
            run.track(calls)
        rec["_dir"] = str(d)
        out.append(rec)
    if not out:
        raise DataMissingError(f"no session folders in {sess_dir}")
    return out


def answers_table(sessions: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in sessions:
        turns = {t["answer_id"]: t for t in (rec.get("interview") or {}).get("turns", [])}
        for f in rec.get("feedback", []):
            t = turns.get(f["answer_id"], {})
            rows.append({
                "session_id": rec["session_id"], "participant_id": str(rec["participant_id"]),
                "condition": rec["condition"], "session_index": int(rec["session_index"]),
                "answer_id": f"{rec['session_id']}:{f['answer_id']}", "pool": f["pool"],
                **{d: f[d] for d in DIMS}, "SCS": f["SCS"], "star_extraction_valid": f["star_extraction_valid"],
                "bertscore_f1": f["bertscore_f1"], "answer_empty": f["answer_empty"],
                "followup_triggered": t.get("followup_triggered"), "answer_wsgs_max": t.get("answer_wsgs_max")})
    df = pd.DataFrame(rows)
    if df.empty:
        raise DataMissingError("the interview sessions contain no scored answers")
    return df


def session_group_means(ans: pd.DataFrame) -> pd.DataFrame:
    valid = ans[~ans["answer_empty"]]
    g = valid.groupby(["condition", "session_index"])
    out = g[DIMS + ["bertscore_f1"]].mean()
    out["SCS_all"] = g["SCS"].mean()
    out["SCS_behavioral"] = valid[valid["pool"] == "behavioral"].groupby(["condition", "session_index"])["SCS"].mean()
    out["n_answers"] = g.size()
    return out.reset_index()


def trajectories(ans: pd.DataFrame) -> pd.DataFrame:
    valid = ans[~ans["answer_empty"]]
    t = valid.groupby(["participant_id", "condition", "session_index"])[DIMS + ["bertscore_f1"]].mean()
    t["SCS_behavioral"] = valid[valid["pool"] == "behavioral"].groupby(
        ["participant_id", "condition", "session_index"])["SCS"].mean()
    return t.reset_index()


def participant_gains(traj: pd.DataFrame, human_by_ps: pd.Series | None) -> pd.DataFrame:
    rows = []
    for (pid, cond), sub in traj.groupby(["participant_id", "condition"]):
        sub = sub.sort_values("session_index")
        if len(sub) < 2:
            continue
        first, last = sub.iloc[0], sub.iloc[-1]
        row = {"participant_id": pid, "condition": cond, "first_session": int(first["session_index"]),
               "final_session": int(last["session_index"]),
               "gain_D_comp": last["D_comp"] - first["D_comp"],
               "gain_SCS_behavioral": last["SCS_behavioral"] - first["SCS_behavioral"]}
        if human_by_ps is not None:
            row["gain_human_overall"] = (human_by_ps.get((pid, int(last["session_index"])), np.nan)
                                         - human_by_ps.get((pid, int(first["session_index"])), np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


BASELINE_SESSION, FINAL_SESSION = 1, 4


def primary_outcomes(ans: pd.DataFrame, traj: pd.DataFrame, human_by_ps: pd.Series) -> pd.DataFrame:
    """ANCOVA inputs (addendum 12.3): baseline = session 1, final = session 4, per participant. The primary outcome
    is the human-rated overall score; D_comp (formula) is secondary. Participants without session 1 or 4 get NaN
    and drop out of the ANCOVA (never imputed)."""
    rows = []
    for (pid, cond), g in traj.groupby(["participant_id", "condition"]):
        by_s = g.set_index("session_index")
        rows.append({
            "participant_id": pid, "condition": cond,
            "baseline_human_overall": human_by_ps.get((pid, BASELINE_SESSION), np.nan),
            "final_human_overall": human_by_ps.get((pid, FINAL_SESSION), np.nan),
            "baseline_D_comp": by_s["D_comp"].get(BASELINE_SESSION, np.nan),
            "final_D_comp": by_s["D_comp"].get(FINAL_SESSION, np.nan)})
    return pd.DataFrame(rows)


def formula_vs_human(ans: pd.DataFrame, human_mean: pd.DataFrame) -> pd.DataFrame:
    merged = ans.merge(human_mean, on="answer_id")
    rows = []
    for human_col, dim in HUMAN_TO_FORMULA.items():
        sub = merged[[dim, human_col, "answer_id"]].dropna()
        if len(sub) < 3:
            rows.append({"dimension": dim, "human": human_col, "n": len(sub)})
            continue
        long = pd.concat([sub.assign(rater="formula", score=sub[dim]), sub.assign(rater="human_mean", score=sub[human_col])])
        f_round = np.clip(np.rint(sub[dim]), 1, 10).astype(int)
        h_round = np.clip(np.rint(sub[human_col]), 1, 10).astype(int)
        rows.append({"dimension": dim, "human": human_col, "n": len(sub),
                     "spearman": float(st.spearmanr(sub[dim], sub[human_col]).statistic),
                     "icc2_1": icc(long, "answer_id", "rater", "score", "2,1")[0],
                     "quadratic_weighted_kappa": float(cohen_kappa_score(f_round, h_round, weights="quadratic",
                                                                         labels=list(range(1, 11))))})
    return pd.DataFrame(rows)


def inter_rater(human: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in HUMAN_TO_FORMULA:
        rows.append({"dimension": col, "icc2_1": icc(human, "answer_id", "rater_id", col, "2,1")[0],
                     "icc2_k": icc(human, "answer_id", "rater_id", col, "2,k")[0],
                     "n_raters": int(human["rater_id"].nunique())})
    return pd.DataFrame(rows)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("interview_eval", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "interview_study", "interview study data")
    sessions = load_sessions(run, root)
    human = read_csv(root / "human_ratings.csv", "human ratings", ["rater_id", "answer_id", *HUMAN_TO_FORMULA])
    run.track(root / "human_ratings.csv")
    for col in HUMAN_TO_FORMULA:
        if not human[col].between(1, 10).all():
            raise DataMissingError(f"human_ratings.csv: {col} must be within 1–10")
    ans = answers_table(sessions)
    unknown = sorted(set(human["answer_id"]) - set(ans["answer_id"]))
    if unknown:
        raise DataMissingError(f"human ratings reference unknown answer_ids: {unknown[:5]}")
    human_mean = human.groupby("answer_id")[list(HUMAN_TO_FORMULA)].mean().reset_index()

    traj = trajectories(ans)
    hm = ans[["answer_id", "participant_id", "session_index"]].merge(human_mean, on="answer_id")
    human_by_ps = hm.groupby(["participant_id", "session_index"])["overall"].mean()
    gains = participant_gains(traj, human_by_ps)
    run.write_csv("answers.csv", ans)
    run.write_csv("session_group_means.csv", session_group_means(ans))
    run.write_csv("trajectories.csv", traj)
    run.write_csv("participant_gains.csv", gains)
    run.write_csv("participant_primary.csv", primary_outcomes(ans, traj, human_by_ps))
    pairs = ans[["answer_id", "pool", "D_comp"]].merge(human_mean[["answer_id", "overall"]], on="answer_id")
    run.write_csv("formula_human_pairs.csv", pairs.rename(columns={"overall": "human_overall"}))

    rp = run.cfg.reproducibility
    tests = []
    for col in [c for c in gains.columns if c.startswith("gain_")]:
        x = gains.loc[gains["condition"] == "treatment", col].dropna()
        y = gains.loc[gains["condition"] == "control", col].dropna()
        if len(x) >= 3 and len(y) >= 3:
            tests.append({"gain": col, **between_compare(x, y, rp.bootstrap_resamples, rp.global_seed)})
        else:
            run.warn(f"between-group test for {col} not run: fewer than 3 participants per group")
    run.write_csv("gain_tests.csv", pd.DataFrame(tests))
    run.write_csv("formula_vs_human.csv", formula_vs_human(ans, human_mean))
    run.write_csv("inter_rater_icc.csv", inter_rater(human))
    run.write_text("README.md", f"<!-- {run.provenance()} -->\n# Interview study\n\n{BERTSCORE_WORDING}\n"
                                "SCS is reported for all answers and separately for behavioral answers. Answers whose "
                                "STAR extraction failed have no SCS/D_str/D_comp and are excluded from those means.\n")
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Interview study analysis (spec 15.4)")
