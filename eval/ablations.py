"""Ablations (spec 15.5).

1. Matching: unweighted M vs M_weighted (WSGS weights), measured with NDCG and Spearman (from matching_eval).
2. Interview routing: WSGS-adaptive (treatment) vs non-adaptive (control): follow-up rate, coverage of gap clauses
   (share of the session's JD clauses with any answer ŝ_k ≥ τ by the end of the session), outcome dimensions.
3. Structure scoring: SCS-based D_str vs an LLM holistic structure rating (prompts/structure_holistic.txt), each
   compared with the human structure ratings.
4. Feedback with vs without the explanation and reference answer: only if the study design includes that arm;
   otherwise recorded as "not run". It is never estimated.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as st

from recruitbot.llm.client import LLMClient

from .common import (
    DataMissingError,
    Run,
    cli,
    load_not_run,
    read_csv,
    read_results_csv,
    require_dir,
    start_run,
)
from .interview_eval import answers_table, load_sessions
from .llm_reliability import default_client_factory
from .stats import between_compare, paired_compare

ARM_NOT_RUN = ("not run: the study design has no arm that receives feedback without the explanation and reference "
               "answer; this ablation is not estimated")


class HolisticOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    structure: int = Field(ge=1, le=10)


def matching_ablation(run: Run) -> pd.DataFrame:
    src = run.results_dir / run.run_id / "matching_eval" / "per_jd_wide.csv"
    if not src.is_file():
        raise DataMissingError(f"{src} not found: run eval.matching_eval with the same --run-id first")
    run.track(src)
    wide = read_results_csv(src)
    rp = run.cfg.reproducibility
    rows = []
    for metric in ("ndcg@1", "ndcg@3", "ndcg@5", "spearman"):
        a, b = f"{metric}__mpnet_M_weighted", f"{metric}__mpnet_M"
        sub = wide[[a, b]].dropna()
        row = {"metric": metric, "n_jds": len(sub), "mean_M_weighted": float(sub[a].mean()),
               "mean_M": float(sub[b].mean())}
        if len(sub) >= 3:
            row.update(paired_compare(sub[a], sub[b], rp.bootstrap_resamples, rp.global_seed))
        else:
            run.warn(f"matching ablation {metric}: fewer than 3 JDs, no test")
        rows.append(row)
    return pd.DataFrame(rows)


def session_routing(sessions: list[dict], tau: float) -> pd.DataFrame:
    rows = []
    for rec in sessions:
        iv = rec.get("interview") or {}
        turns = iv.get("turns", [])
        mains = [t for t in turns if t["question"]["pool"] != "followup"]
        followups = [t for t in turns if t["question"]["pool"] == "followup"]
        K = len(rec.get("clauses") or [])
        covered = {k for g in iv.get("gaps_log", []) for k, s in zip(g["clause_ks"], g["s_hat"], strict=True)
                   if s >= tau}
        rows.append({"session_id": rec["session_id"], "participant_id": str(rec["participant_id"]),
                     "condition": rec["condition"], "session_index": rec["session_index"],
                     "main_answers": len(mains), "followups": len(followups),
                     "followup_rate": len(followups) / len(mains) if mains else np.nan,
                     "gap_clause_coverage": len(covered) / K if K else np.nan})
    return pd.DataFrame(rows)


def structure_ablation(run: Run, sessions: list[dict], human: pd.DataFrame,
                       client: LLMClient) -> tuple[pd.DataFrame, pd.DataFrame]:
    ans = answers_table(sessions)
    texts = {f"{rec['session_id']}:{t['answer_id']}": (t["question"]["text"], t["answer"])
             for rec in sessions for t in (rec.get("interview") or {}).get("turns", [])}
    hmean = human.groupby("answer_id")["structure"].mean()
    rows = []
    for aid in sorted(set(hmean.index) & set(ans["answer_id"])):
        q, a = texts[aid]
        resp = client.generate("structure_holistic", {"question": q, "answer": a}, run.cfg.llm.temperature_scoring,
                               json_schema=HolisticOut, purpose="structure_holistic")
        d_str = ans.loc[ans["answer_id"] == aid, "D_str"].iloc[0]
        rows.append({"answer_id": aid, "D_str_scs": d_str, "llm_holistic": resp.parsed.structure if resp.ok else np.nan,
                     "llm_valid": resp.ok, "human_structure": float(hmean[aid])})
    df = pd.DataFrame(rows)
    out = []
    for col in ("D_str_scs", "llm_holistic"):
        sub = df[[col, "human_structure"]].dropna()
        out.append({"method": col, "n": len(sub),
                    "spearman_vs_human": float(st.spearmanr(sub[col], sub["human_structure"]).statistic)
                    if len(sub) >= 3 else np.nan})
    return df, pd.DataFrame(out)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         client_factory: Callable[[str], LLMClient] | None = None) -> Path:
    if run_id is None:
        raise DataMissingError("ablations needs --run-id of a run in which matching_eval already ran")
    run = start_run("ablations", data_dir, results_dir, run_id, config)
    run.write_csv("1_matching_M_vs_M_weighted.csv", matching_ablation(run))

    # Phase P14: when the data folder's NOT_RUN.yaml deliberately excludes the interview study, parts 2-4 are recorded
    # as not run with that reason; otherwise missing interview data still fails loudly.
    reason = load_not_run(data_dir).get("interview_eval")
    if reason and not (Path(data_dir) / "interview_study").is_dir():
        status = reason if reason.lower().startswith("not run") else f"not run: {reason}"
        for name in ("2_routing", "3_structure_vs_human", "4_feedback_explanation_reference"):
            run.write_json(f"{name}.json", {"status": status})
        run.extra["interview_parts"] = status
        run.finish()
        return run.out
    root = require_dir(Path(data_dir) / "interview_study", "interview study data")
    sessions = load_sessions(run, root)
    routing = session_routing(sessions, run.cfg.matcher.tau)
    run.write_csv("2_routing_per_session.csv", routing)
    rp = run.cfg.reproducibility
    ans = answers_table(sessions)
    outcome = ans.groupby("session_id")[["D_comp", "D_str", "D_rel", "D_spc", "D_con"]].mean().reset_index()
    routing = routing.merge(outcome, on="session_id")
    tests = []
    for col in ("followup_rate", "gap_clause_coverage", "D_comp", "D_str", "D_rel", "D_spc", "D_con"):
        x = routing.loc[routing["condition"] == "treatment", col].dropna()
        y = routing.loc[routing["condition"] == "control", col].dropna()
        if len(x) >= 3 and len(y) >= 3:
            tests.append({"measure": col, **between_compare(x, y, rp.bootstrap_resamples, rp.global_seed)})
        else:
            run.warn(f"routing ablation {col}: fewer than 3 sessions per group, no test")
    run.write_csv("2_routing_tests.csv", pd.DataFrame(tests))

    human = read_csv(root / "human_ratings.csv", "human ratings", ["rater_id", "answer_id", "structure"])
    run.track(root / "human_ratings.csv")
    make = client_factory or default_client_factory(run.cfg, run.out)
    per_answer, summary = structure_ablation(run, sessions, human, make("local"))
    run.write_csv("3_structure_per_answer.csv", per_answer)
    run.write_csv("3_structure_vs_human.csv", summary)

    run.write_json("4_feedback_explanation_reference.json", {"status": ARM_NOT_RUN})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Ablations (spec 15.5)")
