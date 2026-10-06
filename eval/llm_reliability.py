"""LLM reliability (spec 15.6).

- Repeated runs: for N >= 50 logged answers, STAR extraction is rerun 5 times per model at the configured
  temperature; reported: SD of SCS per answer, span agreement rate across runs, ICC(2,1) of SCS across runs.
- Inter-model: Llama-3-8B vs GPT-4o on the same answers, only with --allow-cloud-eval and OPENAI_API_KEY
  (de-identified data must be permitted to leave the machine); otherwise recorded as "not run".
- Prompt sensitivity: 3 paraphrased prompts in prompts/variants/; agreement with the base prompt.
- Advice validity: share of ATS advice and feedback explanations valid on the first attempt and after retries,
  from the sessions' call logs.
Every result states which model configuration produced it; results from different models are never pooled.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from recruitbot.llm.call_log import CallLogger
from recruitbot.llm.client import LLMClient
from recruitbot.llm.factory import build_provider
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.stage5_feedback.dimensions import STAR_KEYS, scs
from recruitbot.stage5_feedback.star import extract_star

from .common import DataMissingError, Run, cli, require_dir, start_run
from .interview_eval import load_sessions
from .stats import icc

REPEATS = 5
MIN_ANSWERS = 50
VARIANTS = ["variants/star_extract_v1", "variants/star_extract_v2", "variants/star_extract_v3"]
VALIDITY_PROMPTS = ["ats_advice", "feedback_explain", "star_extract", "reference_answer"]


def logged_answers(sessions: list[dict]) -> list[dict]:
    out = []
    for rec in sessions:
        for t in (rec.get("interview") or {}).get("turns", []):
            if t["answer"].strip():
                out.append({"answer_id": f"{rec['session_id']}:{t['answer_id']}", "question": t["question"]["text"],
                            "answer": t["answer"], "pool": t["question"]["pool"]})
    return out


def repeated_runs(client: LLMClient, answers: list[dict], weights, temperature: float, prompt_id: str = "star_extract",
                  repeats: int = REPEATS) -> pd.DataFrame:
    rows = []
    for a in answers:
        for r in range(1, repeats + 1):
            spans, _, ok = extract_star(client, a["question"], a["answer"], temperature, prompt_id=prompt_id)
            rows.append({"answer_id": a["answer_id"], "run": r, "valid": ok,
                         "SCS": scs(spans, weights) if ok else np.nan, **spans.model_dump()})
    return pd.DataFrame(rows)


def stability(runs: pd.DataFrame) -> dict[str, float]:
    valid = runs[runs["valid"]]
    per = valid.groupby("answer_id")
    sd = per["SCS"].std(ddof=1)
    agree = {}
    for k in STAR_KEYS:
        agree[f"span_agreement_{k}"] = float(per[k].nunique().eq(1).mean())
    all_same = per.apply(lambda g: g[list(STAR_KEYS)].drop_duplicates().shape[0] == 1, include_groups=False)
    icc_val = float("nan")
    complete = valid.groupby("answer_id").filter(lambda g: g["run"].nunique() == runs["run"].nunique())
    # P13.4: exact "no variance" check (a float std of identical values can be 1e-17 > 0, which made the old
    # library report a meaningless ICC of 1.0); with no variance the ICC is undefined and reported as NaN
    if complete["answer_id"].nunique() >= 3 and complete["SCS"].nunique() > 1:
        icc_val = icc(complete, "answer_id", "run", "SCS", "2,1")[0]
    return {"n_answers": int(runs["answer_id"].nunique()), "runs_per_answer": int(runs["run"].nunique()),
            "extraction_valid_rate": float(runs["valid"].mean()), "mean_sd_scs": float(sd.mean()),
            "max_sd_scs": float(sd.max()), "span_agreement_all_components": float(all_same.mean()),
            **agree, "icc2_1_scs_across_runs": icc_val}


def agreement_with_base(base: pd.DataFrame, other: pd.DataFrame) -> dict[str, float]:
    b = base[base["run"] == 1].set_index("answer_id")
    o = other[other["run"] == 1].set_index("answer_id")
    ids = sorted(set(b.index) & set(o.index))
    both = [i for i in ids if b.loc[i, "valid"] and o.loc[i, "valid"]]
    out = {"n_answers": len(ids), "both_valid": len(both)}
    for k in STAR_KEYS:
        out[f"span_agreement_{k}"] = float(np.mean([b.loc[i, k] == o.loc[i, k] for i in both])) if both else np.nan
    out["scs_exact_agreement"] = float(np.mean([b.loc[i, "SCS"] == o.loc[i, "SCS"] for i in both])) if both else np.nan
    out["scs_mean_abs_diff"] = float(np.mean([abs(b.loc[i, "SCS"] - o.loc[i, "SCS"]) for i in both])) if both else np.nan
    return out


def validity_rates(call_logs: list[list[dict]]) -> pd.DataFrame:
    """Group consecutive attempts (attempt resets to 1) into requests; report first-attempt and eventual validity
    per prompt and model."""
    reqs = []
    for log in call_logs:
        current = None
        for e in log:
            if e.get("prompt_id") not in VALIDITY_PROMPTS:
                continue
            if e.get("attempt") == 1 or current is None or current["prompt_id"] != e["prompt_id"]:
                current = {"prompt_id": e["prompt_id"], "model": e.get("model"), "first_valid": False, "valid": False,
                           "attempts": 0}
                reqs.append(current)
            current["attempts"] += 1
            status = str(e.get("validation_status", ""))
            if status == "valid":
                current["valid"] = True
                if e.get("attempt") == 1:
                    current["first_valid"] = True
    df = pd.DataFrame(reqs)
    if df.empty:
        return df
    return (df.groupby(["model", "prompt_id"])
            .agg(requests=("valid", "size"), valid_first_attempt=("first_valid", "mean"),
                 valid_after_retries=("valid", "mean"), mean_attempts=("attempts", "mean")).reset_index())


def default_client_factory(cfg, out_dir: Path) -> Callable[[str], LLMClient]:
    registry = PromptRegistry(cfg.path(cfg.llm.prompts_dir))

    def make(model: str) -> LLMClient:
        provider = build_provider(cfg, allow_cloud=(model == "cloud"))
        return LLMClient(provider, registry, CallLogger(out_dir / f"llm_calls_{model}.jsonl"),
                         cfg.llm.json_retry_attempts, context={"purpose_group": "llm_reliability"})
    return make


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         allow_cloud_eval: bool = False, min_answers: int = MIN_ANSWERS,
         client_factory: Callable[[str], LLMClient] | None = None) -> Path:
    run: Run = start_run("llm_reliability", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "interview_study", "interview study data")
    sessions = load_sessions(run, root)
    answers = logged_answers(sessions)
    if len(answers) < min_answers:
        raise DataMissingError(f"only {len(answers)} logged non-empty answers; at least {min_answers} are required")
    cfg = run.cfg
    make = client_factory or default_client_factory(cfg, run.out)
    weights = cfg.feedback.scs_weights
    t = cfg.llm.temperature_scoring

    models = {"local": cfg.llm.ollama_model}
    cloud_status = "not run: cloud evaluation not permitted (--allow-cloud-eval not given)"
    if allow_cloud_eval:
        if os.environ.get("OPENAI_API_KEY"):
            models["cloud"] = cfg.llm.openai_model
            cloud_status = "run"
        else:
            cloud_status = "not run: --allow-cloud-eval given but OPENAI_API_KEY is not set"

    stab_rows, base_runs = [], {}
    for label, model_id in models.items():
        client = make(label)
        runs = repeated_runs(client, answers, weights, t)
        runs.insert(0, "model", model_id)
        run.write_csv(f"repeated_runs_{label}.csv", runs)
        base_runs[label] = runs
        stab_rows.append({"model_config": f"{label}: {model_id}, temperature={t}, seed={cfg.llm.seed}",
                          **stability(runs)})
    run.write_csv("repeated_run_stability.csv", pd.DataFrame(stab_rows))

    if "cloud" in base_runs:
        inter = agreement_with_base(base_runs["local"], base_runs["cloud"])
        run.write_json("inter_model.json", {"status": "run", "models": models, **inter})
    else:
        run.write_json("inter_model.json", {"status": cloud_status, "models": models})

    local = make("local")
    sens_rows = []
    for variant in VARIANTS:
        vr = repeated_runs(local, answers, weights, t, prompt_id=variant, repeats=1)
        sens_rows.append({"model_config": f"local: {models['local']}", "variant": variant,
                          **agreement_with_base(base_runs["local"], vr)})
    run.write_csv("prompt_sensitivity.csv", pd.DataFrame(sens_rows))

    logs = []
    for rec in sessions:
        p = Path(rec["_dir"]) / "llm_calls.jsonl"
        if p.is_file():
            logs.append([json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()])
    validity = validity_rates(logs)
    if validity.empty:
        run.warn("no ATS-advice / explanation calls found in the session logs; validity rates not computed")
    else:
        run.write_csv("validity_rates.csv", validity)
    run.extra["model_configurations"] = models
    run.extra["cloud_status"] = cloud_status
    run.finish()
    return run.out


if __name__ == "__main__":
    def _args(ap):
        ap.add_argument("--allow-cloud-eval", action="store_true",
                        help="permit sending de-identified study answers to the cloud model for the inter-model test")
        ap.add_argument("--min-answers", type=int, default=MIN_ANSWERS)

    cli(main, "LLM reliability (spec 15.6)", _args)
