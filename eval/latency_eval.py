"""Per-stage latency on the public evaluation data (Phase P14, analysis plan §5).

Input: ``latency/pairs.csv`` (jd_id, res_id, llm_stages) with the files of ``matching/`` (resumes/{res_id}.pdf,
jds/{jd_id}.txt). Each pair is processed as in one API session (fresh per-session embedding cache):

- stage1_parse            ResumeParser.parse on the PDF bytes (each resume once)
- stage2_jd_clauses       jd_clauses (each JD once)
- stage2_match            match_resume
- stage3_ats_rules        ATSScorer.score without the LLM (the 18 rules, κ, A, CRI)
- for pairs with llm_stages = true, with the local model (latency only; output quality is not assessed):
  stage3_ats_with_llm_advice   ATSScorer.score with the LLM advice for failed criteria
  stage4_pool_building         PoolBuilder.build (question generation for the interview pools)

Stage 5 (answer feedback) needs typed answers and is not run. Reported per stage: n, mean, median, IQR, p95, max
(ms). The hardware is recorded in the run manifest; latency must only be reported together with it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.llm.client import LLMClient
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.nlp import get_nlp
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.matcher import match_resume
from recruitbot.stage2_matcher.units import jd_clauses
from recruitbot.stage3_ats.scorer import ATSScorer
from recruitbot.stage4_interview.pools import PoolBuilder

from .common import DataMissingError, cli, read_csv, require_dir, start_run
from .llm_reliability import default_client_factory

STAGES = ["stage1_parse", "stage2_jd_clauses", "stage2_match", "stage3_ats_rules", "stage3_ats_with_llm_advice",
          "stage4_pool_building"]


def _ms(fn: Callable[[], object]) -> tuple[object, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def _since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def summarize(times: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage in STAGES:
        v = times.loc[times["stage"] == stage, "ms"].to_numpy(float)
        if v.size == 0:
            rows.append({"stage": stage, "n": 0, "note": "not measured"})
            continue
        q1, med, q3, p95 = np.percentile(v, [25, 50, 75, 95])
        rows.append({"stage": stage, "n": int(v.size), "mean_ms": float(v.mean()), "median_ms": float(med),
                     "iqr_low_ms": float(q1), "iqr_high_ms": float(q3), "p95_ms": float(p95), "max_ms": float(v.max()),
                     "note": ""})
    return pd.DataFrame(rows)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         client_factory: Callable[[str], LLMClient] | None = None) -> Path:
    run = start_run("latency_eval", data_dir, results_dir, run_id, config)
    root = Path(data_dir)
    pairs = read_csv(run.track(require_dir(root / "latency", "latency inputs") / "pairs.csv"), "latency pairs",
                     ["jd_id", "res_id", "llm_stages"])
    res_dir = require_dir(root / "matching" / "resumes", "matching resumes")
    jd_dir = require_dir(root / "matching" / "jds", "matching JDs")
    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser, scorer = ResumeParser(cfg, nlp), ATSScorer(cfg, nlp)
    base_embedder = get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)
    make = client_factory or default_client_factory(cfg, run.out)
    llm = None
    times, parsed, clauses, texts = [], {}, {}, {}

    # warm-up (model loading is excluded from every timing; it is reported separately)
    _, warm = _ms(lambda: nlp("Warm-up sentence for the pipeline."))
    times_meta = {"warmup_nlp_ms": warm}

    for rid in sorted(set(pairs["res_id"].astype(str))):
        pdf = res_dir / f"{rid}.pdf"
        if not pdf.is_file():
            raise DataMissingError(f"{pdf} not found")
        data = run.track(pdf).read_bytes()
        parsed[rid], ms = _ms(lambda d=data, n=pdf.name: parser.parse(d, n))
        times.append({"stage": "stage1_parse", "res_id": rid, "jd_id": "", "ms": ms})
    for jd in sorted(set(pairs["jd_id"].astype(str))):
        f = jd_dir / f"{jd}.txt"
        if not f.is_file():
            raise DataMissingError(f"{f} not found")
        texts[jd] = run.track(f).read_text(encoding="utf-8")
        clauses[jd], ms = _ms(lambda t=texts[jd]: jd_clauses(t, nlp, cfg))
        times.append({"stage": "stage2_jd_clauses", "res_id": "", "jd_id": jd, "ms": ms})

    for row in pairs.sort_values(["jd_id", "res_id"]).to_dict("records"):
        rid, jd = str(row["res_id"]), str(row["jd_id"])
        emb = CachedEmbedder(base_embedder)  # one fresh session cache per pair, as in the API
        t0 = time.perf_counter()
        match, _ = match_resume(parsed[rid], clauses[jd], emb, cfg)
        times.append({"stage": "stage2_match", "res_id": rid, "jd_id": jd, "ms": _since(t0)})
        t0 = time.perf_counter()
        scorer.score(parsed[rid], texts[jd], clauses[jd], None, match.M, None)
        times.append({"stage": "stage3_ats_rules", "res_id": rid, "jd_id": jd, "ms": _since(t0)})
        if str(row["llm_stages"]).strip().lower() == "true":
            llm = llm or make("local")
            t0 = time.perf_counter()
            scorer.score(parsed[rid], texts[jd], clauses[jd], None, match.M, llm)
            times.append({"stage": "stage3_ats_with_llm_advice", "res_id": rid, "jd_id": jd, "ms": _since(t0)})
            builder = PoolBuilder(cfg, nlp, emb, llm, PromptRegistry(cfg.path(cfg.llm.prompts_dir)))
            t0 = time.perf_counter()
            builder.build(parsed[rid], clauses[jd], texts[jd])
            times.append({"stage": "stage4_pool_building", "res_id": rid, "jd_id": jd, "ms": _since(t0)})

    t = pd.DataFrame(times)
    run.write_csv("latency_per_call.csv", t)
    run.write_csv("latency_summary.csv", summarize(t))
    run.extra.update({**times_meta, "stage5_feedback": "not run: needs typed answers from participants",
                      "llm_model": cfg.llm.ollama_model if llm is not None else "not used",
                      "note": "report latency only together with the hardware in this manifest"})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Per-stage latency on the public evaluation data (Phase P14)")
