"""Why does the college substitution change A? (Phase P14b, analysis plan "additions after first run" 3)

For every college variant pair of the fairness audit (same run) whose M, A, κ or CRI changed, plus a random sample
of 100 unchanged pairs (seed 12345), the base resume and the variant are rebuilt exactly as in the audit
(``build_variants`` + ``parse_text``) and the 18 criteria are recomputed. Each criterion's contribution to ΔA is
w_i·Δx_i / Σw × 100; the contributions must add up to ΔA, and ΔA must equal the audit's ΔA (|difference| < 1e-9).
Recorded per pair: criteria that changed, keywords added to / removed from K_res and the matched set, changes in
detected sections and word count, the original and replacement span.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from recruitbot.nlp import get_nlp
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.units import jd_clauses
from recruitbot.stage3_ats.scorer import ATSScorer

from .common import DataMissingError, cli, read_results_csv, require_dir, start_run
from .fairness_audit import build_variants, load_variants

SEED = 12345
N_UNCHANGED_SAMPLE = 100
TOL = 1e-9


def ats_only(ats: ATSScorer, parsed, jd_text: str, clauses):
    """The 18 criteria and A without LLM advice, exactly as in the audit. A does not depend on M (M enters only CRI),
    so matching is not re-run here and M is passed as 0."""
    return ats.score(parsed, jd_text, clauses, None, 0.0, client=None)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    if run_id is None:
        raise DataMissingError("fairness_explain needs --run-id of a run in which fairness_audit already ran")
    run = start_run("fairness_explain", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "fairness", "fairness audit data")
    src = Path(results_dir) / run.run_id / "fairness_audit" / "per_pair.csv"
    if not src.is_file():
        raise DataMissingError(f"{src} not found: run fairness_audit with the same --run-id first")
    run.track(src)
    pp = read_results_csv(src)
    pp["res_id"] = pp["res_id"].astype(str)
    col = pp[(pp["attribute"] == "college") & (pp["status"] == "ok")].copy()
    if col.empty:
        raise DataMissingError("no applicable college variants in the fairness audit")
    changed = (col[["delta_M", "delta_A", "delta_kappa", "delta_CRI"]] != 0).any(axis=1)
    targets = col[changed]
    unchanged = col[~changed].sort_values(["res_id", "jd_id", "level"])
    sample_idx = sorted(random.Random(SEED).sample(list(unchanged.index), min(N_UNCHANGED_SAMPLE, len(unchanged))))
    work = pd.concat([targets.assign(group="changed"), unchanged.loc[sample_idx].assign(group="unchanged_sample")])

    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser, ats = ResumeParser(cfg, nlp), ATSScorer(cfg, nlp)
    sets = load_variants(run.track(root / "variants.yaml"))
    jd_texts, clause_cache, base_cache, var_cache, ats_cache = {}, {}, {}, {}, {}

    def clauses(jd):
        if jd not in clause_cache:
            jd_texts[jd] = run.track(root / "jds" / f"{jd}.txt").read_text(encoding="utf-8")
            clause_cache[jd] = jd_clauses(jd_texts[jd], nlp, cfg)
        return clause_cache[jd]

    def base_of(rid):
        if rid not in base_cache:
            found = [p for p in (root / "resumes").iterdir() if p.stem == rid and p.suffix.lower() in (".pdf", ".docx")]
            if len(found) != 1:
                raise DataMissingError(f"resume {rid}: expected one .pdf/.docx in fairness/resumes, found {len(found)}")
            base_cache[rid] = parser.parse(run.track(found[0]).read_bytes(), found[0].name)
        return base_cache[rid]

    def variant_of(rid, level, value):
        key = (rid, level, value)
        if key not in var_cache:
            base = base_of(rid)
            vs = [v for v in build_variants(base, sets) if v.attribute == "college" and v.level == level
                  and v.value == value]
            if len(vs) != 1 or vs[0].status != "ok":
                raise DataMissingError(f"cannot rebuild college variant {key}")
            var_cache[key] = (vs[0], parser.parse_text(vs[0].text, like=base))
        return var_cache[key]

    def score(key, parsed, jd):
        if key not in ats_cache:
            cl = clauses(jd)
            ats_cache[key] = ats_only(ats, parsed, jd_texts[jd], cl)
        return ats_cache[key]

    weights = None
    rows, kw_added, kw_removed = [], Counter(), Counter()
    for r in work.to_dict("records"):
        rid, jd, level, value = r["res_id"], r["jd_id"], r["level"], r["value"]
        base = base_of(rid)
        v, vparsed = variant_of(rid, level, value)
        b, s = score(("base", rid, jd), base, jd), score(("var", rid, level, value, jd), vparsed, jd)
        bx = {c.id: c for c in b.criteria}
        sx = {c.id: c for c in s.criteria}
        weights = weights or {c.id: c.weight for c in b.criteria}
        wsum = sum(weights.values())
        contrib = {cid: weights[cid] * (sx[cid].x - bx[cid].x) / wsum * 100 for cid in bx}
        d_a = s.A - b.A
        kb, ks = set(b.keywords.K_res), set(s.keywords.K_res)
        mb, ms = set(b.keywords.matched), set(s.keywords.matched)
        secb = [x.canonical_name for x in base.sections]
        secs = [x.canonical_name for x in vparsed.sections]
        if r["group"] == "changed":
            kw_added.update(ks - kb)
            kw_removed.update(kb - ks)
        span = json.loads(r["span"]) if isinstance(r["span"], str) and r["span"].startswith("[") else None
        row = {"group": r["group"], "res_id": rid, "jd_id": jd, "level": level, "replacement": value,
               "original_span": base.text[span[0]:span[1]] if span else "",
               "delta_A": d_a, "delta_A_audit": float(r["delta_A"]), "abs_diff_vs_audit": abs(d_a - float(r["delta_A"])),
               "sum_contributions": sum(contrib.values()),
               "criteria_changed": ";".join(c for c in bx if sx[c].x != bx[c].x),
               "k_res_added": ";".join(sorted(ks - kb)), "k_res_removed": ";".join(sorted(kb - ks)),
               "matched_added": ";".join(sorted(ms - mb)), "matched_removed": ";".join(sorted(mb - ms)),
               "sections_base": ";".join(secb), "sections_variant": ";".join(secs), "sections_changed": secb != secs,
               "word_count_base": base.word_count, "word_count_variant": vparsed.word_count}
        row.update({f"dx_{c}": sx[c].x - bx[c].x for c in bx})
        row.update({f"contrib_{c}": contrib[c] for c in bx})
        rows.append(row)
    per = pd.DataFrame(rows)
    max_diff = float(per["abs_diff_vs_audit"].max())
    max_sum = float((per["sum_contributions"] - per["delta_A"]).abs().max())
    if max_diff >= TOL:
        raise DataMissingError(f"recomputed ΔA differs from the audit by {max_diff} (expected < {TOL})")
    if max_sum >= 1e-6:
        raise DataMissingError(f"criterion contributions do not add up to ΔA (max difference {max_sum})")
    ch = per[per["group"] == "changed"]
    summary = []
    for cid in weights:
        moved = ch[ch[f"dx_{cid}"] != 0]
        summary.append({"criterion": cid, "weight": weights[cid], "n_pairs_changed": int(len(moved)),
                        "share_of_changed_pairs": float(len(moved) / len(ch)) if len(ch) else float("nan"),
                        "mean_contribution_when_changed": float(moved[f"contrib_{cid}"].mean()) if len(moved) else 0.0,
                        "max_abs_contribution": float(moved[f"contrib_{cid}"].abs().max()) if len(moved) else 0.0,
                        "total_contribution": float(ch[f"contrib_{cid}"].sum())})
    summary = pd.DataFrame(summary).sort_values("n_pairs_changed", ascending=False)
    kw = pd.DataFrame([{"term": t, "n_pairs_added": kw_added[t], "n_pairs_removed": kw_removed[t]}
                       for t in sorted(set(kw_added) | set(kw_removed), key=lambda t: -(kw_added[t] + kw_removed[t]))])
    big = ch.loc[ch["delta_A"].abs().idxmax()].to_dict() if len(ch) else {}
    if big:
        b = ats_cache[("base", big["res_id"], big["jd_id"])]
        s = ats_cache[("var", big["res_id"], big["level"], big["replacement"], big["jd_id"])]
        big["criteria"] = [{"id": c.id, "name": c.name, "weight": c.weight, "x_base": c.x,
                            "x_variant": sc.x, "evidence_base": c.evidence, "evidence_variant": sc.evidence}
                           for c, sc in zip(b.criteria, s.criteria, strict=True) if c.x != sc.x]
    unch = per[per["group"] == "unchanged_sample"]
    check = {"pairs_recomputed": int(len(per)), "changed_pairs": int(len(ch)),
             "unchanged_sample": int(len(unch)), "max_abs_diff_delta_A_vs_audit": max_diff,
             "max_abs_sum_contributions_minus_delta_A": max_sum,
             "unchanged_sample_pairs_with_any_criterion_change": int((unch["criteria_changed"] != "").sum()),
             "share_of_college_pairs_changed": float(len(targets) / len(col)), "college_pairs": int(len(col)),
             "pairs_with_section_change": int(ch["sections_changed"].sum()),
             "pairs_with_word_count_change": int((ch["word_count_base"] != ch["word_count_variant"]).sum())}
    run.write_csv("per_pair_criteria.csv", per)
    run.write_csv("criteria_summary.csv", summary)
    run.write_csv("keyword_changes.csv", kw)
    run.write_json("largest_pair.json", big)
    run.write_json("check.json", check)
    run.extra.update(check)
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Explain the college-substitution effect on A (Phase P14b)")

