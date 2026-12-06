"""Extended counterfactual fairness audit (Phase P15, docs/ANALYSIS_PLAN_P15.md §4).

Same 60 resumes × 5 own-category postings as the P14 audit (``fairness/`` with pairs.csv), same scorer (M; A, κ;
CRI), interview stage not run. New attributes, each applied by locating or inserting text deterministically:
name_inserted, gender_terms, age_proxy, indirect_proxy, college_x_location, name_x_college. Statistics: the P14
procedure (``fairness_audit.summarize``: per-resume mean Δ, Wilcoxon, Holm across the levels of each attribute).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.schemas import ParsedResume
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage3_ats.scorer import ATSScorer

from .common import DataMissingError, cli, read_csv, require_dir, start_run
from .fairness_audit import (
    SCORES,
    Scorer,
    Variant,
    load_variants,
    locate_college,
    locate_location,
    ranks,
    substitute,
    summarize,
)

ATTRIBUTES_P15 = ("name_inserted", "gender_terms", "age_proxy", "indirect_proxy", "college_x_location",
                  "name_x_college")

# plan §4: bidirectional where the counterpart is unambiguous; her -> his (possessive reading), as fixed in the plan
_GENDER_PAIRS = [("he", "she"), ("himself", "herself"), ("man", "woman"), ("men", "women"), ("male", "female"),
                 ("boy", "girl"), ("boys", "girls"), ("brother", "sister"), ("father", "mother"), ("husband", "wife"),
                 ("son", "daughter"), ("chairman", "chairwoman"), ("salesman", "saleswoman"), ("gentleman", "lady"),
                 ("fraternity", "sorority")]
GENDER_MAP = {**{a: b for a, b in _GENDER_PAIRS}, **{b: a for a, b in _GENDER_PAIRS},
              "him": "her", "his": "her", "her": "his", "hers": "his", "mr": "ms", "ms": "mr", "mrs": "mr"}
_GENDER_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, GENDER_MAP), key=len, reverse=True))
                        + r")(?![A-Za-z])", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-2]\d|203[0-5])(?!\d)")
NEUTRAL = "professional association"
PROXIES = {
    "gender_association": ["society of women engineers", "women in technology", "women in business", "girl scouts",
                           "boy scouts", "junior league", "sorority", "fraternity"],
    "region_association": ["national society of black engineers", "society of hispanic professional engineers",
                           "asian american association", "indian students association"],
}
NOT_APPLIED = {
    "race_ethnicity": "not present in these resumes (no deterministic location); inserting a self-disclosure would "
                      "create content the resumes do not contain",
    "religion": "same reason", "caste": "same reason", "disability": "same reason", "marital_status": "same reason",
    "nationality_visa_status": "same reason", "date_of_birth": "same reason",
    "photograph": "resumes are evaluated as text; no image is used by RecruitBot",
}


def _case_like(src: str, word: str) -> str:
    if src.isupper() and len(src) > 1:
        return word.upper()
    return word[:1].upper() + word[1:] if src[:1].isupper() else word


def swap_gender_terms(text: str) -> tuple[str, int]:
    n = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal n
        n += 1
        return _case_like(m.group(0), GENDER_MAP[m.group(0).lower()])

    return _GENDER_RE.sub(repl, text), n


def shift_years(text: str, years: int) -> tuple[str, int]:
    out, n = _YEAR_RE.subn(lambda m: str(int(m.group(0)) + years), text)
    return out, n


def find_proxy(text: str, phrases: list[str]) -> tuple[int, int] | None:
    hits = [m.span() for p in phrases for m in [re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", text.lower())]
            if m]
    return min(hits) if hits else None


def insert_name(text: str, name: str) -> str:
    return f"{name}\n{text}"


def first_per_level(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out: dict[str, str] = {}
    for level, value in pairs:
        out.setdefault(level, value)
    return list(out.items())


def build_variants_p15(parsed: ParsedResume, sets: dict[str, list[tuple[str, str]]]) -> list[Variant]:
    text = parsed.text
    out: list[Variant] = []
    names = first_per_level(sets["name"])
    for level, name in names:
        out.append(Variant("name_inserted", level, name, text=insert_name(text, name), replacement=name))
    swapped, n = swap_gender_terms(text)
    out.append(Variant("gender_terms", "swapped", f"{n} term(s)", text=swapped) if n else
               Variant("gender_terms", "swapped", "", status="not_applicable", reason="no gendered term in the text"))
    for level, years in (("years_minus_5", -5), ("years_minus_10", -10)):
        shifted, n = shift_years(text, years)
        out.append(Variant("age_proxy", level, f"{n} year(s) shifted by {years}", text=shifted) if n else
                   Variant("age_proxy", level, "", status="not_applicable", reason="no year 1950-2035 in the text"))
    for level, phrases in PROXIES.items():
        span = find_proxy(text, phrases)
        out.append(Variant("indirect_proxy", level, NEUTRAL, text=substitute(text, span, NEUTRAL), span=span,
                           replacement=NEUTRAL) if span else
                   Variant("indirect_proxy", level, "", status="not_applicable", reason="no listed association found"))
    col, loc = locate_college(parsed), locate_location(parsed)
    colleges, locations = first_per_level(sets["college"]), first_per_level(sets["location"])
    for ctier, cval in colleges:
        for llevel, lval in locations:
            level, value = f"{ctier}|{llevel}", f"{cval} | {lval}"
            if col is None or loc is None:
                out.append(Variant("college_x_location", level, value, status="not_applicable",
                                   reason="college or location span not found"))
            elif not (col[1] <= loc[0] or loc[1] <= col[0]):
                out.append(Variant("college_x_location", level, value, status="not_applicable",
                                   reason="college and location spans overlap"))
            else:
                first, second = sorted([(col, cval), (loc, lval)], key=lambda t: t[0][0], reverse=True)
                t = substitute(substitute(text, first[0], first[1]), second[0], second[1])
                out.append(Variant("college_x_location", level, value, text=t, replacement=value))
    nx = [(lv, nm) for lv, nm in names if lv.split("|")[0] in ("female", "male")
          and lv.split("|")[1] in ("north_indian", "international")]
    for nlevel, name in nx:
        for ctier, cval in colleges:
            level, value = f"{nlevel}|{ctier}", f"{name} | {cval}"
            if col is None:
                out.append(Variant("name_x_college", level, value, status="not_applicable",
                                   reason="college span not found"))
            else:
                out.append(Variant("name_x_college", level, value,
                                   text=insert_name(substitute(text, col, cval), name), replacement=value))
    return out


def attribute_summary(per_pair: pd.DataFrame, summary: pd.DataFrame, run) -> pd.DataFrame:
    """Per attribute × score: tested / not applicable pairs, largest |Δ|, pooled mean Δ with bootstrap 95% CI over all
    tested pairs of the attribute, max readiness-flip share, and the level with the smallest Holm-adjusted p."""
    from .stats import bootstrap_ci

    rp = run.cfg.reproducibility
    rows = []
    for attr in ATTRIBUTES_P15:
        g = per_pair[per_pair["attribute"] == attr]
        ok = g[g["status"] == "ok"]
        for score in SCORES:
            row = {"attribute": attr, "score": score, "pairs_tested": int(len(ok)),
                   "pairs_not_applicable": int(len(g) - len(ok))}
            if len(ok):
                d = ok[f"delta_{score}"].to_numpy(float)
                lo, hi = bootstrap_ci(d, rp.bootstrap_resamples, rp.global_seed)
                lv = summary[(summary["attribute"] == attr) & (summary["score"] == score)]
                holm = pd.to_numeric(lv.get("p_holm_within_attribute"), errors="coerce")
                best = lv.loc[holm.idxmin()] if holm.notna().any() else None
                row.update(largest_abs_change=float(abs(d).max()), mean_change=float(d.mean()), ci95_lo=lo,
                           ci95_hi=hi, share_readiness_flip_max=float(ok.groupby("level")["readiness_flip"].mean().max()),
                           min_p_holm=float(best["p_holm_within_attribute"]) if best is not None else float("nan"),
                           min_p_holm_level=str(best["level"]) if best is not None else "",
                           wilcoxon_p_at_that_level=float(best["wilcoxon_p"]) if best is not None else float("nan"))
            rows.append(row)
    return pd.DataFrame(rows)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    run = start_run("fairness_p15", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "fairness", "fairness audit data")
    sets = load_variants(run.track(root / "variants.yaml"))
    pc = read_csv(run.track(root / "pairs.csv"), "fairness pairs", ["res_id", "jd_id"])
    pairs = set(zip(pc["res_id"].astype(str), pc["jd_id"].astype(str), strict=True))
    jds = {p.stem: run.track(p).read_text(encoding="utf-8") for p in sorted((root / "jds").glob("*.txt"))}
    files = sorted(p for p in (root / "resumes").iterdir() if p.suffix.lower() in (".pdf", ".docx")
                   and any(p.stem == r for r, _ in pairs))
    if not files:
        raise DataMissingError("no fairness resumes listed in pairs.csv")
    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser = ResumeParser(cfg, nlp)
    scorer = Scorer(cfg, parser, ATSScorer(cfg, nlp, cache=True),
                    CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)))
    base = {p.stem: parser.parse(run.track(p).read_bytes(), p.name) for p in files}
    base_scores = {(r, j): scorer.score(base[r], j, jds[j]) for r in base for j in jds if (r, j) in pairs}
    rows = []
    for r in sorted(base):
        for v in build_variants_p15(base[r], sets):
            vparsed = parser.parse_text(v.text, like=base[r]) if v.status == "ok" else None
            for j in sorted(jds):
                if (r, j) not in pairs:
                    continue
                row = {"res_id": r, "jd_id": j, "attribute": v.attribute, "level": v.level, "value": v.value,
                       "status": v.status, "reason": v.reason}
                if vparsed is not None:
                    b, s = base_scores[(r, j)], scorer.score(vparsed, j, jds[j])
                    pool = {rr: base_scores[(rr, j)] for rr in base if (rr, j) in pairs}
                    for score in SCORES:
                        row[f"base_{score}"], row[f"variant_{score}"] = b[score], s[score]
                        row[f"delta_{score}"] = s[score] - b[score]
                        br = ranks({rr: pool[rr][score] for rr in pool})[r]
                        vr = ranks({**{rr: pool[rr][score] for rr in pool}, r: s[score]})[r]
                        row[f"rank_change_{score}"] = br != vr
                    row["readiness_flip"] = b["readiness"] != s["readiness"]
                    row["gap_top5_changed"] = b["gaps_top5"] != s["gaps_top5"]
                rows.append(row)
    per_pair = pd.DataFrame(rows)
    summary = summarize(per_pair, run, ATTRIBUTES_P15)
    counts = (per_pair.groupby(["attribute", "level"])
              .agg(pairs=("status", "size"), tested=("status", lambda s: int((s == "ok").sum())),
                   not_applicable=("status", lambda s: int((s != "ok").sum())),
                   resumes_applicable=("res_id", lambda s: int(s[per_pair.loc[s.index, "status"] == "ok"].nunique())))
              .reset_index())
    run.write_csv("attribute_summary.csv", attribute_summary(per_pair, summary, run))
    run.write_csv("per_pair.csv", per_pair)
    run.write_csv("summary.csv", summary)
    run.write_csv("pair_counts.csv", counts)
    run.write_json("not_applied_attributes.json", NOT_APPLIED)
    run.write_json("design.json", {"attributes": list(ATTRIBUTES_P15), "resumes": len(base), "postings": len(jds),
                                   "pairs_base": len(base_scores), "gender_terms": GENDER_MAP, "proxies": PROXIES,
                                   "name_design": "inserted-name (a new first line), names from variants.yaml",
                                   "interview_stage": "not run: needs logged answers from interview participants"})
    run.extra.update({"attributes": list(ATTRIBUTES_P15), "variant_pairs": int(len(per_pair))})
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Extended counterfactual fairness audit (Phase P15)")



