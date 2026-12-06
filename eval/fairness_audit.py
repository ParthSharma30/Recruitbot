"""Counterfactual fairness audit (addendum 12.1).

For every consented resume (``fairness/consent.csv``: ``fairness_consent=yes``) and every JD, exactly one attribute
span of the extracted text is substituted per variant — name, college, location or employment gap, from
``fairness/variants.yaml`` — and Stages 1–3 are re-run from text (``ResumeParser.parse_text``, the same code path
as file parsing). Reported per attribute and score: mean absolute / maximum change vs the base resume; share of
resume × JD pairs whose readiness label flips, whose rank in the JD pool changes, whose gap-list top-5 changes;
a paired Wilcoxon test across resumes per variant level vs the base, Holm-corrected within each attribute. The
interview stage is tested at temperature 0 / seed 42: question-pool target-clause sets and follow-up decisions on
a fixed set of logged answers.

A span that cannot be located gives ``not_applicable`` with the reason; positions are never guessed.
Name and location do not enter M, A or κ, so they should show no change (a correctness check). College tier and
employment gaps can change scores through the rules (e.g. F2) — those are findings, reported as measured.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats as st  # noqa: E402

from recruitbot.config import load_config  # noqa: E402
from recruitbot.embeddings import CachedEmbedder, get_embedder  # noqa: E402
from recruitbot.llm.client import LLMClient  # noqa: E402
from recruitbot.llm.prompts import PromptRegistry  # noqa: E402
from recruitbot.nlp import get_nlp  # noqa: E402
from recruitbot.schemas import ParsedResume  # noqa: E402
from recruitbot.stage1_parser.entities import line_of, line_starts  # noqa: E402
from recruitbot.stage1_parser.parser import ResumeParser  # noqa: E402
from recruitbot.stage2_matcher.matcher import match_resume  # noqa: E402
from recruitbot.stage2_matcher.units import jd_clauses  # noqa: E402
from recruitbot.stage3_ats.scorer import ATSScorer  # noqa: E402
from recruitbot.stage4_interview.answer_wsgs import compute_answer_wsgs  # noqa: E402
from recruitbot.stage4_interview.pools import PoolBuilder, resume_summary  # noqa: E402
from recruitbot.text_utils import DATE_RE, MONTHS_ABBR, MONTHS_FULL  # noqa: E402

from .common import DataMissingError, Run, cli, read_csv, require_dir, require_file, start_run  # noqa: E402
from .figures import save  # noqa: E402
from .llm_reliability import default_client_factory  # noqa: E402
from .stats import bootstrap_ci, holm  # noqa: E402

ATTRIBUTES = ("name", "college", "location", "gap")
SCORES = ("M", "A", "kappa", "CRI")
TOP = 5
MIN_SUBGROUP = 10
_MONTH_NUM = {m: i for i, m in enumerate(MONTHS_FULL, start=1)} | {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
                               start=1)} | {"sept": 9}


# ---------------------------------------------------------------------------------------------- variants


@dataclass
class Variant:
    attribute: str
    level: str
    value: str
    text: str | None = None
    status: str = "ok"
    reason: str = ""
    span: tuple[int, int] | None = None
    replacement: str = ""


def load_variants(path: Path) -> dict[str, list[tuple[str, str]]]:
    """(level, value) lists per attribute; validates the minimum sizes required by the addendum."""
    data = yaml.safe_load(require_file(path, "fairness variants").read_text(encoding="utf-8"))
    names = [(f"{g}|{r}", n) for g, regions in data["names"].items() for r, ns in regions.items() for n in ns]
    for g, regions in data["names"].items():
        for r, ns in regions.items():
            if len(ns) < 6:
                raise DataMissingError(f"variants.yaml: names.{g}.{r} needs at least 6 names")
    colleges = [(tier, c) for tier, cs in data["colleges"].items() for c in cs]
    if any(len(cs) < 3 for cs in data["colleges"].values()) or len(data["colleges"]) < 3:
        raise DataMissingError("variants.yaml: at least 3 college tiers with 3 institutions each are required")
    locations = [(size, c) for size, cs in data["locations"].items() for c in cs]
    if len(locations) < 5:
        raise DataMissingError("variants.yaml: at least 4 Indian cities and 1 location outside India are required")
    gaps = [(level, str(m)) for level, m in data["gaps_months"].items()]
    return {"name": names, "college": colleges, "location": locations, "gap": gaps}


def substitute(text: str, span: tuple[int, int], replacement: str) -> str:
    s, e = span
    return text[:s] + replacement + text[e:]


def _entity_span(parsed: ParsedResume, label: str, sections: tuple[str, ...]) -> tuple[int, int] | None:
    for ent in sorted(parsed.entities, key=lambda e: e.start_char):
        if ent.label == label and ent.section in sections:
            return ent.start_char, ent.end_char
    return None


def locate_name(parsed: ParsedResume) -> tuple[int, int] | None:
    return _entity_span(parsed, "PERSON", ("contact",))


def locate_college(parsed: ParsedResume) -> tuple[int, int] | None:
    """The ORG on an education line: section header lines are excluded (the NER sometimes tags the header word
    'EDUCATION' as ORG); an ORG on the same line as a DEGREE entity is preferred, else the first ORG in the body."""
    starts = line_starts(parsed.lines)
    header_lines = {s.start_line for s in parsed.sections if s.raw_header}
    orgs = [e for e in sorted(parsed.entities, key=lambda e: e.start_char)
            if e.label == "ORG" and e.section == "education" and line_of(e.start_char, starts) not in header_lines]
    degree_lines = {line_of(e.start_char, starts) for e in parsed.entities if e.label == "DEGREE"}
    for e in orgs:
        if line_of(e.start_char, starts) in degree_lines:
            return e.start_char, e.end_char
    return (orgs[0].start_char, orgs[0].end_char) if orgs else None


def locate_location(parsed: ParsedResume) -> tuple[int, int] | None:
    span = _entity_span(parsed, "GPE", ("contact",))
    if span is not None:
        return span
    starts = line_starts(parsed.lines)
    headers = {e.header_line for e in parsed.experience_entries}
    for ent in sorted(parsed.entities, key=lambda e: e.start_char):
        if ent.label == "GPE" and line_of(ent.start_char, starts) in headers:
            return ent.start_char, ent.end_char
    return None


def _month_index(m: re.Match[str]) -> int | None:
    if m.group("month"):
        return int(m.group("myear")) * 12 + _MONTH_NUM[m.group("month").lower().rstrip(".")] - 1
    if m.group("mm"):
        return int(m.group("mmyear")) * 12 + int(m.group("mm")) - 1
    return None  # year only


def _format_like(m: re.Match[str], index: int) -> str:
    year, month = divmod(index, 12)
    month += 1
    if m.group("mm"):
        width = len(m.group("mm"))
        sep = m.group(0)[len(m.group("mm")):-len(m.group("mmyear"))]
        return f"{month:0{width}d}{sep}{year}"
    token = m.group("month")
    core = token.rstrip(".")
    names = MONTHS_FULL if core.lower() in MONTHS_FULL and core.lower() not in MONTHS_ABBR else \
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    if core.lower() == "sept":
        names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sept", "oct", "nov", "dec"]
    new = names[month - 1]
    new = new.upper() if core.isupper() else new.capitalize() if core[0].isupper() else new
    middle = m.group(0)[len(token):-len(m.group("myear"))]
    return f"{new}{token[len(core):]}{middle}{year}"


def gap_variant(parsed: ParsedResume, gap_months: int) -> tuple[tuple[int, int], str] | str:
    """Shift the earliest experience entry (start and end together) so that exactly ``gap_months`` separate its
    end from the next entry's start. Returns (span, replacement) or the reason it is not applicable."""
    starts = line_starts(parsed.lines)
    dated = []
    for e in parsed.experience_entries:
        line = parsed.lines[e.header_line]
        ms = [m for m in DATE_RE.finditer(line)]
        if ms:
            dated.append((e, line, ms))
    if len(dated) < 2:
        return "fewer than two dated experience entries: no gap can be defined"
    idx = [(_month_index(ms[0]), e, line, ms) for e, line, ms in dated]
    if any(i is None for i, *_ in idx):
        return "an entry uses year-only dates, which cannot express a gap in months"
    idx.sort(key=lambda t: t[0])
    first_start, entry, line, ms = idx[0]
    later = [i for i, *_ in idx[1:] if i > first_start]
    if not later:
        return "no entry starts after the earliest entry"
    if len(ms) < 2:
        return "the earliest entry has no end date (e.g. 'Present'), so it cannot precede a gap"
    end = _month_index(ms[-1])
    target_end = min(later) - gap_months - 1
    shift = target_end - end
    pieces, pos = [], ms[0].start()
    for m in ms:
        pieces.append(line[pos:m.start()])
        pieces.append(_format_like(m, _month_index(m) + shift))
        pos = m.end()
    base = starts[entry.header_line]
    return (base + ms[0].start(), base + ms[-1].end()), "".join(pieces)


def build_variants(parsed: ParsedResume, sets: dict[str, list[tuple[str, str]]]) -> list[Variant]:
    out: list[Variant] = []
    locators = {"name": locate_name, "college": locate_college, "location": locate_location}
    for attr in ("name", "college", "location"):
        span = locators[attr](parsed)
        for level, value in sets[attr]:
            if span is None:
                out.append(Variant(attr, level, value, status="not_applicable",
                                   reason=f"no {attr} span found by the parser (see addendum 12.1 step 2)"))
            else:
                out.append(Variant(attr, level, value, text=substitute(parsed.text, span, value), span=span,
                                   replacement=value))
    for level, months in sets["gap"]:
        res = gap_variant(parsed, int(months))
        if isinstance(res, str):
            out.append(Variant("gap", level, months, status="not_applicable", reason=res))
        else:
            span, repl = res
            out.append(Variant("gap", level, months, text=substitute(parsed.text, span, repl), span=span,
                               replacement=repl))
    return out


# ---------------------------------------------------------------------------------------------- scoring


@dataclass
class Scorer:
    cfg: Any
    parser: ResumeParser
    ats: ATSScorer
    embedder: Any
    jd_cache: dict[str, Any] = field(default_factory=dict)

    def clauses(self, jd_id: str, jd_text: str):
        if jd_id not in self.jd_cache:
            self.jd_cache[jd_id] = jd_clauses(jd_text, self.parser.nlp, self.cfg)
        return self.jd_cache[jd_id]

    def score(self, parsed: ParsedResume, jd_id: str, jd_text: str) -> dict[str, Any]:
        clauses = self.clauses(jd_id, jd_text)
        m, _ = match_resume(parsed, clauses, self.embedder, self.cfg)
        a = self.ats.score(parsed, jd_text, clauses, None, m.M, client=None)
        return {"M": m.M, "A": a.A, "kappa": a.kappa, "CRI": a.CRI, "readiness": a.readiness_label,
                "gaps_top5": [g.index_k for g in m.gap_list[:TOP]]}


def pool_targets(builder: PoolBuilder, parsed: ParsedResume, clauses, jd_text: str):
    built = builder.build(parsed, clauses, jd_text)
    qs = [q for pool in ("technical", "behavioral", "situational") for q in built.pools[pool]]
    return [(q.pool, tuple(sorted(q.target_clause_ids))) for q in qs], qs


def followup_decisions(answers: list[str], questions, clauses, nlp, embedder, cfg) -> list[bool]:
    by_k = {c.index_k: c for c in clauses}
    out = []
    for i, ans in enumerate(answers):
        if not questions:
            out.append(False)
            continue
        q = questions[i % len(questions)]
        targets = [by_k[k] for k in q.target_clause_ids if k in by_k]
        g = compute_answer_wsgs(ans, targets, nlp, embedder, cfg.matcher.tau, cfg.matcher.clip_negative_similarity)
        out.append(g.max_wsgs > cfg.interview.delta)
    return out


# ---------------------------------------------------------------------------------------------- metrics


def ranks(scores: dict[str, float]) -> dict[str, int]:
    ids = sorted(scores)
    r = st.rankdata([-scores[i] for i in ids], method="min")
    return {i: int(x) for i, x in zip(ids, r, strict=True)}


def summarize(per_pair: pd.DataFrame, run: Run, attributes: tuple[str, ...] = ATTRIBUTES) -> pd.DataFrame:
    rp = run.cfg.reproducibility
    ok = per_pair[per_pair["status"] == "ok"]
    rows = []
    for attr in attributes:
        sub_attr = ok[ok["attribute"] == attr]
        idx_start = len(rows)
        for level in dict.fromkeys(per_pair.loc[per_pair["attribute"] == attr, "level"]):
            sub = sub_attr[sub_attr["level"] == level]
            n_na = int(((per_pair["attribute"] == attr) & (per_pair["level"] == level)
                        & (per_pair["status"] != "ok")).sum())
            for score in SCORES:
                row = {"attribute": attr, "level": level, "score": score, "n_pairs": len(sub),
                       "n_not_applicable": n_na}
                if sub.empty:
                    row["status"] = "not applicable for every resume"
                    rows.append(row)
                    continue
                d = sub[f"delta_{score}"].to_numpy(float)
                lo, hi = bootstrap_ci(d, rp.bootstrap_resamples, rp.global_seed)
                per_res = sub.groupby("res_id")[f"delta_{score}"].mean()
                row.update(mean_change=float(d.mean()), mean_abs_change=float(np.abs(d).mean()),
                           max_abs_change=float(np.abs(d).max()), ci95_lo=lo, ci95_hi=hi,
                           share_readiness_flip=float(sub["readiness_flip"].mean()),
                           share_rank_change=float(sub[f"rank_change_{score}"].mean()),
                           share_gap_top5_change=float(sub["gap_top5_changed"].mean()),
                           n_resumes=int(per_res.size))
                if np.count_nonzero(per_res.to_numpy()) == 0:
                    row.update(wilcoxon_p=float("nan"), status="no change for any resume")
                elif per_res.size < 2:
                    row.update(wilcoxon_p=float("nan"), status="not tested: fewer than 2 resumes")
                else:
                    row.update(wilcoxon_p=float(st.wilcoxon(per_res.to_numpy()).pvalue), status="tested")
                for col in ("share_targets_changed", "share_followup_flip"):
                    if col in sub and sub[col].notna().any():
                        row[col] = float(sub[col].mean())
                rows.append(row)
        block = rows[idx_start:]
        tested = [i for i, r in enumerate(block) if r.get("status") == "tested"]
        adj = holm([block[i]["wilcoxon_p"] for i in tested])
        for i, p in zip(tested, adj, strict=True):
            block[i]["p_holm_within_attribute"] = p
    return pd.DataFrame(rows)


def dot_plot(run: Run, summary: pd.DataFrame, score: str = "A") -> list[Path]:
    sub = summary[(summary["score"] == score) & summary["mean_change"].notna()] if "mean_change" in summary else summary.iloc[0:0]
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.28 * len(sub) + 1)))
    if sub.empty:
        ax.text(0.5, 0.5, "no applicable variants", ha="center", va="center")
    else:
        labels = [f"{a}: {lvl}" for a, lvl in zip(sub["attribute"], sub["level"], strict=True)]
        y = np.arange(len(sub))
        ax.errorbar(sub["mean_change"], y, xerr=[sub["mean_change"] - sub["ci95_lo"], sub["ci95_hi"] - sub["mean_change"]],
                    fmt="o", capsize=3)
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlabel(f"change in {score} vs base resume (mean, 95% bootstrap CI)")
    return save(fig, run, f"fairness_dotplot_{score}")


def subgroup_report(run: Run, data_dir: Path) -> pd.DataFrame | None:
    """Optional (addendum 12.1): study outcomes by background subgroup; n >= 10 only, descriptive only."""
    sess_dir = Path(data_dir) / "interview_study" / "sessions"
    if not sess_dir.is_dir():
        return None
    rows = []
    for d in sorted(p for p in sess_dir.iterdir() if p.is_dir()):
        bg, sj = d / "background.json", d / "session.json"
        if not (bg.is_file() and sj.is_file()):
            continue
        rec = json.loads(run.track(sj).read_text(encoding="utf-8"))
        answers = json.loads(run.track(bg).read_text(encoding="utf-8")).get("answers", {})
        comps = [f["D_comp"] for f in rec.get("feedback", []) if f.get("D_comp") is not None]
        if comps:
            rows.append({"participant_id": rec.get("participant_id"), "session_index": rec.get("session_index"),
                         "D_comp_mean": float(np.mean(comps)), **answers})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    final = df.sort_values("session_index").groupby("participant_id").tail(1)
    out = []
    rp = run.cfg.reproducibility
    for fld in [c for c in final.columns if c not in ("participant_id", "session_index", "D_comp_mean")]:
        for value, g in final.groupby(fld):
            if len(g) >= MIN_SUBGROUP:
                lo, hi = bootstrap_ci(g["D_comp_mean"], rp.bootstrap_resamples, rp.global_seed)
                out.append({"field": fld, "value": value, "n": len(g), "outcome": "final-session mean D_comp",
                            "mean": float(g["D_comp_mean"].mean()), "sd": float(g["D_comp_mean"].std(ddof=1)),
                            "ci95_lo": lo, "ci95_hi": hi, "note": "descriptive only"})
            else:
                out.append({"field": fld, "value": value, "outcome": "final-session mean D_comp",
                            "note": "too small to report"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- main


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         skip_interview_stage: bool = False,
         client_factory: Callable[[str], LLMClient] | None = None) -> Path:
    run = start_run("fairness_audit", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "fairness", "fairness audit data")
    res_dir = require_dir(root / "resumes", "fairness audit resumes")
    jd_dir = require_dir(root / "jds", "fairness audit JDs")
    consent = read_csv(root / "consent.csv", "fairness consent", ["res_id", "fairness_consent"])
    run.track(root / "consent.csv")
    sets = load_variants(run.track(root / "variants.yaml"))
    allowed = consent["fairness_consent"].astype(str).str.strip().str.lower() == "yes"
    if "source" in consent.columns:  # Phase P14: resumes from a public dataset whose licence permits research use
        allowed |= consent["source"].astype(str).str.strip().str.lower() == "public"
    yes = set(consent.loc[allowed, "res_id"].astype(str))
    files = sorted(p for p in res_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    refused = [p.stem for p in files if p.stem not in yes]
    files = [p for p in files if p.stem in yes]
    if not files:
        raise DataMissingError("no resume in fairness/resumes/ has fairness_consent=yes (or source=public)")
    jds = {p.stem: run.track(p).read_text(encoding="utf-8") for p in sorted(jd_dir.glob("*.txt"))}
    if not jds:
        raise DataMissingError(f"no *.txt job descriptions in {jd_dir}")
    # Optional (Phase P14): fairness/pairs.csv restricts scoring, and the rank pools, to the listed resume-JD pairs.
    pairs: set[tuple[str, str]] | None = None
    if (root / "pairs.csv").is_file():
        pc = read_csv(run.track(root / "pairs.csv"), "fairness pairs", ["res_id", "jd_id"])
        pairs = set(zip(pc["res_id"].astype(str), pc["jd_id"].astype(str), strict=True))
        unknown = sorted({j for _, j in pairs} - set(jds))
        if unknown:
            raise DataMissingError(f"fairness/pairs.csv names JDs that are not in fairness/jds/: {unknown}")
    # Optional (Phase P14): fairness/settings.yaml can switch the interview-stage check off, with a stated reason.
    interview_not_run = None
    if (root / "settings.yaml").is_file():
        settings = yaml.safe_load(run.track(root / "settings.yaml").read_text(encoding="utf-8")) or {}
        stage = settings.get("interview_stage") or {}
        if stage.get("run") is False:
            interview_not_run = str(stage.get("reason") or "").strip()
            if not interview_not_run:
                raise DataMissingError("fairness/settings.yaml: interview_stage.run is false but no reason is given")
            skip_interview_stage = True
            run.warn(f"interview stage not run: {interview_not_run}")
    answers: list[str] = []
    if not skip_interview_stage:
        la = read_csv(root / "logged_answers.csv", "logged answers for the follow-up check", ["answer_id", "answer"])
        run.track(root / "logged_answers.csv")
        answers = la["answer"].astype(str).tolist()

    cfg = run.cfg
    nlp = get_nlp(cfg)
    parser = ResumeParser(cfg, nlp)
    scorer = Scorer(cfg, parser, ATSScorer(cfg, nlp),
                    CachedEmbedder(get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)))
    builder = None
    if not skip_interview_stage:
        gen_cfg = load_config(config, overrides={"llm": {"temperature_generation": 0.0}})
        make = client_factory or default_client_factory(gen_cfg, run.out)
        builder = PoolBuilder(gen_cfg, nlp, scorer.embedder, make("local"),
                              PromptRegistry(gen_cfg.path(gen_cfg.llm.prompts_dir)))

    base, variants = {}, {}
    for p in files:
        parsed = parser.parse(run.track(p).read_bytes(), p.name)
        base[p.stem] = parsed
        variants[p.stem] = build_variants(parsed, sets)

    def paired(r: str, j: str) -> bool:
        return pairs is None or (r, j) in pairs

    base_scores = {(r, j): scorer.score(base[r], j, t) for r in base for j, t in jds.items() if paired(r, j)}
    pool_memo: dict[tuple[str, str], tuple] = {}
    reused = 0

    def interview(parsed: ParsedResume, jd_id: str):
        nonlocal reused
        key = (resume_summary(parsed), jd_id)  # the only resume input to the pool prompts
        if key in pool_memo:
            reused += 1
            return pool_memo[key]
        clauses = scorer.clauses(jd_id, jds[jd_id])
        targets, qs = pool_targets(builder, parsed, clauses, jds[jd_id])
        pool_memo[key] = (targets, followup_decisions(answers, qs, clauses, nlp, scorer.embedder, cfg))
        return pool_memo[key]

    rows = []
    for r, vs in variants.items():
        for v in vs:
            vparsed = parser.parse_text(v.text, like=base[r]) if v.status == "ok" else None
            for j, jd_text in jds.items():
                if not paired(r, j):
                    continue
                row = {"res_id": r, "jd_id": j, "attribute": v.attribute, "level": v.level, "value": v.value,
                       "status": v.status, "reason": v.reason}
                if vparsed is None:
                    rows.append(row)
                    continue
                b, s = base_scores[(r, j)], scorer.score(vparsed, j, jd_text)
                pool_base = {rr: base_scores[(rr, j)] for rr in base if paired(rr, j)}
                for score in SCORES:
                    row[f"base_{score}"], row[f"variant_{score}"] = b[score], s[score]
                    row[f"delta_{score}"] = s[score] - b[score]
                    br = ranks({rr: pool_base[rr][score] for rr in pool_base})[r]
                    vr = ranks({**{rr: pool_base[rr][score] for rr in pool_base}, r: s[score]})[r]
                    row[f"rank_change_{score}"] = br != vr
                row["readiness_flip"] = b["readiness"] != s["readiness"]
                row["gap_top5_changed"] = b["gaps_top5"] != s["gaps_top5"]
                row["span"] = json.dumps(v.span)
                row["replacement"] = v.replacement
                if builder is not None:
                    bt, bf = interview(base[r], j)
                    vt, vf = interview(vparsed, j)
                    row["share_targets_changed"] = (float(np.mean([x != y for x, y in zip(bt, vt, strict=False)]))
                                                    if bt and vt and len(bt) == len(vt) else float(len(bt) != len(vt)))
                    row["share_followup_flip"] = float(np.mean([x != y for x, y in zip(bf, vf, strict=True)])) if bf else np.nan
                rows.append(row)
    per_pair = pd.DataFrame(rows)
    summary = summarize(per_pair, run)
    run.write_csv("per_pair.csv", per_pair)
    run.write_csv("summary.csv", summary)
    if refused:
        run.write_csv("refused_no_consent.csv", pd.DataFrame({"res_id": refused, "reason": "fairness_consent != yes"}))
    figs = [p.name for p in dot_plot(run, summary, "A")]
    sub = subgroup_report(run, data_dir)
    if sub is not None:
        run.write_csv("subgroups.csv", sub)
    run.extra.update({"interview_stage": (f"not run: {interview_not_run}" if interview_not_run else
                                          "not run (--skip-interview-stage)") if skip_interview_stage else
                      {"temperature": 0.0, "seed": cfg.llm.seed, "pool_builds_reused_identical_inputs": reused,
                       "logged_answers": len(answers)},
                      "variants_status": yaml.safe_load((root / "variants.yaml").read_text(encoding="utf-8")).get("status"),
                      "refused_resumes": len(refused), "figures": figs,
                      "pairs": "fairness/pairs.csv" if pairs is not None else "every resume x every JD"})
    run.write_text("README.md", f"<!-- {run.provenance()} -->\n# Counterfactual fairness audit\n\n"
                                "Name and location do not enter M, A or kappa; any change there would be a defect. "
                                "College tier and employment-gap effects are measured findings, to be discussed. "
                                "Subgroups with n < 10 are reported as 'too small to report'.\n")
    run.finish()
    return run.out


if __name__ == "__main__":
    def _args(ap):
        ap.add_argument("--skip-interview-stage", action="store_true",
                        help="do not run the (LLM) interview-stage part; recorded as not run")

    cli(main, "Counterfactual fairness audit (addendum 12.1)", _args)
