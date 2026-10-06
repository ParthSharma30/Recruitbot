"""LaTeX tables for the paper (spec 15.9), emitted directly from results/{run_id}/ — no manual number entry.
The first line of every table is the provenance comment ``% generated from run_id=..., commit=...``.
IEEE-style ``tabular`` (booktabs rules). Only tables whose source results exist are written."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .common import DataMissingError, Run, cli, read_results_csv, start_run
from .manifest import git_commit


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def with_ci(v, lo, hi) -> str:
    return f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]"


def tabular(run: Run, caption: str, label: str, header: list[str], rows: list[list[str]]) -> str:
    cols = "l" + "c" * (len(header) - 1)
    lines = [f"% generated from run_id={run.run_id}, commit={git_commit()}",
             r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def table_matching(run: Run, df: pd.DataFrame) -> str:
    metrics = ["ndcg@1", "ndcg@3", "ndcg@5", "spearman_fisher_z"]
    rows = []
    for system in dict.fromkeys(df["system"]):
        sub = df[df["system"] == system].set_index("metric")
        rows.append([fmt(system)] + [with_ci(sub.loc[m, "value"], sub.loc[m, "ci95_lo"], sub.loc[m, "ci95_hi"])
                                     if m in sub.index else "--" for m in metrics])
    return tabular(run, "Semantic matching: NDCG and Spearman $\\rho$ (Fisher $z$) with 95\\% bootstrap CIs over JDs.",
                   "tab:matching", ["System", "NDCG@1", "NDCG@3", "NDCG@5", r"$\rho$"], rows)


def table_ner(run: Run, per: pd.DataFrame, avgs: pd.DataFrame) -> str:
    rows = [[fmt(r.label), fmt(r.precision), fmt(r.recall), fmt(r.f1), str(int(r.support))] for r in per.itertuples()]
    rows += [[fmt(r.average), fmt(r.precision), fmt(r.recall), fmt(r.f1), "--"] for r in avgs.itertuples()]
    return tabular(run, "NER exact-span results on this dataset (micro, macro and weighted averages labelled).",
                   "tab:ner", ["Label", "P", "R", "F1", "Support"], rows)


def table_tests(run: Run, df: pd.DataFrame, key: str, caption: str, label: str) -> str:
    rows = []
    for r in df.to_dict("records"):
        ci = r.get("ci95_mean_diff")
        rows.append([fmt(r[key]), fmt(r.get("test")), fmt(r.get("mean_diff")), fmt(ci) if isinstance(ci, str) else "--",
                     fmt(r.get("p")), f"{fmt(r.get('effect_name'))}={fmt(r.get('effect'))}"])
    return tabular(run, caption, label, ["Measure", "Test", "Mean diff.", "95\\% CI", "$p$", "Effect"], rows)


def _role(r: dict) -> str:
    label = r.get("role_label")
    role = "primary" if r["primary"] else "secondary"
    return f"{role} ({label})" if isinstance(label, str) and label else role


def _effect(r: dict) -> str:
    text = f"{fmt(r.get('effect_name'))}={fmt(r.get('effect'))}"
    target = r.get("target")
    if target is not None and not pd.isna(target):  # validation estimate (P13.1): 95% CI against the stated target
        text += rf" [{fmt(r.get('ci95_lo'))}, {fmt(r.get('ci95_hi'))}], target $\geq$ {fmt(target)}"
    return text


def table_hypotheses(run: Run, df: pd.DataFrame) -> str:
    rows = [[fmt(r["id"]), fmt(_role(r)), fmt(r.get("test")), fmt(r.get("p")), fmt(r.get("p_holm")), _effect(r),
             fmt(r.get("mde_at_80pct_power"))]
            for r in df.to_dict("records")]
    return tabular(run, "Pre-declared hypotheses (Holm--Bonferroni over the primary hypotheses only; H4 is a validation "
                        "estimate with a 95\\% CI against its target, without a significance test).", "tab:hypotheses",
                   ["H", "Role", "Test", "$p$", "$p_{Holm}$", "Effect", "MDE (80\\%)"], rows)


def table_fairness(run: Run, df: pd.DataFrame) -> str:
    rows = []
    for r in df.to_dict("records"):
        rows.append([fmt(r["attribute"]), fmt(r["level"]), fmt(r["score"]), str(r.get("n_pairs", "--")),
                     fmt(r.get("mean_abs_change")), fmt(r.get("max_abs_change")),
                     fmt(r.get("share_readiness_flip")), fmt(r.get("share_rank_change")),
                     fmt(r.get("p_holm_within_attribute")) if r.get("status") == "tested" else fmt(r.get("status"))])
    return tabular(run, "Counterfactual fairness audit: change vs the base resume per attribute level "
                   "(Holm-corrected Wilcoxon within each attribute).", "tab:fairness",
                   ["Attribute", "Level", "Score", "Pairs", r"Mean |$\Delta$|", r"Max |$\Delta$|", "Label flip",
                    "Rank change", "$p_{Holm}$ / status"], rows)


def table_simple(run: Run, df: pd.DataFrame, caption: str, label: str, cols: list[str]) -> str:
    rows = [[fmt(r.get(c)) for c in cols] for r in df.to_dict("records")]
    return tabular(run, caption, label, [fmt(c) for c in cols], rows)


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    if run_id is None:
        raise DataMissingError("make_paper_tables needs --run-id of a run whose analyses already ran")
    run = start_run("paper_tables", data_dir, results_dir, run_id, config)
    base = Path(results_dir) / run.run_id

    def load(rel: str) -> pd.DataFrame | None:
        p = base / rel
        if not p.is_file():
            return None
        run.track(p)
        return read_results_csv(p)

    written = []

    def emit(name: str, text: str) -> None:
        run.write_text(f"{name}.tex", text)
        written.append(name)

    if (m := load("matching_eval/summary.csv")) is not None:
        emit("matching", table_matching(run, m))
    per, avgs = load("ner_eval/ner_per_label.csv"), load("ner_eval/ner_averages.csv")
    if per is not None and avgs is not None:
        emit("ner", table_ner(run, per, avgs))
    if (t := load("ats_eval/paired_tests.csv")) is not None:
        emit("resume_study", table_tests(run, t, "metric", "Resume study: post vs pre (paired). The change in A is "
                                         "partly endogenous; recruiter ratings are the independent measure.", "tab:ats"))
    if (t := load("interview_eval/gain_tests.csv")) is not None:
        emit("interview_gains", table_tests(run, t, "gain", "Interview study: gains, treatment vs control.",
                                            "tab:interview"))
    if (t := load("interview_eval/formula_vs_human.csv")) is not None:
        emit("formula_vs_human", table_simple(run, t, "Formula vs human ratings.", "tab:agreement",
                                              ["dimension", "n", "spearman", "icc2_1", "quadratic_weighted_kappa"]))
    if (t := load("llm_reliability/repeated_run_stability.csv")) is not None:
        emit("llm_reliability", table_simple(run, t, "STAR extraction stability across 5 runs (per model "
                                             "configuration; never pooled).", "tab:reliability",
                                             ["model_config", "n_answers", "mean_sd_scs", "span_agreement_all_components",
                                              "icc2_1_scs_across_runs"]))
    if (t := load("fairness_audit/summary.csv")) is not None:
        emit("fairness", table_fairness(run, t))
    if (t := load("sus/sus_summary.csv")) is not None:
        emit("sus", table_simple(run, t, "System Usability Scale.", "tab:sus", ["group", "n", "mean", "sd", "median"]))
    if (t := load("stats/hypotheses_results.csv")) is not None:
        emit("hypotheses", table_hypotheses(run, t))
    if not written:
        raise DataMissingError(f"no analysis outputs found under {base}; run the analyses first")
    run.write_json("tables.json", written)
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "LaTeX tables from results (spec 15.9)")
