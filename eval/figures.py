"""Figures (spec 15.9): per-participant trajectories with the group mean ± 95% CI band (treatment vs control),
NDCG bar charts with CI error bars, and sensitivity curves. Every figure is saved as PDF and PNG with the run ID
embedded in its metadata. Only figures whose source results exist are drawn; if none exist the script fails."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import DataMissingError, Run, cli, read_results_csv, start_run  # noqa: E402
from .stats import bootstrap_ci  # noqa: E402

COLORS = {"treatment": "#4f46e5", "control": "#d97706"}


def save(fig, run: Run, name: str) -> list[Path]:
    meta_pdf = {"Title": name, "Subject": run.provenance(), "Keywords": f"run_id={run.run_id}"}
    meta_png = {"Title": name, "Description": run.provenance()}
    paths = [run.out / f"{name}.pdf", run.out / f"{name}.png"]
    fig.savefig(paths[0], metadata=meta_pdf, bbox_inches="tight")
    fig.savefig(paths[1], metadata=meta_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return paths


def trajectories(run: Run, traj: pd.DataFrame, metric: str = "D_comp") -> list[Path]:
    fig, ax = plt.subplots(figsize=(6, 4))
    rp = run.cfg.reproducibility
    for cond, sub in traj.groupby("condition"):
        color = COLORS.get(str(cond), "gray")
        for _, p in sub.groupby("participant_id"):
            p = p.sort_values("session_index")
            ax.plot(p["session_index"], p[metric], color=color, alpha=0.25, linewidth=0.8)
        xs, means, los, his = [], [], [], []
        for s, g in sub.groupby("session_index"):
            vals = g[metric].dropna().to_numpy()
            if vals.size == 0:
                continue
            xs.append(s)
            means.append(vals.mean())
            lo, hi = bootstrap_ci(vals, rp.bootstrap_resamples, rp.global_seed) if vals.size > 1 else (vals[0], vals[0])
            los.append(lo)
            his.append(hi)
        ax.plot(xs, means, color=color, linewidth=2.2, label=f"{cond} (mean)")
        ax.fill_between(xs, los, his, color=color, alpha=0.18, label=f"{cond} 95% CI")
    ax.set_xlabel("session")
    ax.set_ylabel(metric)
    ax.set_xticks(sorted(traj["session_index"].unique()))
    ax.legend(fontsize=8)
    return save(fig, run, f"trajectories_{metric}")


def ndcg_bars(run: Run, summary: pd.DataFrame) -> list[Path]:
    sub = summary[summary["metric"].str.startswith("ndcg@")]
    systems = list(dict.fromkeys(sub["system"]))
    metrics = list(dict.fromkeys(sub["metric"]))
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        rows = sub[sub["metric"] == m].set_index("system").loc[systems]
        x = np.arange(len(systems)) + i * width
        err = np.vstack([rows["value"] - rows["ci95_lo"], rows["ci95_hi"] - rows["value"]])
        ax.bar(x, rows["value"], width, yerr=err, capsize=3, label=m)
    ax.set_xticks(np.arange(len(systems)) + width * (len(metrics) - 1) / 2, systems, rotation=20)
    ax.set_ylabel("NDCG (95% bootstrap CI over JDs)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    return save(fig, run, "ndcg_by_system")


def sensitivity_curves(run: Run, sens: pd.DataFrame) -> list[Path]:
    numeric = sens[sens["parameter"].isin(["alpha", "lambda", "beta", "tau", "gamma", "delta"])].copy()
    numeric = numeric[pd.to_numeric(numeric["value"], errors="coerce").notna()]
    numeric["value"] = numeric["value"].astype(float)
    params = list(dict.fromkeys(numeric["parameter"]))
    fig, axes = plt.subplots(1, len(params), figsize=(3 * len(params), 3), squeeze=False)
    for ax, p in zip(axes[0], params, strict=True):
        sub = numeric[numeric["parameter"] == p].sort_values("value")
        cols = [c for c in ("ndcg@5", "kendall_tau_vs_default", "gap_top5_jaccard_vs_default", "share_high_readiness",
                            "followup_trigger_rate") if c in sub and sub[c].notna().any()]
        for c in cols:
            ax.plot(sub["value"], sub[c], marker="o", label=c)
        default = sub[sub["is_default"].astype(str) == "True"]["value"]
        for d in default:
            ax.axvline(d, color="gray", linestyle=":", linewidth=1)
        ax.set_title(p)
        ax.set_ylim(-0.05, 1.05)
    axes[0][0].legend(fontsize=6)
    return save(fig, run, "sensitivity_curves")


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None) -> Path:
    if run_id is None:
        raise DataMissingError("figures needs --run-id of a run whose analyses already ran")
    run = start_run("figures", data_dir, results_dir, run_id, config)
    base = Path(results_dir) / run.run_id
    made: list[Path] = []
    sources = {"interview_eval/trajectories.csv": lambda df: trajectories(run, df),
               "matching_eval/summary.csv": lambda df: ndcg_bars(run, df),
               "sensitivity/sensitivity.csv": lambda df: sensitivity_curves(run, df)}
    for rel, draw in sources.items():
        p = base / rel
        if p.is_file():
            run.track(p)
            made += draw(read_results_csv(p))
    if not made:
        raise DataMissingError(f"no analysis outputs found under {base}; run the analyses first")
    run.write_json("figures.json", [str(p.name) for p in made])
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "Figures (spec 15.9)")
