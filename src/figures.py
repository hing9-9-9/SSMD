# Description: Generates reported-result figures from consolidated result CSV files.
# Input: results/internal/summary.csv, results/ablation/summary.csv, and results/type_a_gap/summary.csv.
# Output: PDF and PNG figures under results/figures.
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from paths import ABLATION_DIR, FACTORIAL_DIR, FIGURES_DIR, INTERNAL_RESULTS_DIR, TYPE_A_GAP_DIR


plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})


def fmt_k(x, _pos):
    return f"{x / 1000:.0f}k"


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)


def save_frontier(fig):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGURES_DIR / "baseline_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def submission_frontier():
    source = pd.read_csv(INTERNAL_RESULTS_DIR / "summary.csv")
    source = source[source["source_table"].isin([
        "internal_summary",
        "internal_baseline_summary",
    ])].copy()
    # Paper naming protocol: Family_Objective_Modifier (see configs.PAPER_MODEL_NAMES).
    names = {
        "A_BCE_G0": "TP_BCE_G0",
        "A_Focal_G0": "TP_F20_G0",
        "A_Focal_G2": "TP_F20_G2",
        "HistoryMean": "HistMean",
        "LASSO_two_part": "Lasso",
    }
    rows = []
    for config_id, display_name in names.items():
        match = source[source["config_id"] == config_id]
        if match.empty:
            continue
        row = match.iloc[0].to_dict()
        row["display_name"] = display_name
        rows.append(row)
    df = pd.DataFrame(rows)
    styles = {
        "TP_BCE_G0": {"marker": "o", "face": "#D55E00", "edge": "white"},
        "TP_F20_G0": {"marker": "o", "face": "#0072B2", "edge": "white"},
        "TP_F20_G2": {"marker": "o", "face": "#009E73", "edge": "white"},
        "HistMean": {"marker": "X", "face": "#4D4D4D", "edge": "white"},
        "Lasso": {"marker": "s", "face": "#56B4E9", "edge": "white"},
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    legend_handles = []
    legend_labels = []
    for _, row in df.iterrows():
        name = row["display_name"]
        style = styles[name]
        handle = ax.scatter(
            row["overall_crps_mean"],
            row["A_aw_auc_mean"],
            s=style.get("size", 86),
            marker=style["marker"],
            facecolors=style["face"],
            edgecolors=style.get("edge", "white"),
            linewidth=style.get("linewidth", 0.8),
            zorder=3,
        )
        legend_handles.append(handle)
        legend_labels.append(name)
    anchors = df[df["display_name"].isin(["TP_BCE_G0", "TP_F20_G0", "TP_F20_G2"])].sort_values(
        "overall_crps_mean", ascending=False
    )
    ax.plot(anchors["overall_crps_mean"], anchors["A_aw_auc_mean"], color="#6b86a5", linestyle="--", linewidth=1.4, zorder=2)
    ax.set_xlabel("Overall CRPS (lower is better)")
    ax.set_ylabel("Type A amount-weighted AUC\n(higher is better)")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
    ax.set_xlim(90_000, 215_000)
    ax.set_ylim(0.80, 0.92)
    ax.grid(True, alpha=0.25)
    ax.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=5,
        frameon=False,
        columnspacing=1.4,
        handletextpad=0.4,
        borderaxespad=0,
        fontsize=8,
        markerscale=0.9,
    )
    save_frontier(fig)


def two_part_tradeoff():
    df = pd.read_csv(ABLATION_DIR / "summary.csv")
    df = df[df["source_table"] == "ablation_summary"].copy()
    df = df[df["config_id"].isin(["TP_BCE_G0", "TP_Focal_G0", "OS_Tweedie_G0"])].copy()
    labels = {"TP_BCE_G0": "TP_BCE_G0", "TP_Focal_G0": "TP_F20_G0", "OS_Tweedie_G0": "Tweedie"}
    colors = {"TP_BCE_G0": "#b75a3c", "TP_Focal_G0": "#1f5a88", "OS_Tweedie_G0": "#6f9d70"}
    offsets = {"TP_BCE_G0": (-10, 18), "TP_Focal_G0": (8, 18), "OS_Tweedie_G0": (8, 14)}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for _, row in df.iterrows():
        cid = row["config_id"]
        ax.scatter(row["overall_auc_roc_mean"], row["overall_tweedie_dev_mean"], s=85, color=colors[cid], edgecolor="white", linewidth=0.8, zorder=3)
        dx, dy = offsets.get(cid, (8, 5))
        ax.annotate(labels[cid], (row["overall_auc_roc_mean"], row["overall_tweedie_dev_mean"]), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left", va="center")
    # Calibrated focal two-part point from the factorial bundle, if available.
    factorial_summary = FACTORIAL_DIR / "summary.csv"
    if factorial_summary.exists():
        fact = pd.read_csv(factorial_summary)
        cal = fact[fact["config_id"] == "G20_V0_iso"]
        if not cal.empty:
            x = float(cal["overall_auc_roc_mean"].iloc[0])
            y = float(cal["overall_tweedie_dev_mean"].iloc[0])
            ax.scatter(x, y, s=95, marker="D", color="#1f5a88", edgecolor="white", linewidth=0.8, zorder=4)
            ax.annotate("TP_F20i_G1", (x, y), xytext=(8, -16), textcoords="offset points", ha="left", va="center")
    ax.set_title("Two-Part and One-Stage Amount Trade-off")
    ax.set_xlabel("Overall AUC-ROC (higher is better)")
    ax.set_ylabel("Overall Tweedie deviance (lower is better)")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0.8795, 0.8915)
    ax.set_ylim(900, 1700)
    save(fig, "two_part_one_stage_tradeoff.png")


def type_a_gap():
    df = pd.read_csv(TYPE_A_GAP_DIR / "summary.csv")
    df = df[df["source_table"] == "type_a_gap_summary"].copy()
    # G1T/G1F merge into G1/G2 (identical before thresholding); show the merged pair.
    keep = ["A_Focal_G1", "A_Focal_G2"]
    df = df[df["config_id"].isin(keep)].copy()
    df["config_id"] = pd.Categorical(df["config_id"], keep, ordered=True)
    df = df.sort_values("config_id")
    paper_names = {"A_Focal_G1": "TP_F20_G1", "A_Focal_G2": "TP_F20_G2"}
    labels = [paper_names.get(v, v) for v in df["config_id"].astype(str)]
    y = list(df["recall_gap_high_minus_low"])
    err_lo = list(df["recall_gap_high_minus_low"] - df["recall_gap_ci_lower"])
    err_hi = list(df["recall_gap_ci_upper"] - df["recall_gap_high_minus_low"])
    colors = ["#c75d3b"] * len(y)

    # Calibrated factorial cell: the only configuration with a Holm-significant
    # gap reduction. Mean and seed-step bootstrap CI over the 39 factorial cells.
    factorial_detail = FACTORIAL_DIR / "detail.csv"
    if factorial_detail.exists():
        fact = pd.read_csv(factorial_detail)
        cell = fact[fact["config_id"] == "G05_V0_iso"]["type_a_low_high_recall_gap"].dropna()
        if len(cell) > 1:
            import numpy as np
            rng = np.random.RandomState(42)
            vals = cell.to_numpy(dtype=float)
            boot = np.array([
                vals[rng.randint(0, len(vals), len(vals))].mean() for _ in range(2000)
            ])
            mean_gap = float(vals.mean())
            y.append(mean_gap)
            err_lo.append(mean_gap - float(np.percentile(boot, 2.5)))
            err_hi.append(float(np.percentile(boot, 97.5)) - mean_gap)
            labels.append("TP_F05i_G1")
            colors.append("#1f5a88")

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(range(len(y)), y, color=colors, width=0.72, yerr=[err_lo, err_hi], error_kw={"elinewidth": 1, "capsize": 3, "capthick": 1})
    for i, val in enumerate(y):
        ax.text(i, val + 0.011, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("Type A Low-Amount Detection Gap")
    ax.set_ylabel("High-minus-low recall gap")
    ax.set_xticks(range(len(y)))
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, 0.30)
    ax.grid(True, axis="y", alpha=0.25)
    save(fig, "type_a_gap.png")


def main():
    import argparse
    argparse.ArgumentParser(description="Generate reported-result figures from consolidated result CSVs.").parse_args()
    submission_frontier()
    two_part_tradeoff()
    type_a_gap()


if __name__ == "__main__":
    main()
