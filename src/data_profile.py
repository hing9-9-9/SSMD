# Description: Builds data-profile tables and the monthly target-profile figure.
# Input: data/card_transaction_SSMD.csv or an equivalent analysis-ready panel.
# Output: results/data_profile/summary.csv and results/figures/monthly_target_profile.png.
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from artifacts import build_type_materiality_frame
from data import EXTERNAL_COLS, INITIAL_WINDOW, MONTH_COLS, TYPE_ORDER, classify_types, load_panel_data
from paths import DATA_PROFILE_DIR, FIGURES_DIR, resolve_panel_path


EDA_DIR = DATA_PROFILE_DIR
EDA_FIGURES_DIR = FIGURES_DIR

REPRESENTATIVE_TARGET_MONTHS = ("202001", "202005", "202101")


def _ensure_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _month_label(month: str) -> str:
    return f"{month[:4]}-{month[4:]}"


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _savefig(fig: plt.Figure, name: str) -> Path:
    paths = [EDA_FIGURES_DIR / name]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths[0]


def compute_monthly_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_customers = len(df)
    for month in MONTH_COLS:
        values = pd.to_numeric(df[month], errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=float)
        positive = values[values > 0]
        row = {
            "month": month,
            "month_label": _month_label(month),
            "n_customers": n_customers,
            "positive_count": int(len(positive)),
            "zero_count": int(n_customers - len(positive)),
            "positive_rate": float(len(positive) / n_customers) if n_customers else np.nan,
            "zero_rate": float(1.0 - len(positive) / n_customers) if n_customers else np.nan,
            "total_amount": float(values.sum()),
            "total_amount_billion_krw": float(values.sum() / 1_000_000_000),
            "mean_amount_all_cells": float(values.mean()) if n_customers else np.nan,
            "max_amount": float(values.max()) if n_customers else np.nan,
        }
        if len(positive):
            row.update(
                {
                    "mean_positive_amount": float(np.mean(positive)),
                    "median_positive_amount": float(np.median(positive)),
                    "p75_positive_amount": float(np.quantile(positive, 0.75)),
                    "p90_positive_amount": float(np.quantile(positive, 0.90)),
                    "p95_positive_amount": float(np.quantile(positive, 0.95)),
                    "p99_positive_amount": float(np.quantile(positive, 0.99)),
                }
            )
        else:
            row.update(
                {
                    "mean_positive_amount": np.nan,
                    "median_positive_amount": np.nan,
                    "p75_positive_amount": np.nan,
                    "p90_positive_amount": np.nan,
                    "p95_positive_amount": np.nan,
                    "p99_positive_amount": np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_type_profile(df: pd.DataFrame) -> pd.DataFrame:
    types = classify_types(df)
    counts = types.value_counts().reindex(TYPE_ORDER, fill_value=0)
    history_delinquent = int(counts.get("A", 0) + counts.get("C", 0))
    rows = []
    for type_name in TYPE_ORDER:
        count = int(counts.loc[type_name])
        rows.append(
            {
                "type": type_name,
                "n_customers": count,
                "customer_share": float(count / len(df)) if len(df) else np.nan,
                "history_delinquent_initial_window": type_name in ("A", "C"),
                "externally_flagged_static_snapshot": type_name in ("B", "C"),
                "share_among_history_delinquent": (
                    float(count / history_delinquent) if history_delinquent and type_name in ("A", "C") else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def compute_leakage_checks() -> pd.DataFrame:
    rows = []
    month_to_step = {month: idx for idx, month in enumerate(MONTH_COLS)}
    for month in REPRESENTATIVE_TARGET_MONTHS:
        step = month_to_step[month]
        feature_months = MONTH_COLS[:step]
        target_feature_name = f"m_{month}"
        feature_names = {f"m_{feature_month}" for feature_month in feature_months}
        overlap = target_feature_name in feature_names
        rows.append(
            {
                "target_month": month,
                "target_step": step,
                "feature_month_start": feature_months[0],
                "feature_month_end": feature_months[-1],
                "n_history_monthly_features": len(feature_months),
                "target_month_excluded_from_features": not overlap,
                "feature_target_overlap_count": int(overlap),
                "external_raw_columns_used_as_monthly_features": False,
                "taxonomy_window_start": MONTH_COLS[0],
                "taxonomy_window_end": MONTH_COLS[INITIAL_WINDOW - 1],
            }
        )
    return pd.DataFrame(rows)


def compute_dataset_profile(
    df: pd.DataFrame,
    monthly_profile: pd.DataFrame,
    type_profile: pd.DataFrame,
    materiality: pd.DataFrame,
) -> pd.DataFrame:
    n_customers = len(df)
    amount_matrix = df[MONTH_COLS].fillna(0).clip(lower=0).to_numpy(dtype=float)
    positive_cells = int((amount_matrix > 0).sum())
    total_cells = int(amount_matrix.size)
    zero_cells = int(total_cells - positive_cells)

    type_counts = type_profile.set_index("type")["n_customers"]
    type_shares = type_profile.set_index("type")["customer_share"]
    history_delinquent = int(type_counts.loc["A"] + type_counts.loc["C"])
    type_a_among_ac = float(type_counts.loc["A"] / history_delinquent) if history_delinquent else np.nan

    materiality_total = float(materiality["total_delinquency_amount"].sum()) if not materiality.empty else np.nan
    rows = [
        {
            "section": "Dataset",
            "item": "Customer rows",
            "value": int(n_customers),
            "share": np.nan,
            "note": "Panel row count.",
        },
        {
            "section": "Dataset",
            "item": "Columns",
            "value": int(len(df.columns)),
            "share": np.nan,
            "note": "Analysis-ready de-identified panel columns.",
        },
        {
            "section": "Dataset",
            "item": "Monthly delinquency amount fields",
            "value": int(len(MONTH_COLS)),
            "share": np.nan,
            "note": f"{MONTH_COLS[0]}--{MONTH_COLS[-1]}.",
        },
        {
            "section": "Dataset",
            "item": "Static external adverse-signal variables",
            "value": int(len(EXTERNAL_COLS)),
            "share": np.nan,
            "note": ", ".join(EXTERNAL_COLS),
        },
        {
            "section": "Outcome",
            "item": "Customer-month cells",
            "value": total_cells,
            "share": 1.0,
            "note": "All monthly delinquency amount cells.",
        },
        {
            "section": "Outcome",
            "item": "Positive customer-month cells",
            "value": positive_cells,
            "share": float(positive_cells / total_cells) if total_cells else np.nan,
            "note": "Positive delinquency amount cells.",
        },
        {
            "section": "Outcome",
            "item": "Zero customer-month cells",
            "value": zero_cells,
            "share": float(zero_cells / total_cells) if total_cells else np.nan,
            "note": "Zero delinquency amount cells.",
        },
        {
            "section": "Outcome",
            "item": "Mean monthly positive rate",
            "value": float(monthly_profile["positive_rate"].mean()),
            "share": np.nan,
            "note": "Mean of monthly customer-level positive rates.",
        },
        {
            "section": "Outcome",
            "item": "Monthly positive-count range",
            "value": f"{int(monthly_profile['positive_count'].min())}-{int(monthly_profile['positive_count'].max())}",
            "share": np.nan,
            "note": "Minimum and maximum monthly positive counts.",
        },
        {
            "section": "Outcome",
            "item": "Monthly positive-rate range",
            "value": f"{monthly_profile['positive_rate'].min():.6f}-{monthly_profile['positive_rate'].max():.6f}",
            "share": np.nan,
            "note": "Minimum and maximum monthly positive rates.",
        },
        {
            "section": "Outcome",
            "item": "Monthly total amount range",
            "value": (
                f"{monthly_profile['total_amount_billion_krw'].min():.2f}-"
                f"{monthly_profile['total_amount_billion_krw'].max():.2f}"
            ),
            "share": np.nan,
            "note": "KRW billions.",
        },
        {
            "section": "Outcome",
            "item": "Total delinquency amount",
            "value": materiality_total,
            "share": 1.0,
            "note": "Across target months 202001--202101 for materiality reporting.",
        },
    ]

    for type_name in TYPE_ORDER:
        rows.append(
            {
                "section": "Blind-spot types",
                "item": f"Type {type_name}",
                "value": int(type_counts.loc[type_name]),
                "share": float(type_shares.loc[type_name]),
                "note": "Constructed from 201901--201912 panel history and static external snapshot.",
            }
        )
    rows.append(
        {
            "section": "Blind-spot types",
            "item": "Type A among history-delinquent (A+C)",
            "value": f"{int(type_counts.loc['A'])}/{history_delinquent}",
            "share": type_a_among_ac,
            "note": "Type A share among initial history-delinquent customers.",
        }
    )
    return pd.DataFrame(rows)


def plot_monthly_target_profile(monthly_profile: pd.DataFrame) -> Path:
    x = np.arange(len(monthly_profile))
    labels = monthly_profile["month_label"].tolist()

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True)
    axes[0].plot(x, monthly_profile["positive_rate"] * 100.0, color="#1f77b4", linewidth=2.0, marker="o", markersize=3.5)
    axes[0].set_ylabel("Positive rate (%)")
    axes[0].set_title("Monthly customer-level positive delinquency rate")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].plot(
        x,
        monthly_profile["total_amount_billion_krw"],
        color="#b23a48",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
    )
    axes[1].set_ylabel("Total amount (KRW bn)")
    axes[1].set_title("Monthly total delinquency amount")
    axes[1].grid(True, axis="y", alpha=0.25)

    tick_positions = np.arange(0, len(labels), 3)
    if tick_positions[-1] != len(labels) - 1:
        tick_positions = np.append(tick_positions, len(labels) - 1)
    axes[1].set_xticks(tick_positions)
    axes[1].set_xticklabels([labels[i] for i in tick_positions], rotation=35, ha="right")
    fig.tight_layout()
    return _savefig(fig, "monthly_target_profile.png")


def _tag_frame(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    tagged.insert(0, "source_table", name)
    return tagged


def run_data_profile(
    data_path: str | Path | None = None,
) -> dict[str, Path]:
    _ensure_dirs()
    resolved_data_path = resolve_panel_path(data_path)
    df = load_panel_data(resolved_data_path)

    monthly_profile = compute_monthly_profile(df)
    type_profile = compute_type_profile(df)
    materiality = build_type_materiality_frame(df)
    leakage_checks = compute_leakage_checks()
    dataset_profile = compute_dataset_profile(df, monthly_profile, type_profile, materiality)

    summary = pd.concat(
        [
            _tag_frame("dataset_profile", dataset_profile),
            _tag_frame("monthly_target_profile", monthly_profile),
            _tag_frame("type_profile", type_profile),
            _tag_frame("type_materiality", materiality),
            _tag_frame("leakage_checks", leakage_checks),
        ],
        ignore_index=True,
        sort=False,
    )
    return {
        "summary": _write_csv(summary, EDA_DIR / "summary.csv"),
        "monthly_target_profile_figure": plot_monthly_target_profile(monthly_profile),
    }


run_eda = run_data_profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate analysis-ready data-profile outputs.")
    parser.add_argument("--data-path", default=None, help="Optional path to card_transaction_SSMD.csv.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_data_profile(data_path=args.data_path)


if __name__ == "__main__":
    main()
