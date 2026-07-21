# Description: Computes Type A amount-band recall and error gaps from model predictions.
# Input: results/internal/detail.csv and regenerated prediction files under results/internal/predictions.
# Output: results/type_a_gap/summary.csv and results/type_a_gap/detail.csv.
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from artifacts import (
    TYPE_A_BUCKET_POLICY,
    bucket_type_a,
    type_a_amount_band,
)
from paths import INTERNAL_RESULTS_DIR, PREDICTIONS_DIR, TYPE_A_GAP_DIR, ensure_result_dirs
from stats import bootstrap_delta, bootstrap_mean_ci, bootstrap_rmse_ci, format_pvalue_report

THRESHOLD_POLICY = "fixed_0p5"
FIXED_DECISION_THRESHOLD = 0.5


def log(msg: str) -> None:
    return None


def _tag_frame(source_table: str, frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    if "source_table" in tagged.columns:
        tagged = tagged.drop(columns=["source_table"])
    tagged.insert(0, "source_table", source_table)
    return tagged


def safe_bool(series: pd.Series, default: bool = False) -> pd.Series:
    out = series.copy()
    if out.dtype == bool:
        return out.fillna(default)
    if out.dtype == object:
        lowered = out.astype(str).str.strip().str.lower()
        return lowered.isin(["1", "true", "t", "yes", "y"]).fillna(default)
    return out.fillna(default).astype(bool)


def load_prediction_rows(config_ids: set[str] | None = None) -> pd.DataFrame:
    files = sorted(PREDICTIONS_DIR.glob("seed_*_step_*_*.parquet"))
    if not files:
        files = sorted(PREDICTIONS_DIR.glob("seed_*_step_*_*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No prediction files found in {PREDICTIONS_DIR}")

    frames = []
    for path in files:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        config_id = str(df["config_id"].iloc[0])
        if config_ids is not None and config_id not in config_ids:
            continue
        frames.append(df)
    if not frames:
        raise ValueError("No prediction files matched the requested config IDs.")
    return pd.concat(frames, ignore_index=True)


def prepare_sample_frame(config_ids: set[str] | None = None, positive_only: bool = True) -> pd.DataFrame:
    preds = load_prediction_rows(config_ids)
    detail_path = INTERNAL_RESULTS_DIR / "detail.csv"
    if not detail_path.exists():
        raise FileNotFoundError(f"Missing internal detail file: {detail_path}")
    detail = pd.read_csv(detail_path)

    meta_cols = [
        "config_id", "seed", "step", "arch", "loss", "group_level", "type_feature",
        "per_type_thresh", "decay_mode", "use_platt", "severity_head", "thresh_A",
    ]
    meta_cols = [col for col in meta_cols if col in detail.columns]
    meta = detail[meta_cols].drop_duplicates()
    merged = preds.merge(meta, on=["config_id", "seed", "step"], how="left")
    if "arch" in merged.columns:
        merged = merged[merged["arch"].notna()].copy()

    if "decay_mode" not in merged.columns:
        merged["decay_mode"] = "raw"
    else:
        merged["decay_mode"] = merged["decay_mode"].fillna("raw")
    if "use_platt" not in merged.columns:
        merged["use_platt"] = False
    else:
        merged["use_platt"] = safe_bool(merged["use_platt"], default=False)
    if "per_type_thresh" not in merged.columns:
        merged["per_type_thresh"] = False
    else:
        merged["per_type_thresh"] = safe_bool(merged["per_type_thresh"], default=False)
    if "thresh_A" not in merged.columns:
        merged["thresh_A"] = np.nan
    if "group_level" not in merged.columns:
        merged["group_level"] = 0
    if "severity_head" not in merged.columns:
        merged["severity_head"] = "unspecified"
    else:
        merged["severity_head"] = merged["severity_head"].fillna("unspecified")

    merged = merged[merged["type"] == "A"].copy()
    if positive_only:
        merged = merged[merged["y_amount"] > 0].copy()
    if merged.empty:
        raise ValueError("No Type A rows matched the subgroup analysis filters.")

    merged["subgroup"] = merged["y_amount"].map(bucket_type_a)
    merged["amount_band"] = merged["subgroup"].map(type_a_amount_band)
    merged["decision_thresh"] = FIXED_DECISION_THRESHOLD
    merged["threshold_policy"] = THRESHOLD_POLICY
    merged["bucket_policy"] = TYPE_A_BUCKET_POLICY
    merged["cls_hit"] = (merged["p_hat"] >= merged["decision_thresh"]).astype(int)
    merged["abs_err"] = np.abs(merged["y_amount"] - merged["eda_pred"])
    merged["sq_err"] = (merged["y_amount"] - merged["eda_pred"]) ** 2
    merged["arch_group_decay"] = (
        merged["arch"].astype(str) + "|G" + merged["group_level"].astype(int).astype(str) + "|" + merged["decay_mode"].astype(str)
    )
    return merged


def subgroup_metrics(sample_df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    group_cols = ["config_id", "arch", "loss", "group_level", "type_feature", "per_type_thresh", "decay_mode", "use_platt", "severity_head"]
    for keys, group_df in sample_df.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys))
        for subgroup, subgroup_df in group_df.groupby("subgroup", dropna=False):
            recall_ci = bootstrap_mean_ci(subgroup_df["cls_hit"].to_numpy(), n_boot=n_boot, seed=11)
            mae_ci = bootstrap_mean_ci(subgroup_df["abs_err"].to_numpy(), n_boot=n_boot, seed=13)
            rmse_ci = bootstrap_rmse_ci(subgroup_df["sq_err"].to_numpy(), n_boot=n_boot, seed=17)
            rows.append({
                **base,
                "subgroup": subgroup,
                "n": int(len(subgroup_df)),
                "cls_recall": float(subgroup_df["cls_hit"].mean()),
                "cls_recall_ci_lower": recall_ci[0],
                "cls_recall_ci_upper": recall_ci[1],
                "mean_p_hat": float(subgroup_df["p_hat"].mean()),
                "mean_eda_pred": float(subgroup_df["eda_pred"].mean()),
                "mae": float(subgroup_df["abs_err"].mean()),
                "mae_ci_lower": mae_ci[0],
                "mae_ci_upper": mae_ci[1],
                "rmse": float(np.sqrt(np.mean(subgroup_df["sq_err"]))),
                "rmse_ci_lower": rmse_ci[0],
                "rmse_ci_upper": rmse_ci[1],
                "mean_true_amount": float(subgroup_df["y_amount"].mean()),
            })
    return pd.DataFrame(rows)


def low_high_gap(sample_df: pd.DataFrame, group_cols: list[str], n_boot: int, axis_name: str) -> pd.DataFrame:
    rows = []
    for keys, group_df in sample_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        low = group_df[group_df["amount_band"] == "low"]
        high = group_df[group_df["amount_band"] == "high"]
        if low.empty or high.empty:
            continue
        rec = bootstrap_delta(low["cls_hit"].to_numpy(), high["cls_hit"].to_numpy(), n_boot=n_boot, seed=101)
        mae = bootstrap_delta(low["abs_err"].to_numpy(), high["abs_err"].to_numpy(), n_boot=n_boot, seed=103)
        low_recall = float(low["cls_hit"].mean())
        high_recall = float(high["cls_hit"].mean())
        rows.append({
            "axis": axis_name,
            "axis_value": "|".join(str(k) for k in keys),
            **{c: v for c, v in zip(group_cols, keys)},
            "n_total": int(len(group_df)),
            "n_low": rec["n_low"],
            "n_high": rec["n_high"],
            "low_recall": low_recall,
            "high_recall": high_recall,
            "recall_gap_high_minus_low": rec["delta"],
            "recall_gap_ci_lower": rec["ci_lower"],
            "recall_gap_ci_upper": rec["ci_upper"],
            "recall_gap_p_value": rec["p_value"],
            "recall_gap_p_report": format_pvalue_report(rec["p_value"]),
            "recall_ratio_low_over_high": float(low_recall / high_recall) if high_recall > 0 else np.nan,
            "low_mae": float(low["abs_err"].mean()),
            "high_mae": float(high["abs_err"].mean()),
            "mae_gap_high_minus_low": mae["delta"],
            "mae_gap_ci_lower": mae["ci_lower"],
            "mae_gap_ci_upper": mae["ci_upper"],
            "mae_gap_p_value": mae["p_value"],
            "mae_gap_p_report": format_pvalue_report(mae["p_value"]),
            "decay_present": bool((group_df["decay_mode"] != "raw").any()),
            "threshold_policy": THRESHOLD_POLICY,
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run clean Type A subgroup analysis.")
    parser.add_argument("--config-ids", type=str, default="", help="Optional comma-separated config IDs.")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap iterations.")
    args = parser.parse_args(argv)

    ensure_result_dirs()
    config_ids = {item.strip() for item in args.config_ids.split(",") if item.strip()} or None
    sample_df = prepare_sample_frame(config_ids)
    metrics_df = subgroup_metrics(sample_df, n_boot=args.n_bootstrap)
    config_gap_df = low_high_gap(sample_df, ["config_id", "arch", "loss", "group_level", "type_feature", "per_type_thresh", "decay_mode", "use_platt", "severity_head"], args.n_bootstrap, "config_id")
    axis_gap_df = pd.concat([
        low_high_gap(sample_df, ["arch"], args.n_bootstrap, "arch"),
        low_high_gap(sample_df, ["group_level"], args.n_bootstrap, "group_level"),
        low_high_gap(sample_df, ["decay_mode"], args.n_bootstrap, "decay_mode"),
        low_high_gap(sample_df, ["arch", "group_level"], args.n_bootstrap, "arch_group"),
        low_high_gap(sample_df, ["arch", "decay_mode"], args.n_bootstrap, "arch_decay"),
        low_high_gap(sample_df, ["arch_group_decay"], args.n_bootstrap, "arch_group_decay"),
    ], ignore_index=True)

    TYPE_A_GAP_DIR.mkdir(parents=True, exist_ok=True)
    _tag_frame("type_a_gap_summary", config_gap_df).to_csv(TYPE_A_GAP_DIR / "summary.csv", index=False)
    pd.concat(
        [
            _tag_frame("type_a_metrics_by_config", metrics_df),
            _tag_frame("type_a_gap_by_axis", axis_gap_df),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(TYPE_A_GAP_DIR / "detail.csv", index=False)


if __name__ == "__main__":
    main()
