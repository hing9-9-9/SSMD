# Description: Provides shared artifact, metric-summary, and prediction helpers.
# Input: Experiment detail frames, prediction files, and analysis-ready panel data frames.
# Output: Data frames or prediction files used by reproducible result scripts.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data import INITIAL_WINDOW, MONTH_COLS, TYPE_ORDER, classify_types, index_hash, make_split_id
from paths import INTERNAL_RESULTS_DIR, PREDICTIONS_DIR, RESULTS_ROOT
from stats import add_multiplicity_columns, paired_bootstrap_test

TYPE_A_AMOUNT_BUCKET_CUTPOINTS = {
    "lt_100k": "<100k",
    "100k_to_1m": "100k-1m",
    "1m_to_5m": "1m-5m",
    "gte_5m": ">=5m",
}
TYPE_A_LOW_BUCKETS = ("lt_100k", "100k_to_1m")
TYPE_A_HIGH_BUCKETS = ("1m_to_5m", "gte_5m")
TYPE_A_BUCKET_POLICY = "fixed_amount_krw_low_lt_1m_high_gte_1m"

PRIMARY_SUMMARY_METRICS = [
    "overall_auc_roc",
    "overall_aw_auc",
    "overall_aw_auc_log",
    "overall_crps",
    "overall_tweedie_dev",
    "overall_mae",
    "overall_wape",
    "overall_ks_stat",
    "A_auc_roc",
    "A_aw_auc",
    "A_aw_auc_log",
    "A_crps",
    "A_tweedie_dev",
    "A_mae",
    "type_a_low_high_recall_gap",
]

SIGNIFICANCE_METRICS = PRIMARY_SUMMARY_METRICS.copy()

LOWER_BETTER_METRICS = {
    "overall_crps",
    "overall_tweedie_dev",
    "overall_mae",
    "overall_wape",
    "A_crps",
    "A_tweedie_dev",
    "A_mae",
    "type_a_low_high_recall_gap",
}


def log(msg: str) -> None:
    return None


def bucket_type_a(amount: float) -> str:
    if amount < 100_000:
        return "lt_100k"
    if amount < 1_000_000:
        return "100k_to_1m"
    if amount < 5_000_000:
        return "1m_to_5m"
    return "gte_5m"


def type_a_amount_band(bucket: str) -> str:
    if bucket in TYPE_A_LOW_BUCKETS:
        return "low"
    if bucket in TYPE_A_HIGH_BUCKETS:
        return "high"
    raise ValueError(f"Unknown Type A amount bucket: {bucket!r}")


def save_prediction_frame(pred_df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        pred_df.to_parquet(out_path, index=False)
        return out_path
    except Exception:
        fallback = out_path.with_suffix(".csv.gz")
        pred_df.to_csv(fallback, index=False)
        return fallback


def load_prediction_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def build_prediction_frame(
    *,
    test_idx: np.ndarray,
    p_hat: np.ndarray,
    mu_hat: np.ndarray,
    y_binary: np.ndarray,
    y_amount: np.ndarray,
    types: np.ndarray,
    step: int,
    seed: int,
    month: str,
    config_id: str,
    experiment_id: str,
    mode: str,
    base_config_id: str = "",
    train_idx: np.ndarray | None = None,
) -> pd.DataFrame:
    p_arr = np.asarray(p_hat, dtype=float)
    mu_arr = np.asarray(mu_hat, dtype=float)
    split = make_split_id(seed, step)
    train_hash = index_hash(train_idx) if train_idx is not None else ""
    test_hash = index_hash(test_idx)
    return pd.DataFrame(
        {
            "orig_idx": np.asarray(test_idx, dtype=int),
            "p_hat": p_arr,
            "mu_hat": mu_arr,
            "eda_pred": p_arr * mu_arr,
            "y_binary": np.asarray(y_binary, dtype=int),
            "y_amount": np.asarray(y_amount, dtype=float),
            "type": np.asarray(types, dtype=str),
            "step": int(step),
            "seed": int(seed),
            "month": str(month),
            "config_id": config_id,
            "experiment_id": experiment_id,
            "mode": mode,
            "base_config_id": base_config_id,
            "split_id": split,
            "train_index_hash": train_hash,
            "test_index_hash": test_hash,
        }
    )


def type_a_gap_summary(pred_df: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    df = pred_df[(pred_df["type"] == "A") & (pred_df["y_amount"] > 0)].copy()
    if df.empty:
        return {
            "type_a_low_recall": np.nan,
            "type_a_high_recall": np.nan,
            "type_a_low_high_recall_gap": np.nan,
            "type_a_low_mae": np.nan,
            "type_a_high_mae": np.nan,
            "type_a_high_minus_low_mae_gap": np.nan,
            "type_a_n_low": 0,
            "type_a_n_high": 0,
        }

    df["bucket"] = df["y_amount"].map(bucket_type_a)
    df["band"] = df["bucket"].map(type_a_amount_band)
    df["cls_hit"] = (df["p_hat"].to_numpy(dtype=float) >= float(threshold)).astype(int)
    df["abs_err"] = np.abs(df["y_amount"].to_numpy(dtype=float) - df["eda_pred"].to_numpy(dtype=float))

    low = df[df["band"] == "low"]
    high = df[df["band"] == "high"]
    if low.empty or high.empty:
        return {
            "type_a_low_recall": np.nan,
            "type_a_high_recall": np.nan,
            "type_a_low_high_recall_gap": np.nan,
            "type_a_low_mae": float(low["abs_err"].mean()) if not low.empty else np.nan,
            "type_a_high_mae": float(high["abs_err"].mean()) if not high.empty else np.nan,
            "type_a_high_minus_low_mae_gap": np.nan,
            "type_a_n_low": int(len(low)),
            "type_a_n_high": int(len(high)),
        }

    low_recall = float(low["cls_hit"].mean())
    high_recall = float(high["cls_hit"].mean())
    low_mae = float(low["abs_err"].mean())
    high_mae = float(high["abs_err"].mean())
    return {
        "type_a_low_recall": low_recall,
        "type_a_high_recall": high_recall,
        "type_a_low_high_recall_gap": float(high_recall - low_recall),
        "type_a_low_mae": low_mae,
        "type_a_high_mae": high_mae,
        "type_a_high_minus_low_mae_gap": float(high_mae - low_mae),
        "type_a_n_low": int(len(low)),
        "type_a_n_high": int(len(high)),
    }


def summarize_detail(detail_df: pd.DataFrame, config_metadata: dict[str, dict]) -> pd.DataFrame:
    rows = []
    metrics = sorted({*PRIMARY_SUMMARY_METRICS, "type_a_low_recall", "type_a_high_recall", "type_a_low_mae", "type_a_high_mae"})
    for config_id, sub in detail_df.groupby("config_id"):
        meta = dict(config_metadata.get(config_id, {}))
        row = {
            "config_id": config_id,
            **meta,
            "n_rows": int(len(sub)),
            "n_steps": int(sub["step"].nunique()) if "step" in sub.columns else int(len(sub)),
            "n_seeds": int(sub["seed"].nunique()) if "seed" in sub.columns else 1,
        }
        for metric in metrics:
            if metric in sub.columns:
                row[f"{metric}_mean"] = float(sub[metric].mean())
                row[f"{metric}_std"] = float(sub[metric].std())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_seed(detail_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = PRIMARY_SUMMARY_METRICS
    if "seed" not in detail_df.columns:
        return pd.DataFrame(rows)
    for (seed, config_id), sub in detail_df.groupby(["seed", "config_id"]):
        row = {
            "seed": int(seed),
            "config_id": config_id,
            "n_rows": int(len(sub)),
            "n_steps": int(sub["step"].nunique()) if "step" in sub.columns else int(len(sub)),
        }
        for metric in metrics:
            if metric in sub.columns:
                row[f"{metric}_mean"] = float(sub[metric].mean())
                row[f"{metric}_std"] = float(sub[metric].std())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_significance_table(
    frames: dict[str, pd.DataFrame],
    comparisons: list[tuple[str, str, str]],
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    def _count_unique(frame: pd.DataFrame, column: str) -> int:
        if column not in frame.columns or frame.empty:
            return 0
        return int(frame[column].nunique())

    metric_list = metrics or SIGNIFICANCE_METRICS
    rows = []
    for comparison, config_a, config_b in comparisons:
        frame_a = frames.get(config_a, pd.DataFrame())
        frame_b = frames.get(config_b, pd.DataFrame())
        if frame_a.empty or frame_b.empty:
            continue
        key_cols = [col for col in ("seed", "step") if col in frame_a.columns and col in frame_b.columns]
        if not key_cols:
            continue
        for metric in metric_list:
            if metric not in frame_a.columns or metric not in frame_b.columns:
                continue
            metric_a = frame_a[key_cols + [metric]].dropna()
            metric_b = frame_b[key_cols + [metric]].dropna()
            merged = (
                metric_a
                .merge(metric_b, on=key_cols, suffixes=("_a", "_b"))
            )
            if len(merged) < 2:
                continue
            a_step_vals = merged[f"{metric}_a"].to_numpy(dtype=float)
            b_step_vals = merged[f"{metric}_b"].to_numpy(dtype=float)
            if metric in LOWER_BETTER_METRICS:
                step_stat = paired_bootstrap_test(b_step_vals, a_step_vals)
            else:
                step_stat = paired_bootstrap_test(a_step_vals, b_step_vals)

            inference_unit = "seed"
            seed_stat = step_stat
            seed_signflip = np.nan
            n_seed_pairs = 0
            if "seed" in merged.columns:
                seed_means = (
                    merged.groupby("seed")[[f"{metric}_a", f"{metric}_b"]]
                    .mean()
                    .dropna()
                    .reset_index()
                )
                n_seed_pairs = int(len(seed_means))
                if n_seed_pairs >= 2:
                    a_seed_vals = seed_means[f"{metric}_a"].to_numpy(dtype=float)
                    b_seed_vals = seed_means[f"{metric}_b"].to_numpy(dtype=float)
                    if metric in LOWER_BETTER_METRICS:
                        seed_stat = paired_bootstrap_test(b_seed_vals, a_seed_vals)
                        from stats import paired_signflip_test

                        seed_signflip = paired_signflip_test(b_seed_vals, a_seed_vals)
                    else:
                        seed_stat = paired_bootstrap_test(a_seed_vals, b_seed_vals)
                        from stats import paired_signflip_test

                        seed_signflip = paired_signflip_test(a_seed_vals, b_seed_vals)
                else:
                    inference_unit = "step"
            else:
                inference_unit = "step"
            rows.append(
                {
                    "comparison": comparison,
                    "config_a": config_a,
                    "config_b": config_b,
                    "metric": metric,
                    "metric_direction": "lower_better" if metric in LOWER_BETTER_METRICS else "higher_better",
                    "inference_unit": inference_unit,
                    "delta": seed_stat["delta"],
                    "ci_lower": seed_stat["ci_lower"],
                    "ci_upper": seed_stat["ci_upper"],
                    "p_value": seed_stat["p_value"],
                    "p_value_boot": seed_stat["p_value"],
                    "p_value_signflip": seed_signflip,
                    "step_delta": step_stat["delta"],
                    "step_ci_lower": step_stat["ci_lower"],
                    "step_ci_upper": step_stat["ci_upper"],
                    "step_p_value_boot": step_stat["p_value"],
                    "n_pairs": int(seed_stat["n"]),
                    "n_seed_pairs": n_seed_pairs,
                    "n_step_pairs": int(step_stat["n"]),
                    "n_obs_a": int(len(metric_a)),
                    "n_obs_b": int(len(metric_b)),
                    "n_steps_a": _count_unique(metric_a, "step"),
                    "n_steps_b": _count_unique(metric_b, "step"),
                    "n_steps_paired": _count_unique(merged, "step"),
                    "n_steps": _count_unique(merged, "step"),
                    "n_seeds_a": _count_unique(metric_a, "seed"),
                    "n_seeds_b": _count_unique(metric_b, "seed"),
                    "n_seeds_paired": _count_unique(merged, "seed"),
                    "n_seeds": _count_unique(merged, "seed"),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = add_multiplicity_columns(out, "p_value", "p_value")
    return out


def _load_prediction_gap_frame(pred_dir: Path, config_id: str) -> pd.DataFrame:
    records = []
    patterns = [
        pred_dir.glob(f"seed_*_step_*_{config_id}.parquet"),
        pred_dir.glob(f"seed_*_step_*_{config_id}.csv.gz"),
    ]
    for pattern in patterns:
        for path in sorted(pattern):
            pred_df = load_prediction_file(path)
            gap = type_a_gap_summary(pred_df)
            records.append(
                {
                    "seed": int(pred_df["seed"].iloc[0]),
                    "step": int(pred_df["step"].iloc[0]),
                    **gap,
                }
            )
    return pd.DataFrame(records)


def _attach_gap_columns(frame: pd.DataFrame, pred_dir: Path, config_id: str) -> pd.DataFrame:
    gap_df = _load_prediction_gap_frame(pred_dir, config_id)
    if not gap_df.empty:
        return frame.merge(gap_df, on=["seed", "step"], how="left")
    frame = frame.copy()
    if "type_a_low_recall" not in frame.columns:
        frame["type_a_low_recall"] = np.nan
    if "type_a_high_recall" not in frame.columns:
        frame["type_a_high_recall"] = np.nan
    if "type_a_low_high_recall_gap" not in frame.columns:
        frame["type_a_low_high_recall_gap"] = np.nan
    if "type_a_low_mae" not in frame.columns:
        frame["type_a_low_mae"] = np.nan
    if "type_a_high_mae" not in frame.columns:
        frame["type_a_high_mae"] = np.nan
    if "type_a_high_minus_low_mae_gap" not in frame.columns:
        frame["type_a_high_minus_low_mae_gap"] = np.nan
    if "type_a_n_low" not in frame.columns:
        frame["type_a_n_low"] = 0
    if "type_a_n_high" not in frame.columns:
        frame["type_a_n_high"] = 0
    return frame


def load_internal_frame(config_id: str) -> pd.DataFrame:
    detail_path = INTERNAL_RESULTS_DIR / "detail.csv"
    if detail_path.exists():
        detail_df = pd.read_csv(detail_path)
        frame = detail_df[detail_df["config_id"] == config_id].copy()
        if not frame.empty:
            return _attach_gap_columns(frame, PREDICTIONS_DIR, config_id)

    for result_dir in sorted(path for path in RESULTS_ROOT.iterdir() if path.is_dir() and not path.name.startswith("legacy")):
        detail_path = result_dir / "detail.csv"
        pred_dir = result_dir / "predictions"
        if not detail_path.exists():
            continue
        detail_df = pd.read_csv(detail_path)
        if "config_id" not in detail_df.columns:
            continue
        frame = detail_df[detail_df["config_id"] == config_id].copy()
        if frame.empty:
            continue
        return _attach_gap_columns(frame, pred_dir, config_id)

    return pd.DataFrame()


def build_type_materiality_frame(df: pd.DataFrame) -> pd.DataFrame:
    types = classify_types(df)
    target_months = MONTH_COLS[INITIAL_WINDOW:]
    amount_all = df[target_months].fillna(0).to_numpy(dtype=float)
    total_amount = float(np.maximum(amount_all, 0.0).sum())
    total_positive_cells = int((amount_all > 0).sum())
    total_cells = int(amount_all.size)

    rows = []
    for type_name in TYPE_ORDER:
        mask = (types == type_name).to_numpy()
        amount = df.loc[mask, target_months].fillna(0).to_numpy(dtype=float)
        positive_cells = int((amount > 0).sum())
        amount_sum = float(np.maximum(amount, 0.0).sum())
        cells = int(amount.size)
        rows.append(
            {
                "type": type_name,
                "n_customers": int(mask.sum()),
                "customer_share": float(mask.mean()),
                "target_month_start": target_months[0],
                "target_month_end": target_months[-1],
                "n_customer_month_cells": cells,
                "cell_share": float(cells / total_cells) if total_cells else np.nan,
                "positive_target_cells": positive_cells,
                "positive_cell_share_of_all_positive": (
                    float(positive_cells / total_positive_cells) if total_positive_cells else np.nan
                ),
                "total_delinquency_amount": amount_sum,
                "amount_share": float(amount_sum / total_amount) if total_amount > 0 else np.nan,
                "within_type_positive_rate": float(positive_cells / cells) if cells else np.nan,
                "mean_amount_per_customer_month": float(amount.mean()) if cells else np.nan,
            }
        )
    return pd.DataFrame(rows)
