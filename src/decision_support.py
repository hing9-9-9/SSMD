# Description: Computes decision-support and robustness analyses from regenerated predictions.
# Input: results/internal/predictions, results/internal/summary.csv, results/ablation/summary.csv, and the analysis-ready panel.
# Output: results/decision_support/summary.csv and results/decision_support/detail.csv.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data import (
    DEMO_COLS,
    INITIAL_WINDOW,
    MONTH_COLS,
    ZONE_1,
    build_cb_flag_features,
    classify_types,
    compute_group_weights,
    load_panel_data,
    rolling_split,
)
from metrics import (
    compute_all_eda_metrics,
    compute_aw_auc,
    compute_ece,
    compute_mce,
    compute_queue_metrics,
    monitoring_topk_indices,
)
from models import (
    apply_probability_calibration,
    fit_probability_calibrators,
    get_sample_weights,
    predict_lgbm_amount_model,
    predict_lgbm_probability,
    train_lgbm_amount_model,
    train_lgbm_classifier,
)
from paths import DECISION_SUPPORT_DIR, FACTORIAL_PREDICTIONS_DIR, repo_relative
from stats import add_multiplicity_columns, paired_bootstrap_test


CONFIG_PREDICTION_DIRS = {
    "A_BCE_G0": "internal/predictions",
    "A_Focal_G0": "internal/predictions",
    "A_Focal_G2": "internal/predictions",
    "HistoryMean": "internal/predictions",
    "PrevMonth_persistence": "internal/predictions",
    "LR_two_part": "internal/predictions",
    "LASSO_two_part": "internal/predictions",
    "ElasticNet_two_part": "internal/predictions",
    "CART_two_part": "internal/predictions",
}

DISPLAY_CONFIGS = [
    "A_BCE_G0",
    "A_Focal_G0",
    "A_Focal_G2",
    "HistoryMean",
    "LASSO_two_part",
]

UTILITY_RECOVERY_RATES = (0.01, 0.05, 0.10, 0.20)
UTILITY_REVIEW_COSTS_KRW = (0.0, 5_000.0, 10_000.0, 25_000.0, 50_000.0)
LATER_MONTH_STRESS_STEPS = tuple(range(6, len(MONTH_COLS) - INITIAL_WINDOW))
TEMPORAL_TRAIN_STEPS = tuple(range(0, 6))
TEMPORAL_TEST_STEPS = LATER_MONTH_STRESS_STEPS


def _analysis_dir() -> Path:
    out_dir = DECISION_SUPPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _prediction_root() -> Path:
    return DECISION_SUPPORT_DIR.parent


def _prediction_files(config_id: str) -> list[Path]:
    rel = CONFIG_PREDICTION_DIRS[config_id]
    pred_dir = _prediction_root() / rel
    files = sorted(pred_dir.glob(f"seed_*_step_*_{config_id}.parquet"))
    if not files:
        files = sorted(pred_dir.glob(f"seed_*_step_*_{config_id}.csv.gz"))
    return files


def compute_budgeted_monitoring_values(k_fracs: tuple[float, ...] = (0.05, 0.10)) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for config_id in CONFIG_PREDICTION_DIRS:
        for path in _prediction_files(config_id):
            pred = pd.read_parquet(path)
            score = pred["eda_pred"].to_numpy(dtype=float)
            y_amount = pred["y_amount"].to_numpy(dtype=float)
            is_type_a = pred["type"].astype(str).to_numpy() == "A"
            n = len(pred)
            total_amount = float(np.sum(np.maximum(y_amount, 0.0)))
            type_a_total = float(np.sum(np.maximum(y_amount[is_type_a], 0.0)))
            for frac in k_fracs:
                top = monitoring_topk_indices(score, pred["orig_idx"].to_numpy(), frac)
                k = len(top)
                captured = float(np.sum(np.maximum(y_amount[top], 0.0)))
                top_type_a = is_type_a[top]
                type_a_captured = float(np.sum(np.maximum(y_amount[top][top_type_a], 0.0)))
                rows.append({
                    "config_id": config_id,
                    "seed": int(pred["seed"].iloc[0]),
                    "step": int(pred["step"].iloc[0]),
                    "month": str(pred["month"].iloc[0]),
                    "k_frac": float(frac),
                    "n_test": int(n),
                    "k_accounts": int(k),
                    "total_amount_krw": total_amount,
                    "captured_amount_krw": captured,
                    "capture_share": captured / total_amount if total_amount > 0 else np.nan,
                    "type_a_total_amount_krw": type_a_total,
                    "type_a_captured_amount_krw": type_a_captured,
                    "type_a_capture_share": type_a_captured / type_a_total if type_a_total > 0 else np.nan,
                    "type_a_missed_amount_krw": type_a_total - type_a_captured,
                })

    detail = pd.DataFrame(rows)
    anchor = detail[detail["config_id"] == "A_BCE_G0"][
        ["seed", "step", "k_frac", "captured_amount_krw", "capture_share", "type_a_missed_amount_krw"]
    ].rename(columns={
        "captured_amount_krw": "anchor_captured_amount_krw",
        "capture_share": "anchor_capture_share",
        "type_a_missed_amount_krw": "anchor_type_a_missed_amount_krw",
    })
    detail = detail.merge(anchor, on=["seed", "step", "k_frac"], how="left")
    detail["delta_captured_vs_abce_krw"] = detail["captured_amount_krw"] - detail["anchor_captured_amount_krw"]
    detail["delta_capture_share_vs_abce"] = detail["capture_share"] - detail["anchor_capture_share"]
    detail["type_a_missed_reduction_vs_abce_krw"] = (
        detail["anchor_type_a_missed_amount_krw"] - detail["type_a_missed_amount_krw"]
    )

    summary = (
        detail.groupby(["config_id", "k_frac"], as_index=False)
        .agg(
            n_runs=("capture_share", "size"),
            captured_amount_krw_mean=("captured_amount_krw", "mean"),
            capture_share_mean=("capture_share", "mean"),
            type_a_missed_amount_krw_mean=("type_a_missed_amount_krw", "mean"),
            type_a_missed_reduction_vs_abce_krw_mean=("type_a_missed_reduction_vs_abce_krw", "mean"),
            delta_captured_vs_abce_krw_mean=("delta_captured_vs_abce_krw", "mean"),
            delta_capture_share_vs_abce_mean=("delta_capture_share_vs_abce", "mean"),
        )
        .sort_values(["k_frac", "capture_share_mean", "type_a_missed_reduction_vs_abce_krw_mean"], ascending=[True, False, False])
    )
    summary["display_order"] = summary["config_id"].map({c: i for i, c in enumerate(DISPLAY_CONFIGS)})
    return detail, summary


def compute_budgeted_monitoring_paired_tests(detail: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    metrics = [
        ("captured_amount_krw", "higher_better", "Captured amount"),
        ("capture_share", "higher_better", "Capture share"),
        ("type_a_missed_amount_krw", "lower_better", "Type A missed amount"),
    ]
    anchor_id = "A_BCE_G0"
    anchor = detail[detail["config_id"] == anchor_id]
    for config_id in DISPLAY_CONFIGS:
        if config_id == anchor_id:
            continue
        cfg = detail[detail["config_id"] == config_id]
        for k_frac in sorted(detail["k_frac"].dropna().unique()):
            merged = anchor[anchor["k_frac"] == k_frac].merge(
                cfg[cfg["k_frac"] == k_frac],
                on=["seed", "step", "k_frac"],
                suffixes=("_anchor", "_config"),
            )
            if merged.empty:
                continue
            for metric, direction, label in metrics:
                anchor_vals = merged[f"{metric}_anchor"].to_numpy(dtype=float)
                cfg_vals = merged[f"{metric}_config"].to_numpy(dtype=float)
                if direction == "higher_better":
                    stat = paired_bootstrap_test(anchor_vals, cfg_vals)
                else:
                    stat = paired_bootstrap_test(cfg_vals, anchor_vals)
                rows.append({
                    "comparison": f"{config_id}_vs_{anchor_id}",
                    "config_id": config_id,
                    "anchor_id": anchor_id,
                    "k_frac": float(k_frac),
                    "metric": metric,
                    "metric_label": label,
                    "metric_direction": direction,
                    "benefit_delta": stat["delta"],
                    "ci_lower": stat["ci_lower"],
                    "ci_upper": stat["ci_upper"],
                    "p_value": stat["p_value"],
                    "n_pairs": stat["n"],
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = add_multiplicity_columns(out, "p_value", "p_value")
    return out


def compute_budgeted_utility_values(
    detail: pd.DataFrame,
    recovery_rates: tuple[float, ...] = UTILITY_RECOVERY_RATES,
    review_costs_krw: tuple[float, ...] = UTILITY_REVIEW_COSTS_KRW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate illustrative recovery/cost assumptions, not observed recoveries."""
    rows: list[dict] = []
    for recovery_rate in recovery_rates:
        for review_cost in review_costs_krw:
            tmp = detail.copy()
            tmp["recovery_rate"] = float(recovery_rate)
            tmp["review_cost_per_account_krw"] = float(review_cost)
            tmp["expected_recovered_krw"] = tmp["captured_amount_krw"] * float(recovery_rate)
            tmp["review_cost_total_krw"] = tmp["k_accounts"] * float(review_cost)
            tmp["net_utility_krw"] = tmp["expected_recovered_krw"] - tmp["review_cost_total_krw"]
            tmp["net_utility_per_account_krw"] = tmp["net_utility_krw"] / tmp["k_accounts"]
            tmp["break_even_review_cost_per_account_krw"] = tmp["expected_recovered_krw"] / tmp["k_accounts"]
            tmp["expected_type_a_missed_krw"] = tmp["type_a_missed_amount_krw"] * float(recovery_rate)
            tmp["expected_type_a_missed_reduction_vs_abce_krw"] = (
                tmp["type_a_missed_reduction_vs_abce_krw"] * float(recovery_rate)
            )
            tmp["expected_recovered_delta_vs_abce_krw"] = tmp["delta_captured_vs_abce_krw"] * float(recovery_rate)
            # With fixed top-k capacity, per-account review/refresh cost cancels in model-vs-anchor comparisons.
            tmp["net_utility_delta_vs_abce_krw"] = tmp["expected_recovered_delta_vs_abce_krw"]
            rows.append(tmp)

    utility = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summary = (
        utility.groupby(["config_id", "k_frac", "recovery_rate", "review_cost_per_account_krw"], as_index=False)
        .agg(
            n_runs=("net_utility_krw", "size"),
            k_accounts_mean=("k_accounts", "mean"),
            expected_recovered_krw_mean=("expected_recovered_krw", "mean"),
            review_cost_total_krw_mean=("review_cost_total_krw", "mean"),
            net_utility_krw_mean=("net_utility_krw", "mean"),
            net_utility_per_account_krw_mean=("net_utility_per_account_krw", "mean"),
            break_even_review_cost_per_account_krw_mean=("break_even_review_cost_per_account_krw", "mean"),
            expected_recovered_delta_vs_abce_krw_mean=("expected_recovered_delta_vs_abce_krw", "mean"),
            net_utility_delta_vs_abce_krw_mean=("net_utility_delta_vs_abce_krw", "mean"),
            expected_type_a_missed_krw_mean=("expected_type_a_missed_krw", "mean"),
            expected_type_a_missed_reduction_vs_abce_krw_mean=(
                "expected_type_a_missed_reduction_vs_abce_krw",
                "mean",
            ),
        )
        .sort_values(
            ["k_frac", "recovery_rate", "review_cost_per_account_krw", "net_utility_krw_mean"],
            ascending=[True, True, True, False],
        )
    )
    summary["display_order"] = summary["config_id"].map({c: i for i, c in enumerate(DISPLAY_CONFIGS)})
    return utility, summary


def select_key_utility_summary(
    utility_summary: pd.DataFrame,
    recovery_rate: float = 0.10,
    review_cost_per_account_krw: float = 10_000.0,
) -> pd.DataFrame:
    key = utility_summary[
        (np.isclose(utility_summary["recovery_rate"], float(recovery_rate)))
        & (np.isclose(utility_summary["review_cost_per_account_krw"], float(review_cost_per_account_krw)))
        & (utility_summary["config_id"].isin(DISPLAY_CONFIGS))
    ].copy()
    keep_cols = [
        "config_id",
        "k_frac",
        "recovery_rate",
        "review_cost_per_account_krw",
        "k_accounts_mean",
        "expected_recovered_krw_mean",
        "review_cost_total_krw_mean",
        "net_utility_krw_mean",
        "net_utility_per_account_krw_mean",
        "break_even_review_cost_per_account_krw_mean",
        "net_utility_delta_vs_abce_krw_mean",
        "expected_type_a_missed_reduction_vs_abce_krw_mean",
        "display_order",
    ]
    return key[keep_cols].sort_values(["k_frac", "display_order"])


def _read_prediction_for_ranking(config_id: str, seed: int, step: int) -> pd.DataFrame:
    rel = CONFIG_PREDICTION_DIRS[config_id]
    path = _prediction_root() / rel / f"seed_{seed}_step_{step:02d}_{config_id}.parquet"
    cols = ["orig_idx", "eda_pred", "y_binary", "y_amount", "type", "seed", "step", "month"]
    if path.exists():
        return pd.read_parquet(path, columns=cols)
    fallback = path.with_suffix(".csv.gz")
    if not fallback.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(fallback, usecols=cols)


def _topk_orig_set(pred: pd.DataFrame, frac: float) -> tuple[set[int], int]:
    positions = monitoring_topk_indices(
        pred["eda_pred"].to_numpy(), pred["orig_idx"].to_numpy(), frac,
    )
    return set(pred.iloc[positions]["orig_idx"].astype(int)), len(positions)


def compute_topk_replacement_values(
    k_fracs: tuple[float, ...] = (0.05, 0.10),
    anchor_id: str = "A_BCE_G0",
    config_ids: tuple[str, ...] = tuple(DISPLAY_CONFIGS),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    anchor_files = _prediction_files(anchor_id)
    for anchor_path in anchor_files:
        anchor = pd.read_parquet(
            anchor_path,
            columns=["orig_idx", "eda_pred", "y_binary", "y_amount", "type", "seed", "step", "month"],
        )
        seed = int(anchor["seed"].iloc[0])
        step = int(anchor["step"].iloc[0])
        month = str(anchor["month"].iloc[0])
        anchor_indexed = anchor.set_index("orig_idx")

        for config_id in config_ids:
            if config_id == anchor_id:
                continue
            try:
                cfg = _read_prediction_for_ranking(config_id, seed, step)
            except FileNotFoundError:
                continue
            cfg_indexed = cfg.set_index("orig_idx")
            # Table 4 evaluates each full held-out sample. Silently intersecting
            # samples here would make its captured totals incomparable with A4.
            if not anchor_indexed.index.is_unique or not cfg_indexed.index.is_unique:
                raise ValueError("Replacement comparison requires unique orig_idx")
            if set(anchor_indexed.index) != set(cfg_indexed.index):
                raise ValueError(f"Mismatched evaluation customers: {config_id}, {seed}, {step}")
            common_idx = anchor_indexed.index.intersection(cfg_indexed.index)
            if len(common_idx) == 0:
                continue
            anchor_common = anchor_indexed.loc[common_idx].reset_index()
            cfg_common = cfg_indexed.loc[common_idx].reset_index()
            for column in ("y_amount", "y_binary", "type"):
                if not np.array_equal(anchor_common[column], cfg_common[column]):
                    raise ValueError(f"Mismatched {column}: {config_id}, {seed}, {step}")

            for frac in k_fracs:
                anchor_top, k = _topk_orig_set(anchor_common, frac)
                cfg_top, _ = _topk_orig_set(cfg_common, frac)
                overlap = anchor_top & cfg_top
                cfg_only = cfg_top - anchor_top
                anchor_only = anchor_top - cfg_top
                all_top = pd.DataFrame(index=common_idx)
                all_top = all_top.join(anchor_indexed[["y_binary", "y_amount", "type"]])
                cfg_only_list = list(cfg_only)
                anchor_only_list = list(anchor_only)
                cfg_top_list = list(cfg_top)
                anchor_top_list = list(anchor_top)

                cfg_captured = float(all_top.loc[cfg_top_list, "y_amount"].clip(lower=0).sum()) if cfg_top_list else 0.0
                anchor_captured = (
                    float(all_top.loc[anchor_top_list, "y_amount"].clip(lower=0).sum()) if anchor_top_list else 0.0
                )
                cfg_only_amount = (
                    float(all_top.loc[cfg_only_list, "y_amount"].clip(lower=0).sum()) if cfg_only_list else 0.0
                )
                anchor_only_amount = (
                    float(all_top.loc[anchor_only_list, "y_amount"].clip(lower=0).sum()) if anchor_only_list else 0.0
                )
                if len(cfg_only) != len(anchor_only) or not np.isclose(
                    cfg_captured - anchor_captured, cfg_only_amount - anchor_only_amount,
                    rtol=0.0, atol=1e-6,
                ):
                    raise AssertionError("Captured delta must equal entering minus leaving exposure")
                cfg_only_frame = all_top.loc[cfg_only_list] if cfg_only_list else all_top.iloc[0:0]
                anchor_only_frame = all_top.loc[anchor_only_list] if anchor_only_list else all_top.iloc[0:0]
                cfg_only_type_a = cfg_only_frame[cfg_only_frame["type"].astype(str) == "A"]
                anchor_only_type_a = anchor_only_frame[anchor_only_frame["type"].astype(str) == "A"]

                rows.append({
                    "comparison": f"{config_id}_vs_{anchor_id}",
                    "config_id": config_id,
                    "anchor_id": anchor_id,
                    "seed": seed,
                    "step": step,
                    "month": month,
                    "k_frac": float(frac),
                    "n_test": int(len(common_idx)),
                    "k_accounts": int(k),
                    "overlap_n": int(len(overlap)),
                    "overlap_share": float(len(overlap) / k),
                    # Entering count = leaving count; symmetric difference is 2*n.
                    "replacement_n": int(len(cfg_only)),
                    "replacement_share": float(len(cfg_only) / k),
                    "config_captured_amount_krw": cfg_captured,
                    "anchor_captured_amount_krw": anchor_captured,
                    "delta_captured_amount_krw": cfg_captured - anchor_captured,
                    "config_only_captured_amount_krw": cfg_only_amount,
                    "anchor_only_captured_amount_krw": anchor_only_amount,
                    "replacement_amount_delta_krw": cfg_only_amount - anchor_only_amount,
                    # Averaged as cell-level ratios below, excluding zero-change NaNs.
                    "replacement_delta_per_account_krw": (
                        (cfg_only_amount - anchor_only_amount) / len(cfg_only) if len(cfg_only) else np.nan
                    ),
                    "config_only_positive_n": int((cfg_only_frame["y_binary"] > 0).sum()) if len(cfg_only_frame) else 0,
                    "anchor_only_positive_n": int((anchor_only_frame["y_binary"] > 0).sum()) if len(anchor_only_frame) else 0,
                    "config_only_type_a_amount_krw": float(cfg_only_type_a["y_amount"].clip(lower=0).sum()),
                    "anchor_only_type_a_amount_krw": float(anchor_only_type_a["y_amount"].clip(lower=0).sum()),
                    "replacement_type_a_amount_delta_krw": float(
                        cfg_only_type_a["y_amount"].clip(lower=0).sum()
                        - anchor_only_type_a["y_amount"].clip(lower=0).sum()
                    ),
                })

    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["comparison", "config_id", "anchor_id", "k_frac"], as_index=False)
        .agg(
            n_runs=("overlap_share", "size"),
            overlap_share_mean=("overlap_share", "mean"),
            replacement_n_mean=("replacement_n", "mean"),
            replacement_share_mean=("replacement_share", "mean"),
            delta_captured_amount_krw_mean=("delta_captured_amount_krw", "mean"),
            replacement_amount_delta_krw_mean=("replacement_amount_delta_krw", "mean"),
            replacement_delta_per_account_krw_mean=("replacement_delta_per_account_krw", "mean"),
            replacement_type_a_amount_delta_krw_mean=("replacement_type_a_amount_delta_krw", "mean"),
        )
        .sort_values(["k_frac", "delta_captured_amount_krw_mean"], ascending=[True, False])
    )
    scenario_rows: list[pd.DataFrame] = []
    for recovery_rate in UTILITY_RECOVERY_RATES:
        tmp = detail.copy()
        tmp["recovery_rate"] = float(recovery_rate)
        tmp["expected_incremental_recovered_krw"] = tmp["delta_captured_amount_krw"] * float(recovery_rate)
        tmp["expected_replacement_value_per_changed_account_krw"] = (
            tmp["replacement_delta_per_account_krw"] * float(recovery_rate)
        )
        tmp["expected_type_a_replacement_value_krw"] = (
            tmp["replacement_type_a_amount_delta_krw"] * float(recovery_rate)
        )
        scenario_rows.append(tmp)
    utility = pd.concat(scenario_rows, ignore_index=True) if scenario_rows else pd.DataFrame()
    utility_summary = (
        utility.groupby(["comparison", "config_id", "anchor_id", "k_frac", "recovery_rate"], as_index=False)
        .agg(
            n_runs=("expected_incremental_recovered_krw", "size"),
            expected_incremental_recovered_krw_mean=("expected_incremental_recovered_krw", "mean"),
            expected_replacement_value_per_changed_account_krw_mean=(
                "expected_replacement_value_per_changed_account_krw",
                "mean",
            ),
            expected_type_a_replacement_value_krw_mean=("expected_type_a_replacement_value_krw", "mean"),
        )
        .sort_values(["k_frac", "recovery_rate", "expected_incremental_recovered_krw_mean"], ascending=[True, True, False])
    )
    return detail, summary, utility_summary


def _safe_roc_auc(y_binary: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_binary, dtype=int)
    s = np.asarray(score, dtype=float)
    valid = np.isfinite(y) & np.isfinite(s)
    y = y[valid]
    s = s[valid]
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def _compute_aw_auc_winsorized(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray,
    quantile: float = 0.95,
) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_true_binary, dtype=int)
    score = np.asarray(y_score, dtype=float)
    amount = np.asarray(amounts, dtype=float)
    valid = np.isfinite(y) & np.isfinite(score) & np.isfinite(amount)
    y = y[valid]
    score = score[valid]
    amount = amount[valid]
    if len(np.unique(y)) < 2:
        return float("nan")
    positive_amount = np.maximum(amount[y == 1], 0.0)
    if positive_amount.sum() <= 0:
        return float("nan")
    cap = float(np.quantile(positive_amount, quantile))
    weights = np.where(y == 1, np.minimum(np.maximum(amount, 0.0), cap), 1.0)
    try:
        return float(roc_auc_score(y, score, sample_weight=weights))
    except ValueError:
        return float("nan")


def compute_aw_auc_robustness() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for config_id in DISPLAY_CONFIGS:
        for path in _prediction_files(config_id):
            pred = pd.read_parquet(path)
            y_binary = pred["y_binary"].to_numpy(dtype=int)
            y_amount = pred["y_amount"].to_numpy(dtype=float)
            score = pred["p_hat"].to_numpy(dtype=float)
            is_type_a = pred["type"].astype(str).to_numpy() == "A"
            rows.append({
                "config_id": config_id,
                "seed": int(pred["seed"].iloc[0]),
                "step": int(pred["step"].iloc[0]),
                "month": str(pred["month"].iloc[0]),
                "overall_aw_auc_raw": compute_aw_auc(y_binary, score, y_amount),
                "overall_aw_auc_winsor95": _compute_aw_auc_winsorized(y_binary, score, y_amount),
                "A_aw_auc_raw": compute_aw_auc(y_binary[is_type_a], score[is_type_a], y_amount[is_type_a]),
                "A_aw_auc_winsor95": _compute_aw_auc_winsorized(y_binary[is_type_a], score[is_type_a], y_amount[is_type_a]),
            })
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("config_id", as_index=False)
        .agg(
            n_runs=("overall_aw_auc_raw", "size"),
            overall_aw_auc_raw_mean=("overall_aw_auc_raw", "mean"),
            overall_aw_auc_winsor95_mean=("overall_aw_auc_winsor95", "mean"),
            A_aw_auc_raw_mean=("A_aw_auc_raw", "mean"),
            A_aw_auc_winsor95_mean=("A_aw_auc_winsor95", "mean"),
        )
    )
    summary["display_order"] = summary["config_id"].map({c: i for i, c in enumerate(DISPLAY_CONFIGS)})
    return detail, summary.sort_values("display_order")


def compute_later_month_stress(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stress = detail[detail["step"].isin(LATER_MONTH_STRESS_STEPS)].copy()
    summary = (
        stress.groupby(["config_id", "k_frac"], as_index=False)
        .agg(
            n_runs=("capture_share", "size"),
            first_month=("month", "min"),
            last_month=("month", "max"),
            captured_amount_krw_mean=("captured_amount_krw", "mean"),
            capture_share_mean=("capture_share", "mean"),
            type_a_missed_amount_krw_mean=("type_a_missed_amount_krw", "mean"),
            type_a_missed_reduction_vs_abce_krw_mean=("type_a_missed_reduction_vs_abce_krw", "mean"),
            delta_captured_vs_abce_krw_mean=("delta_captured_vs_abce_krw", "mean"),
            delta_capture_share_vs_abce_mean=("delta_capture_share_vs_abce", "mean"),
        )
        .sort_values(["k_frac", "capture_share_mean"], ascending=[True, False])
    )
    summary["display_order"] = summary["config_id"].map({c: i for i, c in enumerate(DISPLAY_CONFIGS)})
    return stress, summary


def _external_unflagged(df: pd.DataFrame) -> np.ndarray:
    from data import EXTERNAL_COLS

    return ~(df[EXTERNAL_COLS].fillna(0).to_numpy(dtype=float) > 0).any(axis=1)


def compute_dynamic_type_a_window_analysis(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (3, 6, 12),
    k_fracs: tuple[float, ...] = (0.05, 0.10),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = df[MONTH_COLS].fillna(0.0).to_numpy(dtype=float)
    external_silent = _external_unflagged(df)
    rows: list[dict] = []
    for config_id in DISPLAY_CONFIGS:
        for path in _prediction_files(config_id):
            pred = pd.read_parquet(path)
            step = int(pred["step"].iloc[0])
            t_target = INITIAL_WINDOW + step
            orig_idx = pred["orig_idx"].to_numpy(dtype=int)
            score = pred["eda_pred"].to_numpy(dtype=float)
            p_score = pred["p_hat"].to_numpy(dtype=float)
            y_binary = pred["y_binary"].to_numpy(dtype=int)
            y_amount = pred["y_amount"].to_numpy(dtype=float)
            n = len(pred)

            for window in windows:
                start = max(0, t_target - int(window))
                has_recent_history = (monthly[orig_idx, start:t_target] > 0).any(axis=1)
                is_dyn_a = external_silent[orig_idx] & has_recent_history
                dyn_total = float(np.maximum(y_amount[is_dyn_a], 0.0).sum())
                dyn_positive = int((y_binary[is_dyn_a] == 1).sum())
                dyn_aw_auc = compute_aw_auc(y_binary[is_dyn_a], p_score[is_dyn_a], y_amount[is_dyn_a])
                dyn_aw_auc_winsor = _compute_aw_auc_winsorized(y_binary[is_dyn_a], p_score[is_dyn_a], y_amount[is_dyn_a])
                for frac in k_fracs:
                    top = monitoring_topk_indices(score, orig_idx, frac)
                    top_dyn = is_dyn_a[top]
                    dyn_captured = float(np.maximum(y_amount[top][top_dyn], 0.0).sum())
                    rows.append({
                        "config_id": config_id,
                        "seed": int(pred["seed"].iloc[0]),
                        "step": step,
                        "month": str(pred["month"].iloc[0]),
                        "window_months": int(window),
                        "k_frac": float(frac),
                        "dynamic_type_a_n": int(is_dyn_a.sum()),
                        "dynamic_type_a_positive_n": dyn_positive,
                        "dynamic_type_a_total_amount_krw": dyn_total,
                        "dynamic_type_a_captured_amount_krw": dyn_captured,
                        "dynamic_type_a_capture_share": dyn_captured / dyn_total if dyn_total > 0 else np.nan,
                        "dynamic_type_a_missed_amount_krw": dyn_total - dyn_captured,
                        "dynamic_type_a_aw_auc": dyn_aw_auc,
                        "dynamic_type_a_aw_auc_winsor95": dyn_aw_auc_winsor,
                    })
    detail = pd.DataFrame(rows)
    anchor = detail[detail["config_id"] == "A_BCE_G0"][
        ["seed", "step", "window_months", "k_frac", "dynamic_type_a_missed_amount_krw"]
    ].rename(columns={"dynamic_type_a_missed_amount_krw": "anchor_dynamic_type_a_missed_amount_krw"})
    detail = detail.merge(anchor, on=["seed", "step", "window_months", "k_frac"], how="left")
    detail["dynamic_type_a_missed_reduction_vs_abce_krw"] = (
        detail["anchor_dynamic_type_a_missed_amount_krw"] - detail["dynamic_type_a_missed_amount_krw"]
    )
    summary = (
        detail.groupby(["config_id", "window_months", "k_frac"], as_index=False)
        .agg(
            n_runs=("dynamic_type_a_capture_share", "size"),
            dynamic_type_a_n_mean=("dynamic_type_a_n", "mean"),
            dynamic_type_a_positive_n_mean=("dynamic_type_a_positive_n", "mean"),
            dynamic_type_a_total_amount_krw_mean=("dynamic_type_a_total_amount_krw", "mean"),
            dynamic_type_a_capture_share_mean=("dynamic_type_a_capture_share", "mean"),
            dynamic_type_a_missed_amount_krw_mean=("dynamic_type_a_missed_amount_krw", "mean"),
            dynamic_type_a_missed_reduction_vs_abce_krw_mean=("dynamic_type_a_missed_reduction_vs_abce_krw", "mean"),
            dynamic_type_a_aw_auc_mean=("dynamic_type_a_aw_auc", "mean"),
            dynamic_type_a_aw_auc_winsor95_mean=("dynamic_type_a_aw_auc_winsor95", "mean"),
        )
    )
    summary["display_order"] = summary["config_id"].map({c: i for i, c in enumerate(DISPLAY_CONFIGS)})
    return detail, summary.sort_values(["window_months", "k_frac", "display_order"])


def _recency(row: np.ndarray) -> float:
    pos = np.flatnonzero(row > 0)
    if len(pos) == 0:
        return float("nan")
    return float(len(row) - pos[-1])


def _history_summary_frame(monthly: np.ndarray, types: pd.Series, step: int) -> pd.DataFrame:
    t_target = INITIAL_WINDOW + int(step)
    hist = np.maximum(monthly[:, :t_target], 0.0)
    pos = hist > 0
    freq = pos.sum(axis=1).astype(float)
    total = hist.sum(axis=1)
    mean_pos = np.divide(total, freq, out=np.zeros_like(total, dtype=float), where=freq > 0)
    max_amt = hist.max(axis=1) if hist.shape[1] else np.zeros(hist.shape[0], dtype=float)
    last_amt = hist[:, -1] if hist.shape[1] else np.zeros(hist.shape[0], dtype=float)
    recent3 = hist[:, max(0, t_target - 3):t_target]
    recent6 = hist[:, max(0, t_target - 6):t_target]
    recent3_sum = recent3.sum(axis=1)
    recent6_sum = recent6.sum(axis=1)
    recent3_freq = (recent3 > 0).sum(axis=1).astype(float)
    recent6_freq = (recent6 > 0).sum(axis=1).astype(float)
    has_pos = pos.any(axis=1)
    recency = np.where(has_pos, np.argmax(pos[:, ::-1], axis=1) + 1, t_target + 1).astype(float)
    type_arr = types.to_numpy(dtype=str)

    return pd.DataFrame({
        "orig_idx": np.arange(monthly.shape[0], dtype=int),
        "step": int(step),
        "target_month": MONTH_COLS[t_target],
        "type": type_arr,
        "type_A": (type_arr == "A").astype(float),
        "type_B": (type_arr == "B").astype(float),
        "type_C": (type_arr == "C").astype(float),
        "type_D": (type_arr == "D").astype(float),
        "months_observed": float(t_target),
        "prior_frequency": freq,
        "prior_positive_rate": freq / float(t_target),
        "prior_total_amount_log": np.log1p(total),
        "prior_mean_positive_amount_log": np.log1p(mean_pos),
        "prior_max_amount_log": np.log1p(max_amt),
        "last_amount_log": np.log1p(last_amt),
        "recent3_sum_log": np.log1p(recent3_sum),
        "recent6_sum_log": np.log1p(recent6_sum),
        "recent3_frequency": recent3_freq,
        "recent6_frequency": recent6_freq,
        "recency_months": recency,
        "prev_month_positive": (last_amt > 0).astype(float),
        "y_binary": (monthly[:, t_target] > 0).astype(int),
        "y_amount": monthly[:, t_target].astype(float),
    })


TEMPORAL_TYPE_FEATURE_COLS = [
    "type_A",
    "type_B",
    "type_C",
]


TEMPORAL_BASE_FEATURE_COLS = [
    "prior_frequency",
    "prior_positive_rate",
    "prior_total_amount_log",
    "prior_mean_positive_amount_log",
    "prior_max_amount_log",
    "last_amount_log",
    "recent3_sum_log",
    "recent6_sum_log",
    "recent3_frequency",
    "recent6_frequency",
    "recency_months",
    "prev_month_positive",
]


def build_temporal_stress_panel(df: pd.DataFrame) -> pd.DataFrame:
    types = classify_types(df)
    monthly = df[MONTH_COLS].fillna(0.0).to_numpy(dtype=float)
    frames = [_history_summary_frame(monthly, types, step) for step in range(len(MONTH_COLS) - INITIAL_WINDOW)]
    return pd.concat(frames, ignore_index=True)


def _score_history_mean(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_hat = np.clip(panel["prior_positive_rate"].to_numpy(dtype=float), 1e-7, 1.0 - 1e-7)
    mu_hat = np.maximum(np.expm1(panel["prior_mean_positive_amount_log"].to_numpy(dtype=float)), 0.0)
    return p_hat, mu_hat, p_hat * mu_hat


def _fit_temporal_two_part(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config_id: str,
    use_focal: bool,
    group_level: int,
    include_type_features: bool,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_cols = TEMPORAL_BASE_FEATURE_COLS + (TEMPORAL_TYPE_FEATURE_COLS if include_type_features else [])
    X_train = train[feature_cols].to_numpy(dtype=np.float32)
    X_test = test[feature_cols].to_numpy(dtype=np.float32)
    y_train = train["y_binary"].to_numpy(dtype=int)
    y_amount = train["y_amount"].to_numpy(dtype=float)
    weights = get_sample_weights(group_level, train["type"].to_numpy(dtype=str), y_train)
    cls = train_lgbm_classifier(
        X_train,
        y_train,
        weights,
        use_focal=use_focal,
        seed=seed,
    )
    p_hat = predict_lgbm_probability(cls, X_test, use_focal=use_focal)
    pos_mask = y_train > 0
    if int(pos_mask.sum()) == 0:
        mu_hat = np.zeros(len(test), dtype=float)
    else:
        reg = train_lgbm_amount_model(
            X_train[pos_mask],
            y_amount[pos_mask],
            sample_weight=weights[pos_mask],
            seed=seed,
            objective="huber",
            target_transform="log1p",
        )
        mu_hat = predict_lgbm_amount_model(reg, X_test)
    return p_hat, mu_hat, p_hat * mu_hat


def _fit_temporal_tweedie(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_train = train[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
    X_test = test[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_amount = train["y_amount"].to_numpy(dtype=float)
    # Keep a probability-like score for AUC by monotone rescaling the amount score.
    fitted = train_lgbm_amount_model(
        X_train,
        y_amount,
        sample_weight=None,
        seed=seed,
        objective="tweedie",
        target_transform="identity",
        tweedie_variance_power=1.5,
    )
    amount_score = predict_lgbm_amount_model(fitted, X_test)
    denom = float(np.quantile(amount_score[np.isfinite(amount_score)], 0.99)) if len(amount_score) else 1.0
    denom = max(denom, 1.0)
    p_hat = np.clip(amount_score / denom, 1e-7, 1.0 - 1e-7)
    return p_hat, np.ones(len(test), dtype=float), amount_score


def _temporal_metric_rows(test: pd.DataFrame, config_id: str, p_hat: np.ndarray, eda_pred: np.ndarray) -> list[dict]:
    rows: list[dict] = []
    cols = ["step", "target_month", "type", "y_binary", "y_amount"]
    if "orig_idx" in test.columns:
        cols.append("orig_idx")
    tmp = test[cols].copy()
    if "orig_idx" not in tmp.columns:
        tmp["orig_idx"] = np.arange(len(tmp), dtype=int)
    tmp["p_hat"] = p_hat
    tmp["eda_pred"] = eda_pred
    for (step, month), group in tmp.groupby(["step", "target_month"], sort=True):
        y_binary = group["y_binary"].to_numpy(dtype=int)
        y_amount = group["y_amount"].to_numpy(dtype=float)
        p_score = group["p_hat"].to_numpy(dtype=float)
        amount_score = group["eda_pred"].to_numpy(dtype=float)
        orig_idx = group["orig_idx"].to_numpy(dtype=int)
        is_type_a = group["type"].astype(str).to_numpy() == "A"
        total_amount = float(np.maximum(y_amount, 0.0).sum())
        type_a_total = float(np.maximum(y_amount[is_type_a], 0.0).sum())
        base = {
            "config_id": config_id,
            "step": int(step),
            "month": str(month),
            "n_test": int(len(group)),
            "total_amount_krw": total_amount,
            "type_a_total_amount_krw": type_a_total,
            "overall_auc_roc": _safe_roc_auc(y_binary, p_score),
            "overall_aw_auc": compute_aw_auc(y_binary, p_score, y_amount),
            "overall_aw_auc_winsor95": _compute_aw_auc_winsorized(y_binary, p_score, y_amount),
            "A_auc_roc": _safe_roc_auc(y_binary[is_type_a], p_score[is_type_a]),
            "A_aw_auc": compute_aw_auc(y_binary[is_type_a], p_score[is_type_a], y_amount[is_type_a]),
            "A_aw_auc_winsor95": _compute_aw_auc_winsorized(y_binary[is_type_a], p_score[is_type_a], y_amount[is_type_a]),
        }
        for frac in (0.05, 0.10):
            top = monitoring_topk_indices(amount_score, orig_idx, frac)
            captured = float(np.maximum(y_amount[top], 0.0).sum())
            top_type_a = is_type_a[top]
            type_a_captured = float(np.maximum(y_amount[top][top_type_a], 0.0).sum())
            row = {
                **base,
                "k_frac": float(frac),
                "captured_amount_krw": captured,
                "capture_share": captured / total_amount if total_amount > 0 else np.nan,
                "type_a_captured_amount_krw": type_a_captured,
                "type_a_missed_amount_krw": type_a_total - type_a_captured,
                "type_a_capture_share": type_a_captured / type_a_total if type_a_total > 0 else np.nan,
            }
            rows.append(row)
    return rows


def compute_temporal_holdout_stress(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = build_temporal_stress_panel(df)
    train = panel[panel["step"].isin(TEMPORAL_TRAIN_STEPS)].copy()
    test = panel[panel["step"].isin(TEMPORAL_TEST_STEPS)].copy()
    rows: list[dict] = []

    p_hat, _, eda_pred = _score_history_mean(test)
    rows.extend(_temporal_metric_rows(test, "Temporal_HistoryMean", p_hat, eda_pred))

    temporal_specs = [
        ("Temporal_BCE_G0", False, 0, False),
        ("Temporal_Focal_G0", True, 0, False),
        ("Temporal_Focal_G2", True, 1, True),
    ]
    for config_id, use_focal, group_level, include_type_features in temporal_specs:
        p_hat, _, eda_pred = _fit_temporal_two_part(
            train,
            test,
            config_id=config_id,
            use_focal=use_focal,
            group_level=group_level,
            include_type_features=include_type_features,
        )
        rows.extend(_temporal_metric_rows(test, config_id, p_hat, eda_pred))

    p_hat, _, eda_pred = _fit_temporal_tweedie(train, test)
    rows.extend(_temporal_metric_rows(test, "Temporal_Tweedie", p_hat, eda_pred))

    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["config_id", "k_frac"], as_index=False)
        .agg(
            n_months=("month", "nunique"),
            first_test_month=("month", "min"),
            last_test_month=("month", "max"),
            overall_auc_roc_mean=("overall_auc_roc", "mean"),
            overall_aw_auc_mean=("overall_aw_auc", "mean"),
            overall_aw_auc_winsor95_mean=("overall_aw_auc_winsor95", "mean"),
            A_aw_auc_mean=("A_aw_auc", "mean"),
            A_aw_auc_winsor95_mean=("A_aw_auc_winsor95", "mean"),
            captured_amount_krw_mean=("captured_amount_krw", "mean"),
            capture_share_mean=("capture_share", "mean"),
            type_a_missed_amount_krw_mean=("type_a_missed_amount_krw", "mean"),
        )
    )
    display_order = {
        "Temporal_BCE_G0": 0,
        "Temporal_Focal_G0": 1,
        "Temporal_Focal_G2": 2,
        "Temporal_HistoryMean": 3,
        "Temporal_Tweedie": 4,
    }
    summary["display_order"] = summary["config_id"].map(display_order)
    summary = summary.sort_values(["k_frac", "display_order"])

    rows = []
    anchor = detail[detail["config_id"] == "Temporal_BCE_G0"]
    for config_id in [c for c in display_order if c != "Temporal_BCE_G0"]:
        cfg = detail[detail["config_id"] == config_id]
        for k_frac in sorted(detail["k_frac"].dropna().unique()):
            merged = anchor[anchor["k_frac"] == k_frac].merge(
                cfg[cfg["k_frac"] == k_frac],
                on=["step", "month", "k_frac"],
                suffixes=("_anchor", "_config"),
            )
            for metric, direction in [
                ("overall_auc_roc", "higher_better"),
                ("overall_aw_auc_winsor95", "higher_better"),
                ("A_aw_auc_winsor95", "higher_better"),
                ("capture_share", "higher_better"),
                ("type_a_missed_amount_krw", "lower_better"),
            ]:
                if direction == "higher_better":
                    stat = paired_bootstrap_test(
                        merged[f"{metric}_anchor"].to_numpy(dtype=float),
                        merged[f"{metric}_config"].to_numpy(dtype=float),
                    )
                else:
                    stat = paired_bootstrap_test(
                        merged[f"{metric}_config"].to_numpy(dtype=float),
                        merged[f"{metric}_anchor"].to_numpy(dtype=float),
                    )
                rows.append({
                    "comparison": f"{config_id}_vs_Temporal_BCE_G0",
                    "config_id": config_id,
                    "anchor_id": "Temporal_BCE_G0",
                    "k_frac": float(k_frac),
                    "metric": metric,
                    "metric_direction": direction,
                    "benefit_delta": stat["delta"],
                    "ci_lower": stat["ci_lower"],
                    "ci_upper": stat["ci_upper"],
                    "p_value": stat["p_value"],
                    "n_pairs": stat["n"],
                })
    paired = pd.DataFrame(rows)
    if not paired.empty:
        paired = add_multiplicity_columns(paired, "p_value", "p_value")
    return detail, summary, paired


def _summarize_temporal_validation(
    detail: pd.DataFrame,
    display_order: dict[str, int],
    test_month_col: str = "month",
) -> pd.DataFrame:
    summary = (
        detail.groupby(["config_id", "k_frac"], as_index=False)
        .agg(
            n_months=(test_month_col, "nunique"),
            first_test_month=(test_month_col, "min"),
            last_test_month=(test_month_col, "max"),
            n_train_rows_mean=("n_train_rows", "mean"),
            overall_auc_roc_mean=("overall_auc_roc", "mean"),
            overall_aw_auc_mean=("overall_aw_auc", "mean"),
            overall_aw_auc_winsor95_mean=("overall_aw_auc_winsor95", "mean"),
            A_aw_auc_mean=("A_aw_auc", "mean"),
            A_aw_auc_winsor95_mean=("A_aw_auc_winsor95", "mean"),
            captured_amount_krw_mean=("captured_amount_krw", "mean"),
            capture_share_mean=("capture_share", "mean"),
            type_a_missed_amount_krw_mean=("type_a_missed_amount_krw", "mean"),
        )
    )
    summary["display_order"] = summary["config_id"].map(display_order)
    return summary.sort_values(["k_frac", "display_order"])


def _compute_temporal_validation_paired_tests(
    detail: pd.DataFrame,
    display_order: dict[str, int],
    anchor_id: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    anchor = detail[detail["config_id"] == anchor_id]
    for config_id in [c for c in display_order if c != anchor_id]:
        cfg = detail[detail["config_id"] == config_id]
        for k_frac in sorted(detail["k_frac"].dropna().unique()):
            merged = anchor[anchor["k_frac"] == k_frac].merge(
                cfg[cfg["k_frac"] == k_frac],
                on=["step", "month", "k_frac"],
                suffixes=("_anchor", "_config"),
            )
            for metric, direction in [
                ("overall_auc_roc", "higher_better"),
                ("overall_aw_auc_winsor95", "higher_better"),
                ("A_aw_auc_winsor95", "higher_better"),
                ("capture_share", "higher_better"),
                ("type_a_missed_amount_krw", "lower_better"),
            ]:
                if direction == "higher_better":
                    stat = paired_bootstrap_test(
                        merged[f"{metric}_anchor"].to_numpy(dtype=float),
                        merged[f"{metric}_config"].to_numpy(dtype=float),
                    )
                else:
                    stat = paired_bootstrap_test(
                        merged[f"{metric}_config"].to_numpy(dtype=float),
                        merged[f"{metric}_anchor"].to_numpy(dtype=float),
                    )
                rows.append({
                    "comparison": f"{config_id}_vs_{anchor_id}",
                    "config_id": config_id,
                    "anchor_id": anchor_id,
                    "k_frac": float(k_frac),
                    "metric": metric,
                    "metric_direction": direction,
                    "benefit_delta": stat["delta"],
                    "ci_lower": stat["ci_lower"],
                    "ci_upper": stat["ci_upper"],
                    "p_value": stat["p_value"],
                    "n_pairs": stat["n"],
                })
    paired = pd.DataFrame(rows)
    if not paired.empty:
        paired = add_multiplicity_columns(paired, "p_value", "p_value")
    return paired


def _add_temporal_origin_metadata(
    rows: list[dict],
    *,
    train: pd.DataFrame,
    test_step: int,
    model_seed: int,
) -> list[dict]:
    out: list[dict] = []
    train_months = sorted(train["target_month"].astype(str).unique().tolist())
    for row in rows:
        updated = dict(row)
        updated["origin_policy"] = "expanding_window_train_past_months_test_next_month"
        updated["test_step"] = int(test_step)
        updated["model_seed"] = int(model_seed)
        updated["n_train_rows"] = int(len(train))
        updated["n_train_months"] = int(train["step"].nunique())
        updated["first_train_month"] = train_months[0] if train_months else ""
        updated["last_train_month"] = train_months[-1] if train_months else ""
        out.append(updated)
    return out


def compute_rolling_origin_temporal_validation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Table A5: uncalibrated fixed-summary models, one seed per origin.

    July 2020--January 2021 test months use only earlier target-month training
    outcomes and the full customer panel; customers may recur across months.
    This is distinct from the three-seed Roll_* calibration analysis.
    """
    panel = build_temporal_stress_panel(df)
    rows: list[dict] = []
    temporal_specs = [
        ("Rolling_BCE_G0", False, 0, False),
        ("Rolling_Focal_G0", True, 0, False),
        ("Rolling_Focal_G2", True, 1, True),
    ]

    for test_step in TEMPORAL_TEST_STEPS:
        train = panel[panel["step"] < int(test_step)].copy()
        test = panel[panel["step"] == int(test_step)].copy()
        model_seed = 42 + int(test_step)

        p_hat, _, eda_pred = _score_history_mean(test)
        rows.extend(
            _add_temporal_origin_metadata(
                _temporal_metric_rows(test, "Rolling_HistoryMean", p_hat, eda_pred),
                train=train,
                test_step=int(test_step),
                model_seed=model_seed,
            )
        )

        for config_id, use_focal, group_level, include_type_features in temporal_specs:
            p_hat, _, eda_pred = _fit_temporal_two_part(
                train,
                test,
                config_id=config_id,
                use_focal=use_focal,
                group_level=group_level,
                include_type_features=include_type_features,
                seed=model_seed,
            )
            rows.extend(
                _add_temporal_origin_metadata(
                    _temporal_metric_rows(test, config_id, p_hat, eda_pred),
                    train=train,
                    test_step=int(test_step),
                    model_seed=model_seed,
                )
            )

        p_hat, _, eda_pred = _fit_temporal_tweedie(train, test, seed=model_seed)
        rows.extend(
            _add_temporal_origin_metadata(
                _temporal_metric_rows(test, "Rolling_Tweedie", p_hat, eda_pred),
                train=train,
                test_step=int(test_step),
                model_seed=model_seed,
            )
        )

    detail = pd.DataFrame(rows)
    display_order = {
        "Rolling_BCE_G0": 0,
        "Rolling_Focal_G0": 1,
        "Rolling_Focal_G2": 2,
        "Rolling_HistoryMean": 3,
        "Rolling_Tweedie": 4,
    }
    summary = _summarize_temporal_validation(detail, display_order)
    paired = _compute_temporal_validation_paired_tests(detail, display_order, "Rolling_BCE_G0")
    return detail, summary, paired


def collect_existing_paired_statistical_tests() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = _prediction_root()
    sources = [
        ("internal", root / "internal" / "summary.csv"),
        ("ablation", root / "ablation" / "summary.csv"),
    ]
    frames = []
    for source, path in sources:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "source_table" in frame.columns:
            frame = frame[frame["source_table"].astype(str).str.contains("significance", na=False)].copy()
            frame["source"] = frame["source_table"].astype(str)
        else:
            frame["source"] = source
        frame["source_path"] = repo_relative(path)
        if not frame.empty:
            frames.append(frame)
    appendix = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if appendix.empty:
        return appendix, appendix

    key_pairs = {
        ("internal_significance", "Focal_vs_BCE"),
        ("internal_significance", "G2_vs_G0"),
        ("internal_baseline_significance", "HistoryMean_vs_A_Focal_G0"),
        ("internal_baseline_significance", "LASSO_two_part_vs_A_Focal_G0"),
        ("ablation_significance", "TP_Focal_vs_OS_Tweedie"),
    }
    key_metrics = {
        "overall_auc_roc",
        "overall_crps",
        "overall_aw_auc",
        "overall_aw_auc_log",
        "overall_mae",
        "overall_capture_at_5",
        "A_aw_auc",
        "A_aw_auc_log",
        "A_crps",
        "A_auc_roc",
    }
    mask = appendix.apply(lambda r: (r.get("source"), r.get("comparison")) in key_pairs, axis=1)
    summary = appendix[mask & appendix["metric"].isin(key_metrics)].copy()
    summary = summary.sort_values(["source", "comparison", "metric"])
    return appendix, summary


def build_type_a_persistence_panel(df: pd.DataFrame) -> pd.DataFrame:
    types = classify_types(df)
    base = df[MONTH_COLS].fillna(0.0).astype(float)
    rows: list[pd.DataFrame] = []

    for step in range(len(MONTH_COLS) - INITIAL_WINDOW):
        t_target = INITIAL_WINDOW + step
        target_month = MONTH_COLS[t_target]
        history_cols = MONTH_COLS[:t_target]
        hist = base[history_cols]
        hist_arr = hist.to_numpy(dtype=float)
        pos = hist_arr > 0
        freq = pos.sum(axis=1).astype(float)
        total = hist_arr.sum(axis=1)
        mean_pos = np.divide(total, freq, out=np.zeros_like(total, dtype=float), where=freq > 0)
        max_amt = hist_arr.max(axis=1)
        recency = np.apply_along_axis(_recency, 1, hist_arr)
        prev_positive = (base[MONTH_COLS[t_target - 1]].to_numpy(dtype=float) > 0).astype(int)
        y_amount = base[target_month].to_numpy(dtype=float)
        y_binary = (y_amount > 0).astype(int)

        step_df = pd.DataFrame({
            "orig_idx": df.index.to_numpy(),
            "type": types.to_numpy(),
            "type_a": (types.to_numpy() == "A").astype(int),
            "target_month": target_month,
            "step": step,
            "prior_frequency": freq,
            "prior_positive_rate": freq / float(t_target),
            "prior_total_amount": total,
            "prior_mean_positive_amount": mean_pos,
            "prior_max_amount": max_amt,
            "recency_months": recency,
            "prev_month_positive": prev_positive,
            "y_binary": y_binary,
            "y_amount": y_amount,
            "log_y_amount": np.log1p(y_amount),
        })
        rows.append(step_df)

    panel = pd.concat(rows, ignore_index=True)
    return panel[panel["type"].isin(["A", "C"])].copy()


def _standardize(series: pd.Series) -> pd.Series:
    std = float(series.std(ddof=0))
    if std <= 0 or not np.isfinite(std):
        return series * 0.0
    return (series - float(series.mean())) / std


def _design_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame({
        "const": 1.0,
        "type_a": panel["type_a"].astype(float),
        "prior_frequency_z": _standardize(panel["prior_frequency"].astype(float)),
        "log_prior_total_z": _standardize(np.log1p(panel["prior_total_amount"].astype(float))),
        "log_prior_mean_positive_z": _standardize(np.log1p(panel["prior_mean_positive_amount"].astype(float))),
        "recency_months_z": _standardize(panel["recency_months"].astype(float)),
        "prev_month_positive": panel["prev_month_positive"].astype(float),
    })
    month_dummies = pd.get_dummies(panel["target_month"], prefix="month", drop_first=True, dtype=float)
    return pd.concat([x, month_dummies], axis=1)


def compute_type_a_persistence_analysis(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = (
        panel.groupby("type", as_index=False)
        .agg(
            n_customer_months=("y_binary", "size"),
            target_positive_rate=("y_binary", "mean"),
            mean_target_amount_krw=("y_amount", "mean"),
            prior_frequency_mean=("prior_frequency", "mean"),
            prior_mean_positive_amount_krw=("prior_mean_positive_amount", "mean"),
            recency_months_mean=("recency_months", "mean"),
            prev_month_positive_rate=("prev_month_positive", "mean"),
        )
    )

    x = _design_matrix(panel)
    y_binary = panel["y_binary"].astype(float)
    glm = sm.GLM(y_binary, x, family=sm.families.Binomial()).fit(cov_type="HC0")
    ols_all = sm.OLS(panel["log_y_amount"].astype(float), x).fit(cov_type="HC0")
    pos_panel = panel[panel["y_binary"] == 1].copy()
    ols_pos = sm.OLS(pos_panel["log_y_amount"].astype(float), _design_matrix(pos_panel)).fit(cov_type="HC0")

    regression = pd.DataFrame([
        {
            "model": "occurrence_logit",
            "estimand": "Type A vs Type C, controlling prior frequency/severity/recency, previous-month status, and target-month fixed effects",
            "coef_type_a": float(glm.params["type_a"]),
            "se_type_a": float(glm.bse["type_a"]),
            "p_value_type_a": float(glm.pvalues["type_a"]),
            "odds_ratio_type_a": float(np.exp(glm.params["type_a"])),
            "n": int(glm.nobs),
        },
        {
            "model": "log_amount_ols_all_rows",
            "estimand": "Log1p target amount, all A/C customer-months with the same controls",
            "coef_type_a": float(ols_all.params["type_a"]),
            "se_type_a": float(ols_all.bse["type_a"]),
            "p_value_type_a": float(ols_all.pvalues["type_a"]),
            "odds_ratio_type_a": np.nan,
            "n": int(ols_all.nobs),
        },
        {
            "model": "log_amount_ols_positive_rows",
            "estimand": "Log1p target amount among positive A/C target cells with the same controls",
            "coef_type_a": float(ols_pos.params["type_a"]),
            "se_type_a": float(ols_pos.bse["type_a"]),
            "p_value_type_a": float(ols_pos.pvalues["type_a"]),
            "odds_ratio_type_a": np.nan,
            "n": int(ols_pos.nobs),
        },
    ])

    panel = panel.copy()
    panel["frequency_bin"] = pd.cut(
        panel["prior_frequency"],
        bins=[0, 1, 2, 4, 8, np.inf],
        labels=["1", "2", "3-4", "5-8", "9+"],
        include_lowest=True,
    )
    panel["recency_bin"] = pd.cut(
        panel["recency_months"],
        bins=[0, 1, 3, 6, 12, np.inf],
        labels=["1", "2-3", "4-6", "7-12", "13+"],
        include_lowest=True,
    )
    panel["severity_q"] = pd.qcut(
        np.log1p(panel["prior_mean_positive_amount"]),
        q=4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )
    strata_cols = ["target_month", "frequency_bin", "recency_bin", "severity_q", "prev_month_positive"]
    strata_rows = []
    for keys, group in panel.groupby(strata_cols, observed=True):
        a = group[group["type"] == "A"]
        c = group[group["type"] == "C"]
        if len(a) == 0 or len(c) == 0:
            continue
        weight = min(len(a), len(c))
        strata_rows.append({
            **{col: val for col, val in zip(strata_cols, keys)},
            "n_a": int(len(a)),
            "n_c": int(len(c)),
            "match_weight": int(weight),
            "positive_rate_diff_a_minus_c": float(a["y_binary"].mean() - c["y_binary"].mean()),
            "amount_mean_diff_a_minus_c_krw": float(a["y_amount"].mean() - c["y_amount"].mean()),
            "a_positive_rate": float(a["y_binary"].mean()),
            "c_positive_rate": float(c["y_binary"].mean()),
            "a_mean_amount_krw": float(a["y_amount"].mean()),
            "c_mean_amount_krw": float(c["y_amount"].mean()),
        })
    strata = pd.DataFrame(strata_rows)
    return summary, regression, strata


def compute_governance_slice_audit(
    df: pd.DataFrame,
    k_fracs: tuple[float, ...] = (0.05, 0.10),
    config_ids: tuple[str, ...] = ("A_BCE_G0", "A_Focal_G0", "A_Focal_G2", "HistoryMean"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    demo = df[DEMO_COLS].reset_index(drop=True).copy()
    rows: list[dict] = []
    for config_id in config_ids:
        for path in _prediction_files(config_id):
            pred = pd.read_parquet(
                path,
                columns=["orig_idx", "eda_pred", "y_binary", "y_amount", "type", "seed", "step", "month"],
            ).copy()
            pred[DEMO_COLS] = demo.iloc[pred["orig_idx"].to_numpy(dtype=int)].reset_index(drop=True)
            score = pred["eda_pred"].to_numpy(dtype=float)
            orig_idx = pred["orig_idx"].to_numpy(dtype=int)
            n = len(pred)
            for frac in k_fracs:
                top_idx = monitoring_topk_indices(score, orig_idx, float(frac))
                k = int(len(top_idx))
                selected = np.zeros(n, dtype=bool)
                selected[top_idx] = True
                pred_k = pred.copy()
                pred_k["selected"] = selected
                for axis in DEMO_COLS:
                    for group_value, group in pred_k.groupby(axis, dropna=False):
                        group_selected = group[group["selected"]]
                        group_y_amount = group["y_amount"].clip(lower=0)
                        selected_y_amount = group_selected["y_amount"].clip(lower=0)
                        type_a = group["type"].astype(str) == "A"
                        selected_type_a = group_selected["type"].astype(str) == "A"
                        total_amount = float(group_y_amount.sum())
                        captured_amount = float(selected_y_amount.sum())
                        type_a_total = float(group.loc[type_a, "y_amount"].clip(lower=0).sum())
                        type_a_captured = float(group_selected.loc[selected_type_a, "y_amount"].clip(lower=0).sum())
                        rows.append({
                            "config_id": config_id,
                            "seed": int(pred["seed"].iloc[0]),
                            "step": int(pred["step"].iloc[0]),
                            "month": str(pred["month"].iloc[0]),
                            "k_frac": float(frac),
                            "axis": axis,
                            "group_value": str(group_value),
                            "group_n": int(len(group)),
                            "group_share": float(len(group) / n),
                            "selected_n": int(len(group_selected)),
                            "selected_share_of_queue": float(len(group_selected) / k),
                            "selection_rate": float(len(group_selected) / len(group)) if len(group) else np.nan,
                            "selection_rate_ratio_vs_budget": (
                                float((len(group_selected) / len(group)) / frac) if len(group) and frac > 0 else np.nan
                            ),
                            "positive_rate": float(group["y_binary"].mean()) if len(group) else np.nan,
                            "selected_positive_rate": (
                                float(group_selected["y_binary"].mean()) if len(group_selected) else np.nan
                            ),
                            "selected_nonpositive_n": int((group_selected["y_binary"] == 0).sum()),
                            "selected_nonpositive_share": (
                                float((group_selected["y_binary"] == 0).mean()) if len(group_selected) else np.nan
                            ),
                            "total_amount_krw": total_amount,
                            "captured_amount_krw": captured_amount,
                            "capture_share": captured_amount / total_amount if total_amount > 0 else np.nan,
                            "type_a_n": int(type_a.sum()),
                            "type_a_total_amount_krw": type_a_total,
                            "type_a_captured_amount_krw": type_a_captured,
                            "type_a_missed_amount_krw": type_a_total - type_a_captured,
                            "type_a_capture_share": type_a_captured / type_a_total if type_a_total > 0 else np.nan,
                        })

    detail = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for keys, group in detail.groupby(["config_id", "k_frac", "axis"], dropna=False):
        config_id, k_frac, axis = keys
        run_spreads = (
            group.groupby(["seed", "step"], as_index=False)
            .agg(
                selection_rate_spread=("selection_rate", lambda s: float(s.max() - s.min())),
                selection_ratio_spread=("selection_rate_ratio_vs_budget", lambda s: float(s.max() - s.min())),
                capture_share_spread=("capture_share", lambda s: float(s.max() - s.min())),
                selected_nonpositive_share_spread=(
                    "selected_nonpositive_share",
                    lambda s: float(s.max() - s.min()),
                ),
            )
        )
        summary_rows.append({
            "config_id": config_id,
            "k_frac": float(k_frac),
            "axis": axis,
            "n_runs": int(run_spreads.shape[0]),
            "selection_rate_spread_mean": float(run_spreads["selection_rate_spread"].mean()),
            "selection_rate_spread_max": float(run_spreads["selection_rate_spread"].max()),
            "selection_ratio_spread_mean": float(run_spreads["selection_ratio_spread"].mean()),
            "capture_share_spread_mean": float(run_spreads["capture_share_spread"].mean()),
            "selected_nonpositive_share_spread_mean": float(
                run_spreads["selected_nonpositive_share_spread"].mean()
            ),
        })
    summary = pd.DataFrame(summary_rows).sort_values(["k_frac", "axis", "config_id"])
    return detail, summary


def _tag_frame(source_table: str, frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    if "source_table" in tagged.columns:
        tagged = tagged.drop(columns=["source_table"])
    tagged.insert(0, "source_table", source_table)
    return tagged


def _write_combined_csv(out_dir: Path, filename: str, sections: list[tuple[str, pd.DataFrame]]) -> None:
    frames = [_tag_frame(source_table, frame) for source_table, frame in sections if frame is not None and len(frame) > 0]
    combined = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    combined.to_csv(out_dir / filename, index=False)


def _merge_combined_csv(out_dir: Path, filename: str, sections: list[tuple[str, pd.DataFrame]]) -> None:
    """Replace only the given source_table sections, preserving existing rows.

    Lets expensive analysis families be recomputed independently without
    discarding previously generated sections.
    """
    frames = [_tag_frame(source_table, frame) for source_table, frame in sections if frame is not None and len(frame) > 0]
    new = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    path = out_dir / filename
    if path.exists():
        prev = pd.read_csv(path, low_memory=False)
        if "source_table" in prev.columns:
            replaced = {s for s, _ in sections}
            prev = prev[~prev["source_table"].astype(str).isin(replaced)]
            new = pd.concat([prev, new], ignore_index=True, sort=False) if not new.empty else prev
    new.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Factorial bundle decision-support analyses (policy stage, temporal calibration,
# calibrator month-transfer)
# ---------------------------------------------------------------------------

FACTORIAL_POLICY_CONFIGS = [
    "G20_V0_none", "G05_V0_none", "G20_V0_iso", "G20_V0_platt",
    "G05_V0_iso", "G05_V2_none", "G05_V2_iso", "G05_V2_platt",
]
POLICY_K_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20]
POLICY_R_GRID = [0.05, 0.10, 0.20]
POLICY_C_GRID = [5_000.0, 10_000.0, 20_000.0, 50_000.0]
LOW_TYPE_A_THRESHOLD_KRW = 1_000_000.0
LOW_TYPE_A_COVERAGE_TARGETS = (0.25, 0.50, 0.75)
CALIB_TRANSFER_BASES = ("G20_V0", "G05_V0", "G05_V2")
TEMPORAL_CALIB_SPECS = [
    ("G20", 2.0, False),
    ("G05", 0.5, False),
    ("G20_flags", 2.0, True),
    ("G05_flags", 0.5, True),
]
TEMPORAL_CALIB_SEEDS = (42, 52, 62)


def _load_factorial_prediction(cid: str, seed: int, step: int) -> pd.DataFrame | None:
    path = FACTORIAL_PREDICTIONS_DIR / cid / f"seed_{seed}_step_{step:02d}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _factorial_cells(cid: str) -> list[pd.DataFrame]:
    files = sorted((FACTORIAL_PREDICTIONS_DIR / cid).glob("seed_*_step_*.parquet"))
    out = []
    for f in files:
        frame = pd.read_parquet(f)
        frame["_seed"] = int(f.stem.split("_")[1])
        frame["_step"] = int(f.stem.split("_")[3])
        out.append(frame)
    return out


def compute_factorial_policy_analysis() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Queue-size sweeps, decision-rule grid, and low-amount Type A coverage curves."""
    curve_rows: list[dict] = []
    rule_rows: list[dict] = []
    for cid in FACTORIAL_POLICY_CONFIGS:
        for frame in _factorial_cells(cid):
            score = frame["p_hat"].to_numpy(dtype=float) * frame["mu_hat"].to_numpy(dtype=float)
            y = frame["y_amount"].to_numpy(dtype=float)
            is_a = frame["type"].to_numpy() == "A"
            n = len(y)
            orig_idx = frame["orig_idx"].to_numpy(dtype=int) if "orig_idx" in frame.columns else np.arange(n, dtype=int)
            order = np.lexsort((orig_idx, -score))
            y_sorted = y[order]
            cum_y = np.cumsum(y_sorted)
            total_y = float(y.sum())
            low_a_pos = is_a & (y > 0) & (y < LOW_TYPE_A_THRESHOLD_KRW)
            n_low_a = int(low_a_pos.sum())
            cum_low_a = np.cumsum(low_a_pos[order].astype(float))
            for k_frac in POLICY_K_GRID:
                k = min(n, max(1, int(np.ceil(k_frac * n))))
                curve_rows.append({
                    "config_id": cid,
                    "seed": int(frame["_seed"].iloc[0]),
                    "step": int(frame["_step"].iloc[0]),
                    "k_frac": k_frac,
                    "k_n": k,
                    "captured_amt": float(cum_y[k - 1]),
                    "capture_share": float(cum_y[k - 1]) / total_y if total_y > 0 else np.nan,
                    "low_typea_recall": float(cum_low_a[k - 1]) / n_low_a if n_low_a > 0 else np.nan,
                })
            for r in POLICY_R_GRID:
                for c in POLICY_C_GRID:
                    sel = score >= c / r
                    k_sel = int(sel.sum())
                    captured = float(y[sel].sum())
                    rule_rows.append({
                        "config_id": cid,
                        "seed": int(frame["_seed"].iloc[0]),
                        "step": int(frame["_step"].iloc[0]),
                        "recovery_rate": r,
                        "review_cost": c,
                        "queue_frac": k_sel / n,
                        "captured_amt": captured,
                        "net_utility": r * captured - c * k_sel,
                    })
    curves = pd.DataFrame(curve_rows)
    rules = pd.DataFrame(rule_rows)

    rule_summary = (
        rules.groupby(["config_id", "recovery_rate", "review_cost"], as_index=False)
        .agg(
            queue_frac_mean=("queue_frac", "mean"),
            captured_amt_mean=("captured_amt", "mean"),
            net_utility_mean=("net_utility", "mean"),
        )
        if not rules.empty else pd.DataFrame()
    )

    optimal_rows = []
    if not curves.empty:
        mean_curve = (
            curves.groupby(["config_id", "k_frac"], as_index=False)
            .agg(captured_amt=("captured_amt", "mean"), k_n=("k_n", "mean"))
        )
        for cid, sub in mean_curve.groupby("config_id"):
            for r in POLICY_R_GRID:
                for c in POLICY_C_GRID:
                    util = r * sub["captured_amt"].to_numpy() - c * sub["k_n"].to_numpy()
                    best = int(np.argmax(util))
                    optimal_rows.append({
                        "config_id": cid,
                        "recovery_rate": r,
                        "review_cost": c,
                        "k_star": float(sub["k_frac"].iloc[best]),
                        "net_utility_at_k_star": float(util[best]),
                    })
    optimal = pd.DataFrame(optimal_rows)

    coverage_rows = []
    if not curves.empty:
        mean_cov = (
            curves.groupby(["config_id", "k_frac"], as_index=False)["low_typea_recall"].mean()
        )
        for cid, sub in mean_cov.groupby("config_id"):
            sub = sub.sort_values("k_frac")
            row = {"config_id": cid}
            for target in LOW_TYPE_A_COVERAGE_TARGETS:
                hit = sub[sub["low_typea_recall"] >= target]
                row[f"min_capacity_for_{int(target * 100)}pct"] = (
                    float(hit["k_frac"].iloc[0]) if not hit.empty else np.nan
                )
            for k in (0.05, 0.10, 0.20):
                row[f"recall_at_top{int(k * 100)}"] = float(
                    sub[sub["k_frac"] == k]["low_typea_recall"].iloc[0]
                )
            coverage_rows.append(row)
    coverage = pd.DataFrame(coverage_rows)
    return rule_summary, optimal, coverage


def _temporal_calibration_metric_row(
    config_id: str, mode: str, seed: int, test: pd.DataFrame,
    p_hat: np.ndarray, mu_hat: np.ndarray,
) -> dict:
    y_bin = test["y_binary"].to_numpy(dtype=int)
    y_amt = test["y_amount"].to_numpy(dtype=float)
    types = test["type"].to_numpy(dtype=str)
    row = {
        "config_id": config_id,
        "mode": mode,
        "seed": int(seed),
        "step": int(test["step"].iloc[0]),
        "month": str(test["target_month"].iloc[0]),
    }
    orig_idx = test["orig_idx"].to_numpy(dtype=int) if "orig_idx" in test.columns else np.arange(len(y_amt), dtype=int)
    row.update(compute_all_eda_metrics(p_hat, mu_hat, y_bin, y_amt, types, orig_idx=orig_idx))
    row["overall_ece"] = compute_ece(y_bin, p_hat, n_bins=10)
    row["overall_mce"] = compute_mce(y_bin, p_hat, n_bins=10)
    row.update(compute_queue_metrics(p_hat, mu_hat, y_amt, types, orig_idx=orig_idx))
    return row


def _temporal_calibration_features(
    frame: pd.DataFrame, flag_matrix: np.ndarray, use_flags: bool
) -> np.ndarray:
    X = frame[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
    if use_flags:
        X = np.hstack([X, flag_matrix[frame["orig_idx"].to_numpy(dtype=int)]])
    return X


def _run_temporal_calibration_block(
    mode: str,
    prefix: str,
    train: pd.DataFrame,
    test_frames: list[pd.DataFrame],
    flag_matrix: np.ndarray,
    step_tag: int,
) -> list[dict]:
    rows: list[dict] = []
    y_tr_bin = train["y_binary"].to_numpy(dtype=int)
    y_tr_amt = train["y_amount"].to_numpy(dtype=float)
    types_tr = train["type"].to_numpy(dtype=str)
    for seed in TEMPORAL_CALIB_SEEDS:
        sample_weight = compute_group_weights(types_tr, y_tr_bin)
        inner_rng = np.random.RandomState(seed * 1000 + step_tag)
        fit_idx, val_idx = rolling_split(
            len(y_tr_bin), inner_rng, train_ratio=0.8, stratify_labels=y_tr_bin
        )
        for test in test_frames:
            p_hm = np.clip(test["prior_positive_rate"].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
            mu_hm = np.maximum(
                np.expm1(test["prior_mean_positive_amount_log"].to_numpy(dtype=float)), 0.0
            )
            rows.append(_temporal_calibration_metric_row(
                f"{prefix}_HistoryMean", mode, seed, test, p_hm, mu_hm,
            ))
        for stem, gamma, use_flags in TEMPORAL_CALIB_SPECS:
            import time as _time
            _t0 = _time.time()
            X_tr = _temporal_calibration_features(train, flag_matrix, use_flags)
            booster = train_lgbm_classifier(
                X_tr[fit_idx], y_tr_bin[fit_idx], sample_weight[fit_idx],
                X_tr[val_idx], y_tr_bin[val_idx],
                use_focal=True, seed=seed, focal_gamma=gamma,
            )
            z_val = np.asarray(booster.predict(X_tr[val_idx]), dtype=float)
            calibrators = fit_probability_calibrators(z_val, y_tr_bin[val_idx])
            pos_mask = y_tr_bin > 0
            severity = train_lgbm_amount_model(
                X_tr[pos_mask], y_tr_amt[pos_mask],
                sample_weight=sample_weight[pos_mask],
                seed=seed, objective="huber", target_transform="log1p",
            ) if int(pos_mask.sum()) >= 5 else None
            for test in test_frames:
                X_te = _temporal_calibration_features(test, flag_matrix, use_flags)
                z_te = np.asarray(booster.predict(X_te), dtype=float)
                mu_hat = (
                    predict_lgbm_amount_model(severity, X_te)
                    if severity is not None else np.zeros(len(X_te), dtype=float)
                )
                for calib in ("none", "iso"):
                    p_hat = apply_probability_calibration(z_te, calib, calibrators)
                    rows.append(_temporal_calibration_metric_row(
                        f"{prefix}_{stem}_{calib}", mode, seed, test, p_hat, mu_hat,
                    ))
            print(
                f"[temporal-calibration] {mode} step_tag={step_tag} seed={seed} "
                f"{stem} done in {_time.time() - _t0:.1f}s",
                flush=True,
            )
    return rows


def compute_temporal_calibration_validation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout-stress and rolling-origin validation of the factorial calibration cells."""
    panel = build_temporal_stress_panel(df)
    flag_matrix, _ = build_cb_flag_features(df)

    rows: list[dict] = []
    train = panel[panel["step"].isin(TEMPORAL_TRAIN_STEPS)]
    test_frames = [
        panel[panel["step"] == s].reset_index(drop=True) for s in TEMPORAL_TEST_STEPS
    ]
    rows.extend(_run_temporal_calibration_block(
        "holdout", "Tmp", train, test_frames, flag_matrix, step_tag=99,
    ))
    for test_step in TEMPORAL_TEST_STEPS:
        train_ro = panel[panel["step"] < int(test_step)]
        test_ro = [panel[panel["step"] == int(test_step)].reset_index(drop=True)]
        rows.extend(_run_temporal_calibration_block(
            "rolling", "Roll", train_ro, test_ro, flag_matrix, step_tag=int(test_step),
        ))
    detail = pd.DataFrame(rows)
    keep = [
        "overall_auc_roc", "overall_aw_auc", "overall_ece", "overall_mae", "overall_crps",
        "A_mae", "A_aw_auc", "q5_capture_share", "q5_typea_missed_amt",
        "q10_typea_missed_amt", "rule_queue_frac", "rule_net_utility",
    ]
    summary = (
        detail.groupby(["config_id", "mode"], as_index=False)[keep].mean()
        if not detail.empty else pd.DataFrame()
    )
    return detail, summary


def compute_calibrator_transfer_check() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Transfer unweighted isotonic mappings from earlier labeled months.

    Base occurrence and severity predictions retain contemporaneous fitting.
    Only the calibration mapping is lagged (February 2020--January 2021).
    Together with Table A5, this supports separate timing checks rather than
    establishing a fully lagged calibrated monetary routing policy.
    """
    from sklearn.isotonic import IsotonicRegression

    def fit_iso(p: np.ndarray, y: np.ndarray):
        if len(y) < 100 or y.sum() < 10 or y.sum() == len(y):
            return None
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.clip(p, 1e-7, 1 - 1e-7), y)
        return iso

    rows: list[dict] = []
    n_steps = len(MONTH_COLS) - INITIAL_WINDOW
    for base in CALIB_TRANSFER_BASES:
        for seed in TEMPORAL_CALIB_SEEDS:
            history: list[tuple[np.ndarray, np.ndarray]] = []
            for step in range(n_steps):
                cur = _load_factorial_prediction(f"{base}_none", seed, step)
                if cur is None:
                    continue
                p_none = cur["p_hat"].to_numpy(dtype=float)
                mu = cur["mu_hat"].to_numpy(dtype=float)
                y_bin = cur["y_binary"].to_numpy(dtype=int)
                y_amt = cur["y_amount"].to_numpy(dtype=float)
                types = cur["type"].to_numpy(dtype=str)

                orig_idx = cur["orig_idx"].to_numpy(dtype=int) if "orig_idx" in cur.columns else np.arange(len(y_amt), dtype=int)

                def emit(variant: str, p_hat: np.ndarray) -> None:
                    row = {
                        "base_config": base,
                        "calib_variant": variant,
                        "seed": int(seed),
                        "step": int(step),
                        "overall_ece": compute_ece(y_bin, p_hat, n_bins=10),
                        "overall_mae": float(np.mean(np.abs(y_amt - p_hat * mu))),
                        "A_mae": float(np.mean(np.abs(
                            y_amt[types == "A"] - (p_hat * mu)[types == "A"]
                        ))),
                    }
                    row.update(compute_queue_metrics(p_hat, mu, y_amt, types, orig_idx=orig_idx))
                    rows.append(row)

                if step >= 1:
                    emit("none", p_none)
                    iso_cur = _load_factorial_prediction(f"{base}_iso", seed, step)
                    if iso_cur is not None:
                        emit("val_iso", iso_cur["p_hat"].to_numpy(dtype=float))
                    iso1 = fit_iso(*history[-1])
                    if iso1 is not None:
                        emit("lag1_iso", np.clip(
                            iso1.predict(np.clip(p_none, 1e-7, 1 - 1e-7)), 1e-7, 1 - 1e-7,
                        ))
                    p_pool = np.concatenate([h[0] for h in history])
                    y_pool = np.concatenate([h[1] for h in history])
                    iso_exp = fit_iso(p_pool, y_pool)
                    if iso_exp is not None:
                        emit("expanding_iso", np.clip(
                            iso_exp.predict(np.clip(p_none, 1e-7, 1 - 1e-7)), 1e-7, 1 - 1e-7,
                        ))
                history.append((p_none, y_bin))
    detail = pd.DataFrame(rows)
    keep = [
        "overall_ece", "overall_mae", "A_mae",
        "q5_captured_amt", "q5_typea_missed_amt", "q10_typea_missed_amt",
        "rule_queue_frac", "rule_net_utility",
    ]
    summary = (
        detail.groupby(["base_config", "calib_variant"], as_index=False)[keep].mean()
        if not detail.empty else pd.DataFrame()
    )
    return detail, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Decision-support value and Type A persistence analyses.")
    parser.add_argument("--data-path", type=str, default="", help="Optional path to card_transaction_SSMD.csv.")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help=(
            "Comma-separated analysis stages to run; sections are merged into the "
            "combined CSVs so other stages' outputs are preserved. Stages: "
            "budgeted, replacement, awauc, paired, dynamic, temporal, rolling, "
            "persistence, governance, factorial-policy, calib-temporal, calib-transfer. "
            "Default 'all' runs everything."
        ),
    )
    parser.add_argument("--skip-rolling-origin", action="store_true", help="Exclude the rolling stage.")
    parser.add_argument("--skip-governance", action="store_true", help="Exclude the governance stage.")
    parser.add_argument("--skip-factorial-policy", action="store_true", help="Exclude the factorial policy stage.")
    parser.add_argument("--skip-calibration-temporal", action="store_true", help="Exclude the calib-temporal stage.")
    parser.add_argument("--skip-calibrator-transfer", action="store_true", help="Exclude the calib-transfer stage.")
    parser.add_argument(
        "--factorial-only",
        action="store_true",
        help="Shorthand for --stages factorial-policy,calib-transfer,calib-temporal.",
    )
    args = parser.parse_args(argv)

    all_stages = [
        "budgeted", "replacement", "awauc", "paired", "dynamic", "temporal",
        "rolling", "persistence", "governance",
        "factorial-policy", "calib-temporal", "calib-transfer",
    ]
    if args.factorial_only:
        stages = ["factorial-policy", "calib-transfer", "calib-temporal"]
    elif args.stages.strip() == "all":
        stages = list(all_stages)
    else:
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        unknown = [s for s in stages if s not in all_stages]
        if unknown:
            raise SystemExit(f"Unknown stages: {unknown}; valid: {all_stages}")
    for flag, stage in (
        (args.skip_rolling_origin, "rolling"),
        (args.skip_governance, "governance"),
        (args.skip_factorial_policy, "factorial-policy"),
        (args.skip_calibration_temporal, "calib-temporal"),
        (args.skip_calibrator_transfer, "calib-transfer"),
    ):
        if flag and stage in stages:
            stages.remove(stage)

    import time as _time

    def _stage(name: str) -> bool:
        return name in stages

    def _log_stage(name: str, t0: float) -> None:
        print(f"[decision-support] stage {name} done in {_time.time() - t0:.1f}s", flush=True)

    out_dir = _analysis_dir()
    sections_detail: list[tuple[str, pd.DataFrame]] = []
    sections_summary: list[tuple[str, pd.DataFrame]] = []
    df = None

    def _panel():
        nonlocal df
        if df is None:
            df = load_panel_data(args.data_path or None)
        return df

    if _stage("budgeted"):
        t0 = _time.time()
        detail, budget_summary = compute_budgeted_monitoring_values()
        budget_paired = compute_budgeted_monitoring_paired_tests(detail)
        utility_detail, utility_summary = compute_budgeted_utility_values(detail)
        utility_key = select_key_utility_summary(utility_summary)
        later_detail, later_summary = compute_later_month_stress(detail)
        sections_detail += [
            ("budgeted_monitoring_value", detail),
            ("budgeted_monitoring_utility", utility_detail),
            ("later_month_budgeted_monitoring_value", later_detail),
        ]
        sections_summary += [
            ("budgeted_monitoring_value", budget_summary),
            ("budgeted_monitoring_value_paired_tests", budget_paired),
            ("budgeted_monitoring_utility", utility_summary),
            ("budgeted_monitoring_utility_key", utility_key),
            ("later_month_budgeted_monitoring_value", later_summary),
        ]
        _log_stage("budgeted", t0)

    if _stage("replacement"):
        t0 = _time.time()
        replacement_detail, replacement_summary, replacement_utility = compute_topk_replacement_values()
        replacement_utility_key = replacement_utility[np.isclose(replacement_utility["recovery_rate"], 0.10)].copy()
        sections_detail.append(("topk_replacement_value", replacement_detail))
        sections_summary += [
            ("topk_replacement_value", replacement_summary),
            ("topk_replacement_utility", replacement_utility),
            ("topk_replacement_utility_key", replacement_utility_key),
        ]
        _log_stage("replacement", t0)

    if _stage("awauc"):
        t0 = _time.time()
        aw_detail, aw_summary = compute_aw_auc_robustness()
        sections_detail.append(("winsorized_aw_auc", aw_detail))
        sections_summary.append(("winsorized_aw_auc", aw_summary))
        _log_stage("awauc", t0)

    if _stage("paired"):
        t0 = _time.time()
        paired_appendix, paired_summary = collect_existing_paired_statistical_tests()
        sections_detail.append(("paired_statistical_tests", paired_appendix))
        sections_summary.append(("paired_statistical_tests_key", paired_summary))
        _log_stage("paired", t0)

    if _stage("dynamic"):
        t0 = _time.time()
        dyn_detail, dyn_summary = compute_dynamic_type_a_window_analysis(_panel())
        sections_detail.append(("dynamic_type_a_window", dyn_detail))
        sections_summary.append(("dynamic_type_a_window", dyn_summary))
        _log_stage("dynamic", t0)

    if _stage("temporal"):
        t0 = _time.time()
        temporal_detail, temporal_summary, temporal_paired = compute_temporal_holdout_stress(_panel())
        sections_detail.append(("temporal_holdout_stress", temporal_detail))
        sections_summary += [
            ("temporal_holdout_stress", temporal_summary),
            ("temporal_holdout_stress_paired_tests", temporal_paired),
        ]
        _log_stage("temporal", t0)

    if _stage("rolling"):
        t0 = _time.time()
        rolling_detail, rolling_summary, rolling_paired = compute_rolling_origin_temporal_validation(_panel())
        sections_detail.append(("rolling_origin_temporal_validation", rolling_detail))
        sections_summary += [
            ("rolling_origin_temporal_validation", rolling_summary),
            ("rolling_origin_temporal_validation_paired_tests", rolling_paired),
        ]
        _log_stage("rolling", t0)

    if _stage("persistence"):
        t0 = _time.time()
        panel = build_type_a_persistence_panel(_panel())
        persistence_summary, persistence_regression, persistence_strata = compute_type_a_persistence_analysis(panel)
        sections_summary += [
            ("type_a_persistence", persistence_summary),
            ("type_a_persistence_regression", persistence_regression),
            ("type_a_persistence_strata", persistence_strata),
        ]
        _log_stage("persistence", t0)

    if _stage("governance"):
        t0 = _time.time()
        governance_detail, governance_summary = compute_governance_slice_audit(_panel())
        sections_detail.append(("governance_slice_audit", governance_detail))
        sections_summary.append(("governance_slice_audit", governance_summary))
        _log_stage("governance", t0)

    if _stage("factorial-policy"):
        t0 = _time.time()
        factorial_rule_summary, factorial_optimal, factorial_coverage = compute_factorial_policy_analysis()
        sections_summary += [
            ("factorial_decision_rule", factorial_rule_summary),
            ("factorial_optimal_capacity", factorial_optimal),
            ("factorial_low_typea_coverage", factorial_coverage),
        ]
        _log_stage("factorial-policy", t0)

    if _stage("calib-transfer"):
        t0 = _time.time()
        transfer_detail, transfer_summary = compute_calibrator_transfer_check()
        sections_detail.append(("calibrator_transfer", transfer_detail))
        sections_summary.append(("calibrator_transfer", transfer_summary))
        _log_stage("calib-transfer", t0)

    if _stage("calib-temporal"):
        t0 = _time.time()
        ct_detail, ct_summary = compute_temporal_calibration_validation(_panel())
        sections_detail.append(("temporal_calibration_validation", ct_detail))
        sections_summary.append(("temporal_calibration_validation", ct_summary))
        _log_stage("calib-temporal", t0)

    _merge_combined_csv(out_dir, "detail.csv", sections_detail)
    _merge_combined_csv(out_dir, "summary.csv", sections_summary)
    print(f"[decision-support] wrote sections for stages: {stages}", flush=True)


if __name__ == "__main__":
    main()
