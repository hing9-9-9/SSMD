# Description: Runs the two-part versus one-stage ablation.
# Input: data/card_transaction_SSMD.csv and optional CLI seed parameters.
# Output: results/ablation/detail.csv and results/ablation/summary.csv.
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from data import (
    INITIAL_WINDOW,
    MONTH_COLS,
    build_shared_split_map,
    build_raw_features,
    build_regression_target,
    build_target,
    classify_types,
    index_hash,
    load_panel_data,
    make_split_id,
)
from metrics import compute_all_eda_metrics, compute_one_stage_amount_metrics, monitoring_topk_indices
from models import _as_float32, predict_arch_a, predict_lgbm_amount_model, train_lgbm_amount_model
from paths import ABLATION_DIR, ensure_result_dirs
from stats import add_multiplicity_columns, paired_bootstrap_test, paired_signflip_test


ABLATION_CONFIGS = [
    {
        "config_id": "TP_BCE_G0",
        "family": "two_part",
        "loss": "bce",
        "group_level": 0,
        "type_feature": False,
        "objective": "positive_log_huber",
        "severity_head": "log_huber",
    },
    {
        "config_id": "TP_Focal_G0",
        "family": "two_part",
        "loss": "focal",
        "group_level": 0,
        "type_feature": False,
        "objective": "positive_log_huber",
        "severity_head": "log_huber",
    },
    {
        "config_id": "OS_Tweedie_G0",
        "family": "one_stage",
        "loss": "direct_amount",
        "group_level": 0,
        "type_feature": False,
        "objective": "tweedie",
        "severity_head": "direct_tweedie",
    },
]

SIGNIFICANCE_COMPARISONS = [
    ("TP_Focal_vs_TP_BCE", "TP_BCE_G0", "TP_Focal_G0"),
    ("TP_Focal_vs_OS_Tweedie", "OS_Tweedie_G0", "TP_Focal_G0"),
    ("TP_BCE_vs_OS_Tweedie", "OS_Tweedie_G0", "TP_BCE_G0"),
]

SUMMARY_METRICS = [
    "overall_auc_roc",
    "overall_aw_auc",
    "overall_aw_auc_log",
    "overall_tweedie_dev",
    "overall_rmse",
    "overall_mae",
    "overall_wape",
    "overall_capture_at_5",
    "overall_capture_at_10",
    "A_auc_roc",
    "A_aw_auc",
    "A_aw_auc_log",
    "A_tweedie_dev",
    "A_mae",
]

LOWER_BETTER = {
    "overall_tweedie_dev",
    "overall_rmse",
    "overall_mae",
    "overall_wape",
    "A_tweedie_dev",
    "A_mae",
}


def log(msg: str) -> None:
    return None


def _tag_frame(source_table: str, frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    if "source_table" in tagged.columns:
        tagged = tagged.drop(columns=["source_table"])
    tagged.insert(0, "source_table", source_table)
    return tagged


def _select_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {metric: metrics.get(metric, np.nan) for metric in SUMMARY_METRICS}


def run_ablation(
    df: pd.DataFrame,
    seeds: list[int],
    n_steps: int,
) -> pd.DataFrame:
    types = classify_types(df)
    n_rows = len(df)
    rows: list[dict] = []
    step_indices = list(range(n_steps))
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in step_indices}
    split_map = build_shared_split_map(n_rows, seeds, step_indices, y_by_step)

    for seed in seeds:
        log(f"--- Two-part vs one-stage seed={seed} ---")
        for step in range(n_steps):
            t_target = INITIAL_WINDOW + step
            month = MONTH_COLS[t_target]
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            if y_bin.sum() < 5:
                log(f"  step={step} month={month} skipped (positives={int(y_bin.sum())})")
                continue

            train_idx, test_idx = split_map[(int(seed), int(step))]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_tr_bin = y_bin[train_idx]
            y_te_bin = y_bin[test_idx]
            y_tr_amt = y_amt[train_idx]
            y_te_amt = y_amt[test_idx]
            types_tr = types.iloc[train_idx].to_numpy()
            types_te = types.iloc[test_idx].to_numpy()

            base = {
                "seed": int(seed),
                "step": int(step),
                "month": month,
                "n_test": int(len(test_idx)),
                "split_id": make_split_id(seed, step),
                "train_index_hash": index_hash(train_idx),
                "test_index_hash": index_hash(test_idx),
                "pos_rate": float(np.mean(y_te_bin)),
            }

            for config in ABLATION_CONFIGS:
                config_id = config["config_id"]
                if config["family"] == "two_part":
                    model_rng = np.random.RandomState(seed + 1_000 + step)
                    p_hat, mu_hat = predict_arch_a(
                        X_tr,
                        y_tr_bin,
                        y_tr_amt,
                        X_te,
                        types_tr,
                        use_focal=(config["loss"] == "focal"),
                        group_level=0,
                        seed=seed + step,
                        rng=model_rng,
                        severity_head=str(config.get("severity_head", "log_huber")),
                    )
                    metrics = _select_metrics(
                        compute_all_eda_metrics(p_hat, mu_hat, y_te_bin, y_te_amt, types_te)
                    )
                    total_amt = float(np.maximum(y_te_amt, 0.0).sum())
                    if total_amt > 0.0:
                        top5 = monitoring_topk_indices(p_hat * mu_hat, np.asarray(test_idx, dtype=int), 0.05)
                        metrics["overall_capture_at_5"] = float(np.maximum(y_te_amt[top5], 0.0).sum() / total_amt)
                else:
                    fitted = train_lgbm_amount_model(
                        X_tr,
                        y_tr_amt,
                        sample_weight=None,
                        seed=seed + step,
                        objective="tweedie",
                        target_transform="identity",
                        tweedie_variance_power=1.5,
                    )
                    amount_pred = predict_lgbm_amount_model(fitted, X_te)
                    metrics = _select_metrics(
                        compute_one_stage_amount_metrics(amount_pred, y_te_bin, y_te_amt, types_te)
                    )
                    total_amt = float(np.maximum(y_te_amt, 0.0).sum())
                    if total_amt > 0.0:
                        top5 = monitoring_topk_indices(amount_pred, np.asarray(test_idx, dtype=int), 0.05)
                        metrics["overall_capture_at_5"] = float(np.maximum(y_te_amt[top5], 0.0).sum() / total_amt)

                rows.append({
                    **base,
                    "config_id": config_id,
                    "family": config["family"],
                    "loss": config["loss"],
                    "group_level": int(config["group_level"]),
                    "type_feature": bool(config["type_feature"]),
                    "objective": config["objective"],
                    "severity_head": config.get("severity_head", ""),
                    **metrics,
                })

            log(f"  step={step} month={month} completed")

    return pd.DataFrame(rows)


def summarize_results(detail_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config in ABLATION_CONFIGS:
        sub = detail_df[detail_df["config_id"] == config["config_id"]]
        if sub.empty:
            continue
        row = dict(config)
        row["n_rows"] = int(len(sub))
        row["n_steps"] = int(sub["step"].nunique())
        row["n_seeds"] = int(sub["seed"].nunique())
        for metric in SUMMARY_METRICS:
            row[f"{metric}_mean"] = float(sub[metric].mean())
            row[f"{metric}_std"] = float(sub[metric].std())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_significance(detail_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comparison, cfg_a, cfg_b in SIGNIFICANCE_COMPARISONS:
        da = detail_df[detail_df["config_id"] == cfg_a]
        db = detail_df[detail_df["config_id"] == cfg_b]
        for metric in SUMMARY_METRICS:
            if metric not in da.columns or metric not in db.columns:
                continue
            merged = da[["seed", "step", metric]].merge(
                db[["seed", "step", metric]],
                on=["seed", "step"],
                suffixes=("_a", "_b"),
            ).dropna()
            if len(merged) < 2:
                continue
            a_step_vals = merged[f"{metric}_a"].to_numpy()
            b_step_vals = merged[f"{metric}_b"].to_numpy()
            if metric in LOWER_BETTER:
                step_stat = paired_bootstrap_test(b_step_vals, a_step_vals)
            else:
                step_stat = paired_bootstrap_test(a_step_vals, b_step_vals)
            seed_means = (
                merged.groupby("seed")[[f"{metric}_a", f"{metric}_b"]]
                .mean()
                .dropna()
                .reset_index()
            )
            stat = step_stat
            signflip = np.nan
            inference_unit = "step"
            if len(seed_means) >= 2:
                inference_unit = "seed"
                a_seed_vals = seed_means[f"{metric}_a"].to_numpy()
                b_seed_vals = seed_means[f"{metric}_b"].to_numpy()
                if metric in LOWER_BETTER:
                    stat = paired_bootstrap_test(b_seed_vals, a_seed_vals)
                    signflip = paired_signflip_test(b_seed_vals, a_seed_vals)
                else:
                    stat = paired_bootstrap_test(a_seed_vals, b_seed_vals)
                    signflip = paired_signflip_test(a_seed_vals, b_seed_vals)
            rows.append({
                "comparison": comparison,
                "config_a": cfg_a,
                "config_b": cfg_b,
                "metric": metric,
                "metric_direction": "lower_better" if metric in LOWER_BETTER else "higher_better",
                "inference_unit": inference_unit,
                "delta": stat["delta"],
                "ci_lower": stat["ci_lower"],
                "ci_upper": stat["ci_upper"],
                "p_value": stat["p_value"],
                "p_value_boot": stat["p_value"],
                "p_value_signflip": signflip,
                "step_delta": step_stat["delta"],
                "step_ci_lower": step_stat["ci_lower"],
                "step_ci_upper": step_stat["ci_upper"],
                "step_p_value_boot": step_stat["p_value"],
                "n_pairs": int(stat["n"]),
                "n_seed_pairs": int(len(seed_means)),
                "n_step_pairs": int(step_stat["n"]),
                "n_steps": int(merged["step"].nunique()),
                "n_seeds": int(merged["seed"].nunique()),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = add_multiplicity_columns(out, "p_value", "p_value")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the SSMD two-part vs one-stage ablation.")
    parser.add_argument("--data-path", type=str, default="", help="Optional path to card_transaction_SSMD.csv.")
    parser.add_argument("--seeds", type=str, default="42,52,62", help="Comma-separated random seeds.")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test helper. 0 means full 13 steps.")
    args = parser.parse_args(argv)

    ensure_result_dirs()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided.")

    n_steps_total = len(MONTH_COLS) - INITIAL_WINDOW
    n_steps = n_steps_total if args.max_steps <= 0 else min(args.max_steps, n_steps_total)
    df = load_panel_data(args.data_path or None)

    detail_df = run_ablation(df, seeds=seeds, n_steps=n_steps)
    if detail_df.empty:
        raise RuntimeError("No two-part vs one-stage results were produced.")

    summary_df = summarize_results(detail_df)
    significance_df = compute_significance(detail_df)

    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(ABLATION_DIR / "detail.csv", index=False)
    pd.concat(
        [
            _tag_frame("ablation_summary", summary_df),
            _tag_frame("ablation_significance", significance_df),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(ABLATION_DIR / "summary.csv", index=False)


if __name__ == "__main__":
    main()
