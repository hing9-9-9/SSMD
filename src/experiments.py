# Description: Runs model and baseline experiments for the SSMD review package.
# Input: data/card_transaction_SSMD.csv and optional CLI seed/task parameters.
# Output: results/internal summary, detail, prediction, and check artifacts.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from configs import MODEL_CONFIGS, MODEL_SIGNIFICANCE_COMPARISONS, ExperimentConfig
from sequence_models import predict_arch_b
from data import (
    FACTORIAL_FEATURE_SETS,
    INITIAL_WINDOW,
    MONTH_COLS,
    RANDOM_STATE,
    TYPE_ORDER,
    build_shared_split_map,
    build_factorial_features,
    build_features_with_decay,
    build_raw_features,
    build_regression_target,
    build_target,
    classify_types,
    compute_group_weights,
    index_hash,
    load_panel_data,
    make_split_id,
    rolling_split,
)
from metrics import compute_all_eda_metrics, compute_ece, compute_mce, compute_queue_metrics
from artifacts import (
    build_type_materiality_frame,
    build_prediction_frame,
    save_prediction_frame,
    type_a_gap_summary,
)
from models import (
    _as_float32,
    add_type_feature,
    apply_probability_calibration,
    fit_probability_calibrators,
    predict_lgbm_amount_model,
    train_lgbm_amount_model,
    train_lgbm_classifier,
    evaluate_global_threshold_metrics,
    evaluate_per_type_threshold_metrics,
    find_optimal_threshold_global,
    find_optimal_threshold_per_type,
    predict_arch_a,
    predict_arch_c,
)
from paths import (
    FACTORIAL_DIR,
    FACTORIAL_PREDICTIONS_DIR,
    INTERNAL_RESULTS_DIR,
    PREDICTIONS_DIR,
    ensure_result_dirs,
)
from stats import add_multiplicity_columns, paired_bootstrap_test, paired_signflip_test


def log(msg: str) -> None:
    return None


def _tag_result_frame(source_table: str, frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    if "source_table" in tagged.columns:
        tagged = tagged.drop(columns=["source_table"])
    tagged.insert(0, "source_table", source_table)
    return tagged


def _write_detail_table(frame: pd.DataFrame, source_table: str, replace_existing: bool = False) -> pd.DataFrame:
    path = INTERNAL_RESULTS_DIR / "detail.csv"
    out = _tag_result_frame(source_table, frame)
    if path.exists():
        prev = pd.read_csv(path)
        if "config_id" in prev.columns and "config_id" in out.columns:
            new_ids = set(out["config_id"].astype(str))
            prev = prev[~prev["config_id"].astype(str).isin(new_ids)]
        elif "source_table" in prev.columns:
            prev = prev[prev["source_table"].astype(str) != source_table]
        out = pd.concat([prev, out], ignore_index=True, sort=False)
    sort_cols = [c for c in ("config_id", "seed", "step") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    out.to_csv(path, index=False)
    return out


def _write_summary_table(
    sections: list[tuple[str, pd.DataFrame]],
    *,
    replace_sources: set[str],
    replace_config_ids: set[str] | None = None,
) -> pd.DataFrame:
    path = INTERNAL_RESULTS_DIR / "summary.csv"
    frames = [_tag_result_frame(source_table, frame) for source_table, frame in sections if frame is not None and len(frame) > 0]
    new = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if path.exists():
        prev = pd.read_csv(path)
        if "source_table" in prev.columns:
            source_mask = prev["source_table"].astype(str).isin(replace_sources)
            if replace_config_ids:
                id_mask = pd.Series(False, index=prev.index)
                if "config_id" in prev.columns:
                    id_mask = id_mask | prev["config_id"].astype(str).isin(replace_config_ids)
                if "config_b" in prev.columns:
                    id_mask = id_mask | prev["config_b"].astype(str).isin(replace_config_ids)
                prev = prev[~(source_mask & id_mask)]
            else:
                prev = prev[~source_mask]
        else:
            prev = pd.DataFrame()
        if not new.empty:
            new = pd.concat([prev, new], ignore_index=True, sort=False)
        else:
            new = prev
    new.to_csv(path, index=False)
    return new


def build_feature_frame(df: pd.DataFrame, t_target: int, decay_mode: str) -> pd.DataFrame:
    if decay_mode in ("raw", "none", "", None):
        return build_raw_features(df, t_target)
    if decay_mode == "exp":
        return build_features_with_decay(df, t_target, decay_type="exponential", decay_lambda=0.1)
    raise ValueError(f"Unsupported decay_mode={decay_mode!r}")


def save_predictions(
    step: int,
    config_id: str,
    seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    p_hat: np.ndarray,
    mu_hat: np.ndarray,
    y_true_binary: np.ndarray,
    y_true_amount: np.ndarray,
    types: np.ndarray,
    month: str,
) -> tuple[Path, dict[str, float]]:
    df_pred = build_prediction_frame(
        test_idx=test_idx,
        p_hat=p_hat,
        mu_hat=mu_hat,
        y_binary=y_true_binary,
        y_amount=y_true_amount,
        types=types,
        step=step,
        seed=seed,
        month=month,
        config_id=config_id,
        experiment_id=config_id,
        mode="model",
        base_config_id=config_id,
        train_idx=train_idx,
    )
    gap = type_a_gap_summary(df_pred, threshold=0.5)
    out_path = PREDICTIONS_DIR / f"seed_{seed}_step_{step:02d}_{config_id}.parquet"
    return save_prediction_frame(df_pred, out_path), gap


def phase_0_dataset_check(df: pd.DataFrame, types: pd.Series) -> dict:
    checks = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "type_counts": {t: int((types == t).sum()) for t in TYPE_ORDER},
        "leakage_checks": [],
        "positive_rate_checks": [],
    }
    for t_target in (12, 16, 24):
        feature_cols = [f"m_{c}" for c in MONTH_COLS[:t_target]]
        target_col = MONTH_COLS[t_target]
        overlap = sorted(set(feature_cols) & {f"m_{target_col}"})
        checks["leakage_checks"].append({
            "t_target": int(t_target),
            "target_month": target_col,
            "feature_target_overlap": overlap,
            "pass": len(overlap) == 0,
        })
    for step in (0, 6, 12):
        t_target = INITIAL_WINDOW + step
        y = build_target(df, t_target)
        checks["positive_rate_checks"].append({
            "step": int(step),
            "month": MONTH_COLS[t_target],
            "n_positive": int(y.sum()),
            "positive_rate": float(np.mean(y)),
        })
    return checks


def run_single_config(
    df: pd.DataFrame,
    types: pd.Series,
    config: ExperimentConfig,
    seed: int,
    n_steps: int,
    split_map: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    """Evaluate contemporaneous target-month outcomes across held-out customers.

    Predictors precede the target month; both fitted heads use that month's
    training-customer outcomes. This is the main cross-customer evaluation.
    """
    use_focal = config.loss == "focal"
    rng_main = np.random.RandomState(seed)
    rng_val = np.random.RandomState(seed + 1)
    n_rows = len(df)
    rows: list[dict] = []

    log(
        f"  Config={config.config_id} arch={config.arch} loss={config.loss} "
        f"group={config.group_level} type_feature={config.type_feature} "
        f"per_type_thresh={config.per_type_thresh} decay={config.decay_mode} "
        f"platt={config.use_platt} layers={config.arch_layers} "
        f"severity_head={config.severity_head} seed={seed}"
    )

    for step in range(n_steps):
        t_target = INITIAL_WINDOW + step
        month = MONTH_COLS[t_target]

        y_bin = build_target(df, t_target)
        y_amt = build_regression_target(df, t_target)

        if y_bin.sum() < 5:
            log(f"    step={step} month={month} skipped (positives={int(y_bin.sum())})")
            continue

        train_idx, test_idx = split_map[(int(seed), int(step))]
        df_tr = df.iloc[train_idx]
        df_te = df.iloc[test_idx]
        y_tr_bin = y_bin[train_idx]
        y_te_bin = y_bin[test_idx]
        y_tr_amt = y_amt[train_idx]
        y_te_amt = y_amt[test_idx]
        types_tr = types.iloc[train_idx].to_numpy()
        types_te = types.iloc[test_idx].to_numpy()

        if config.arch == "A":
            X_df = build_feature_frame(df, t_target, config.decay_mode)
            X_tr_df = X_df.iloc[train_idx]
            X_te_df = X_df.iloc[test_idx]
            X_tr = _as_float32(X_tr_df)
            X_te_history = _as_float32(X_te_df)
            X_te = X_te_history
            if config.type_feature:
                X_tr = add_type_feature(X_tr, types_tr)
                X_te = add_type_feature(X_te, types_te)
            p_hat, mu_hat = predict_arch_a(
                X_tr, y_tr_bin, y_tr_amt, X_te, types_tr,
                use_focal, config.group_level, seed, rng_main,
                severity_head=config.severity_head,
                history_X_te=X_te_history,
            )
        elif config.arch == "B":
            p_hat, mu_hat = predict_arch_b(
                df_tr,
                df_te,
                y_tr_bin,
                y_tr_amt,
                y_te_bin,
                y_te_amt,
                types_tr,
                types_te,
                t_target,
                n_layers=config.arch_layers,
                group_level=config.group_level,
                seed=seed + step,
                rng=rng_main,
            )
        elif config.arch == "C":
            X_df = build_feature_frame(df, t_target, config.decay_mode)
            X_tr_df = X_df.iloc[train_idx]
            X_te_df = X_df.iloc[test_idx]
            X_tr = _as_float32(X_tr_df)
            X_te = _as_float32(X_te_df)
            if config.type_feature:
                X_tr = add_type_feature(X_tr, types_tr)
                X_te = add_type_feature(X_te, types_te)
            p_hat, mu_hat = predict_arch_c(
                X_tr, y_tr_bin, y_tr_amt, X_te,
                df_tr, df_te, types_tr, types_te, t_target,
                use_focal, config.group_level, config.use_platt, seed, rng_main,
                severity_head=config.severity_head,
            )
        else:
            raise ValueError(f"Unsupported architecture={config.arch!r}")

        threshold_metrics: dict[str, float] = {}
        global_threshold_metrics: dict[str, float] = {}
        global_threshold = np.nan
        thresholds: dict[str, float] = {}
        if config.per_type_thresh:
            inner_idx, val_idx = rolling_split(len(y_tr_bin), rng_val, train_ratio=0.8, stratify_labels=y_tr_bin)
            types_val = types_tr[val_idx]
            y_val_bin = y_tr_bin[val_idx]
            if config.arch == "A":
                X_df = build_feature_frame(df, t_target, config.decay_mode)
                X_tr_df = X_df.iloc[train_idx]
                X_tr = _as_float32(X_tr_df)
                if config.type_feature:
                    X_tr = add_type_feature(X_tr, types_tr)
                X_inner = X_tr[inner_idx]
                X_val = X_tr[val_idx]
                X_val_history = _as_float32(X_tr_df.iloc[val_idx])
                p_val, _ = predict_arch_a(
                    X_inner, y_tr_bin[inner_idx], y_tr_amt[inner_idx], X_val,
                    types_tr[inner_idx], use_focal, config.group_level, seed, rng_val,
                    severity_head=config.severity_head,
                    history_X_te=X_val_history,
                )
            elif config.arch == "B":
                p_val, _ = predict_arch_b(
                    df_tr.iloc[inner_idx],
                    df_tr.iloc[val_idx],
                    y_tr_bin[inner_idx],
                    y_tr_amt[inner_idx],
                    y_tr_bin[val_idx],
                    y_tr_amt[val_idx],
                    types_tr[inner_idx],
                    types_tr[val_idx],
                    t_target,
                    n_layers=config.arch_layers,
                    group_level=config.group_level,
                    seed=seed + 10_000 + step,
                    rng=rng_val,
                )
            else:
                X_df = build_feature_frame(df, t_target, config.decay_mode)
                X_tr_df = X_df.iloc[train_idx]
                X_tr = _as_float32(X_tr_df)
                if config.type_feature:
                    X_tr = add_type_feature(X_tr, types_tr)
                X_inner = X_tr[inner_idx]
                X_val = X_tr[val_idx]
                p_val, _ = predict_arch_c(
                    X_inner, y_tr_bin[inner_idx], y_tr_amt[inner_idx], X_val,
                    df_tr.iloc[inner_idx], df_tr.iloc[val_idx],
                    types_tr[inner_idx], types_tr[val_idx], t_target,
                    use_focal, config.group_level, config.use_platt, seed, rng_val,
                    severity_head=config.severity_head,
                )
            global_threshold = find_optimal_threshold_global(y_val_bin, p_val)
            global_threshold_metrics = evaluate_global_threshold_metrics(y_te_bin, p_hat, types_te, global_threshold)
            thresholds = find_optimal_threshold_per_type(y_val_bin, p_val, types_val)
            threshold_metrics = evaluate_per_type_threshold_metrics(y_te_bin, p_hat, types_te, thresholds)

        _, gap_metrics = save_predictions(step, config.config_id, seed, train_idx, test_idx, p_hat, mu_hat, y_te_bin, y_te_amt, types_te, month)
        metrics = compute_all_eda_metrics(p_hat, mu_hat, y_te_bin, y_te_amt, types_te, orig_idx=test_idx)

        row = {
            "config_id": config.config_id,
            "arch": config.arch,
            "loss": config.loss,
            "group_level": config.group_level,
            "type_feature": config.type_feature,
            "per_type_thresh": config.per_type_thresh,
            "decay_mode": config.decay_mode,
            "use_platt": config.use_platt,
            "arch_layers": int(config.arch_layers),
            "severity_head": config.severity_head,
            "seed": int(seed),
            "step": int(step),
            "month": month,
            "n_test": int(len(test_idx)),
            "split_id": make_split_id(seed, step),
            "train_index_hash": index_hash(train_idx),
            "test_index_hash": index_hash(test_idx),
            "pos_rate": float(np.mean(y_te_bin)),
            **metrics,
            **gap_metrics,
            **global_threshold_metrics,
            **threshold_metrics,
        }
        row["thresh_global"] = global_threshold
        for type_name, value in thresholds.items():
            row[f"thresh_{type_name}"] = value
        rows.append(row)
        log(
            f"    step={step} month={month} "
            f"AUC={metrics.get('overall_auc_roc', float('nan')):.4f} "
            f"CRPS={metrics.get('overall_crps', float('nan')):.1f} "
            f"AW-AUC={metrics.get('overall_aw_auc', float('nan')):.4f}"
        )
    return rows


def summarize_model_results(detail_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "overall_auc_roc", "overall_crps", "overall_aw_auc", "overall_aw_auc_log",
        "overall_tweedie_dev", "overall_rmse", "overall_mae", "overall_wape",
        "overall_rmsle", "overall_pinball_q50", "overall_pinball_q90",
        "overall_bias_ratio", "overall_mbe", "overall_capture_at_5", "overall_capture_at_10",
        "overall_f1_opt", "overall_mcc_opt",
        "A_auc_roc", "A_crps", "A_aw_auc", "A_aw_auc_log", "A_tweedie_dev",
        "A_rmse", "A_mae", "A_wape", "A_pinball_q90", "A_bias_ratio", "A_f1_opt",
        "overall_f1_globalval", "overall_mcc_globalval", "A_f1_globalval", "A_mcc_globalval",
        "overall_f1_thresh", "overall_mcc_thresh", "A_f1_thresh", "A_mcc_thresh",
        "type_a_low_recall", "type_a_high_recall", "type_a_low_high_recall_gap",
        "type_a_low_mae", "type_a_high_mae", "type_a_high_minus_low_mae_gap",
    ]
    rows = []
    for config in MODEL_CONFIGS:
        sub = detail_df[detail_df["config_id"] == config.config_id]
        if len(sub) == 0:
            continue
        row = config.to_dict()
        row["n_rows"] = int(len(sub))
        row["n_steps"] = int(sub["step"].nunique()) if "step" in sub.columns else len(sub)
        row["n_seeds"] = int(sub["seed"].nunique()) if "seed" in sub.columns else 1
        for metric in metric_cols:
            if metric in sub.columns:
                row[f"{metric}_mean"] = float(sub[metric].mean())
                row[f"{metric}_std"] = float(sub[metric].std())
        rows.append(row)
    return pd.DataFrame(rows)


def persist_model_outputs(
    detail_df: pd.DataFrame,
    replace_existing: bool,
    type_materiality_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_df = detail_df.copy()
    sort_cols = [c for c in ("config_id", "seed", "step") if c in out_df.columns]
    out_df = out_df.sort_values(sort_cols).reset_index(drop=True)
    out_df = _write_detail_table(out_df, "internal_detail", replace_existing=replace_existing)

    summary_df = summarize_model_results(out_df)

    summary_seed_df = summarize_model_results_by_seed(out_df)
    significance_df = compute_internal_significance(out_df)
    sections = [
        ("internal_summary", summary_df),
        ("internal_by_seed", summary_seed_df),
        ("internal_significance", significance_df),
    ]
    if type_materiality_df is not None and len(type_materiality_df) > 0:
        sections.append(("type_materiality", type_materiality_df))
    _write_summary_table(
        sections,
        replace_sources={
            "internal_summary",
            "internal_by_seed",
            "internal_significance",
            "type_materiality",
        },
    )
    return out_df, summary_df, significance_df


def summarize_model_results_by_seed(detail_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "overall_auc_roc", "overall_crps", "overall_aw_auc", "overall_aw_auc_log", "overall_tweedie_dev",
        "overall_wape", "overall_rmsle", "overall_pinball_q90", "overall_capture_at_5",
        "overall_f1_opt", "overall_mcc_opt", "overall_f1_globalval", "overall_mcc_globalval",
        "A_aw_auc", "A_aw_auc_log",
    ]
    rows = []
    if "seed" not in detail_df.columns:
        return pd.DataFrame(rows)
    for seed, d_seed in detail_df.groupby("seed"):
        for config in MODEL_CONFIGS:
            sub = d_seed[d_seed["config_id"] == config.config_id]
            if len(sub) == 0:
                continue
            row = {"seed": int(seed), "config_id": config.config_id, "n_steps": int(sub["step"].nunique())}
            for metric in metrics:
                if metric in sub.columns:
                    row[f"{metric}_mean"] = float(sub[metric].mean())
                    row[f"{metric}_std"] = float(sub[metric].std())
            rows.append(row)
    return pd.DataFrame(rows)


def compute_internal_significance(detail_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "overall_auc_roc", "overall_crps", "overall_aw_auc", "overall_aw_auc_log", "overall_tweedie_dev",
        "overall_rmse", "overall_mae", "overall_wape", "overall_rmsle",
        "overall_pinball_q90", "overall_capture_at_5", "overall_capture_at_10",
        "A_crps", "A_tweedie_dev", "A_mae", "A_aw_auc", "A_aw_auc_log",
        "type_a_low_high_recall_gap",
    ]
    lower_better = {
        "overall_crps", "overall_tweedie_dev", "overall_rmse", "overall_mae",
        "overall_wape", "overall_rmsle", "overall_pinball_q90",
        "A_crps", "A_tweedie_dev", "A_mae", "type_a_low_high_recall_gap",
    }
    rows = []
    for comparison, cfg_a, cfg_b in MODEL_SIGNIFICANCE_COMPARISONS:
        da = detail_df[detail_df["config_id"] == cfg_a]
        db = detail_df[detail_df["config_id"] == cfg_b]
        for metric in metrics:
            if metric not in da.columns or metric not in db.columns:
                continue
            key_cols = ["seed", "step"] if "seed" in da.columns and "seed" in db.columns else ["step"]
            ma = da[key_cols + [metric]].dropna().copy()
            mb = db[key_cols + [metric]].dropna().copy()
            merged = ma.merge(mb, on=key_cols, suffixes=("_a", "_b"))
            if len(merged) < 2:
                continue
            a_step_vals = merged[f"{metric}_a"].to_numpy()
            b_step_vals = merged[f"{metric}_b"].to_numpy()
            if metric in lower_better:
                step_stat = paired_bootstrap_test(b_step_vals, a_step_vals)
            else:
                step_stat = paired_bootstrap_test(a_step_vals, b_step_vals)

            seed_stat = step_stat
            seed_signflip = np.nan
            inference_unit = "step"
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
                    inference_unit = "seed"
                    a_seed_vals = seed_means[f"{metric}_a"].to_numpy(dtype=float)
                    b_seed_vals = seed_means[f"{metric}_b"].to_numpy(dtype=float)
                    if metric in lower_better:
                        seed_stat = paired_bootstrap_test(b_seed_vals, a_seed_vals)
                        seed_signflip = paired_signflip_test(b_seed_vals, a_seed_vals)
                    else:
                        seed_stat = paired_bootstrap_test(a_seed_vals, b_seed_vals)
                        seed_signflip = paired_signflip_test(a_seed_vals, b_seed_vals)
            rows.append({
                "comparison": comparison,
                "config_a": cfg_a,
                "config_b": cfg_b,
                "metric": metric,
                "metric_direction": "lower_better" if metric in lower_better else "higher_better",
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
                "n_steps": int(merged["step"].nunique()),
                "n_seeds": int(merged["seed"].nunique()) if "seed" in merged.columns else 1,
            })
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out = add_multiplicity_columns(out, "p_value", "p_value")
    return out

def run_model_experiment_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the SSMD model experiment.")
    parser.add_argument("--data-path", type=str, default="", help="Optional path to card_transaction_SSMD.csv.")
    parser.add_argument("--seeds", type=str, default="42,52,62", help="Comma-separated random seeds.")
    parser.add_argument("--max-configs", type=int, default=0, help="Smoke-test helper. 0 means all configs.")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test helper. 0 means full 13 steps.")
    parser.add_argument("--config-ids", type=str, default="", help="Optional comma-separated config IDs.")
    parser.add_argument("--replace-existing", action="store_true", help="Replace existing detail file.")
    args, _ = parser.parse_known_args(argv)

    ensure_result_dirs()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided.")

    configs = list(MODEL_CONFIGS)
    if args.config_ids:
        wanted = {item.strip() for item in args.config_ids.split(",") if item.strip()}
        configs = [cfg for cfg in configs if cfg.config_id in wanted]
        missing = sorted(wanted - {cfg.config_id for cfg in configs})
        if missing:
            raise ValueError(f"Unknown config IDs: {missing}")
    elif args.max_configs > 0:
        configs = configs[:args.max_configs]
    if not configs:
        raise ValueError("No configs selected.")

    n_steps_total = len(MONTH_COLS) - INITIAL_WINDOW
    n_steps = n_steps_total if args.max_steps <= 0 else min(args.max_steps, n_steps_total)

    log("=" * 70)
    log("SSMD model experiment")
    log(f"Seeds: {seeds}")
    log(f"Configs: {[cfg.config_id for cfg in configs]}")
    log(f"Steps: {n_steps}/{n_steps_total}")
    log("=" * 70)

    df = load_panel_data(args.data_path or None)
    types = classify_types(df)
    step_indices = list(range(n_steps))
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in step_indices}
    split_map = build_shared_split_map(len(df), seeds, step_indices, y_by_step)

    if args.replace_existing:
        for path in PREDICTIONS_DIR.glob("seed_*_step_*_*"):
            if path.is_file():
                path.unlink()

    checks = phase_0_dataset_check(df, types)
    (INTERNAL_RESULTS_DIR / "dataset_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    all_rows: list[dict] = []
    detail_df = pd.DataFrame()
    summary_df = pd.DataFrame()
    for seed in seeds:
        log(f"\n--- Seed {seed} ---")
        for config in configs:
            rows = run_single_config(df, types, config, seed=seed, n_steps=n_steps, split_map=split_map)
            all_rows.extend(rows)
            log(f"  -> {config.config_id}: {len(rows)} completed steps")
            if all_rows:
                detail_df, summary_df, _ = persist_model_outputs(pd.DataFrame(all_rows), replace_existing=args.replace_existing)

    if not all_rows:
        raise RuntimeError("No model results were produced.")

    if detail_df.empty:
        detail_df, summary_df, _ = persist_model_outputs(pd.DataFrame(all_rows), replace_existing=args.replace_existing)

    materiality = build_type_materiality_frame(df)
    detail_df, summary_df, _ = persist_model_outputs(
        pd.DataFrame(all_rows),
        replace_existing=args.replace_existing,
        type_materiality_df=materiality,
    )

    log("\nKey results (config means)")
    for _, row in summary_df.iterrows():
        log(
            f"  {row['config_id']:<16s} "
            f"AUC={row.get('overall_auc_roc_mean', float('nan')):.4f} "
            f"CRPS={row.get('overall_crps_mean', float('nan')):.1f} "
            f"AW-AUC={row.get('overall_aw_auc_mean', float('nan')):.4f}"
        )



import argparse
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data import (
    INITIAL_WINDOW,
    MONTH_COLS,
    build_shared_split_map,
    build_raw_features,
    build_regression_target,
    build_target,
    classify_types,
    load_panel_data,
    rolling_split,
)
from artifacts import (
    PRIMARY_SUMMARY_METRICS,
    build_prediction_frame,
    compute_significance_table,
    load_internal_frame,
    save_prediction_frame,
    summarize_by_seed,
    summarize_detail,
    type_a_gap_summary,
)
from metrics import compute_all_eda_metrics
from models import _as_float32
from paths import repo_relative


DEFAULT_SEEDS = [42, 52, 62]
DEFAULT_SSMD_COMPARISONS = [
    "A_BCE_G0",
    "A_Focal_G0",
    "A_Focal_G0_RawAmount",
    "A_Focal_G0_HistSeverity",
    "A_Focal_G2",
]


@dataclass(frozen=True)
class ClassicalBaselineSpec:
    config_id: str
    arch: str
    loss: str
    family: str
    occurrence_model: str
    severity_model: str
    group_level: int = 0
    type_feature: bool = False
    per_type_thresh: bool = False
    decay_mode: str = "raw"
    use_platt: bool = False
    arch_layers: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


LR_BASELINE_SPECS = [
    ClassicalBaselineSpec(
        config_id="LR_two_part",
        arch="LR",
        loss="logistic_loglinear",
        family="lr_two_part",
        occurrence_model="logistic_l2",
        severity_model="log_linear",
    ),
]


SPARSE_BASELINE_SPECS = [
    ClassicalBaselineSpec(
        config_id="LASSO_two_part",
        arch="LR",
        loss="logistic_l1_lasso",
        family="lasso_two_part",
        occurrence_model="logistic_l1",
        severity_model="lasso",
    ),
]


CART_BASELINE_SPECS = [
    ClassicalBaselineSpec(
        config_id="CART_two_part",
        arch="CART",
        loss="cart",
        family="cart_two_part",
        occurrence_model="cart",
        severity_model="cart",
    ),
]


HISTORY_BASELINE_SPECS = [
    ClassicalBaselineSpec(
        config_id="HistoryMean",
        arch="History",
        loss="deterministic_history",
        family="history_mean",
        occurrence_model="history_positive_rate",
        severity_model="history_positive_mean",
    ),
    ClassicalBaselineSpec(
        config_id="PrevMonth_persistence",
        arch="History",
        loss="deterministic_persistence",
        family="prev_month_persistence",
        occurrence_model="prev_month_positive",
        severity_model="prev_month_amount",
    ),
]


def parse_seed_list(raw: str) -> list[int]:
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided.")
    return seeds


def _fit_scaled_features(X_train_df, X_test_df) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(_as_float32(X_train_df))
    X_test = scaler.transform(_as_float32(X_test_df))
    return X_train, X_test


def _constant_prob(y_train_bin: np.ndarray, n_test: int) -> np.ndarray:
    rate = float(np.clip(np.mean(y_train_bin), 1e-7, 1.0 - 1e-7))
    return np.full(n_test, rate, dtype=float)


def _constant_amount(y_train_amt: np.ndarray, y_train_bin: np.ndarray, n_test: int) -> np.ndarray:
    pos = np.asarray(y_train_amt, dtype=float)[np.asarray(y_train_bin, dtype=int) > 0]
    mean_pos = float(np.mean(pos)) if len(pos) > 0 else 0.0
    return np.full(n_test, max(mean_pos, 0.0), dtype=float)


def _bounded_leaf_size(n_samples: int, minimum: int, frac: float) -> int:
    if n_samples <= 2:
        return 1
    proposed = max(minimum, int(np.ceil(frac * n_samples)))
    return max(1, min(proposed, max(1, n_samples // 4)))


def _build_occurrence_model(spec: ClassicalBaselineSpec, n_train: int, seed: int):
    if spec.occurrence_model == "logistic_l2":
        return LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    if spec.occurrence_model == "logistic_l1":
        return LogisticRegression(
            C=0.1,
            l1_ratio=1.0,
            solver="saga",
            class_weight="balanced",
            max_iter=2000,
            tol=1e-3,
            random_state=seed,
        )
    if spec.occurrence_model == "logistic_enet":
        return LogisticRegression(
            C=0.1,
            l1_ratio=0.5,
            solver="saga",
            class_weight="balanced",
            max_iter=2000,
            tol=1e-3,
            random_state=seed,
        )
    if spec.occurrence_model == "cart":
        return DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=_bounded_leaf_size(n_train, minimum=200, frac=0.002),
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unsupported occurrence_model={spec.occurrence_model!r}")


def _build_severity_model(spec: ClassicalBaselineSpec, n_pos: int, seed: int):
    if spec.severity_model == "log_linear":
        return LinearRegression()
    if spec.severity_model == "lasso":
        return Lasso(alpha=0.01, max_iter=5000)
    if spec.severity_model == "elasticnet":
        return ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=seed)
    if spec.severity_model == "cart":
        return DecisionTreeRegressor(
            max_depth=4,
            min_samples_leaf=_bounded_leaf_size(n_pos, minimum=50, frac=0.01),
            random_state=seed,
        )
    raise ValueError(f"Unsupported severity_model={spec.severity_model!r}")


def fit_predict_two_part_baseline(
    spec: ClassicalBaselineSpec,
    X_train_df,
    y_train_bin: np.ndarray,
    y_train_amt: np.ndarray,
    X_test_df,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool | int | str]]:
    y_train_bin = np.asarray(y_train_bin, dtype=int)
    y_train_amt = np.asarray(y_train_amt, dtype=float)
    n_test = len(X_test_df)
    pos_mask = y_train_bin > 0

    extra: dict[str, float | bool | int | str] = {
        "used_fallback_cls": False,
        "used_fallback_reg": False,
        "occurrence_model": spec.occurrence_model,
        "severity_model": spec.severity_model,
        "positive_train_n": int(pos_mask.sum()),
    }

    use_scaled = spec.family in {"lr_two_part", "lasso_two_part", "elasticnet_two_part"}
    if use_scaled:
        X_train, X_test = _fit_scaled_features(X_train_df, X_test_df)
    else:
        X_train = _as_float32(X_train_df)
        X_test = _as_float32(X_test_df)

    if len(np.unique(y_train_bin)) < 2:
        p_hat = _constant_prob(y_train_bin, n_test)
        extra["used_fallback_cls"] = True
    else:
        cls = _build_occurrence_model(spec, len(y_train_bin), seed)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                cls.fit(X_train, y_train_bin)
            p_hat = np.clip(cls.predict_proba(X_test)[:, 1], 1e-7, 1.0 - 1e-7)
        except Exception:
            p_hat = _constant_prob(y_train_bin, n_test)
            extra["used_fallback_cls"] = True

    if int(pos_mask.sum()) < 5:
        mu_hat = _constant_amount(y_train_amt, y_train_bin, n_test)
        extra["used_fallback_reg"] = True
        return p_hat, np.maximum(mu_hat, 0.0), extra

    reg = _build_severity_model(spec, int(pos_mask.sum()), seed)
    try:
        X_pos = X_train[pos_mask]
        y_pos = np.log1p(np.maximum(y_train_amt[pos_mask], 0.0))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            reg.fit(X_pos, y_pos)
        log_pred = np.asarray(reg.predict(X_test), dtype=float)
        upper_log = float(np.quantile(y_pos, 0.995) + 0.5)
        log_pred = np.clip(log_pred, 0.0, upper_log)
        mu_hat = np.maximum(np.expm1(log_pred), 0.0)
    except Exception:
        mu_hat = _constant_amount(y_train_amt, y_train_bin, n_test)
        extra["used_fallback_reg"] = True

    return p_hat, np.maximum(mu_hat, 0.0), extra


def predict_history_baseline(
    spec: ClassicalBaselineSpec,
    df: pd.DataFrame,
    t_target: int,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool | int | str]]:
    history_months = MONTH_COLS[:t_target]
    hist = df.iloc[test_idx][history_months].fillna(0).clip(lower=0).to_numpy(dtype=float)
    n_test = len(test_idx)
    extra: dict[str, float | bool | int | str] = {
        "used_fallback_cls": False,
        "used_fallback_reg": False,
        "occurrence_model": spec.occurrence_model,
        "severity_model": spec.severity_model,
        "positive_train_n": -1,
        "lookback_months": int(len(history_months)),
        "history_start_month": history_months[0],
        "history_end_month": history_months[-1],
    }

    if spec.family == "history_mean":
        positive_hist = hist > 0
        p_hat = positive_hist.mean(axis=1) if hist.shape[1] else np.zeros(n_test, dtype=float)
        pos_sum = hist.sum(axis=1) if hist.shape[1] else np.zeros(n_test, dtype=float)
        pos_count = positive_hist.sum(axis=1) if hist.shape[1] else np.zeros(n_test, dtype=int)
        mu_hat = np.divide(pos_sum, pos_count, out=np.zeros(n_test, dtype=float), where=pos_count > 0)
        return np.clip(p_hat, 0.0, 1.0), np.maximum(mu_hat, 0.0), extra

    if spec.family == "prev_month_persistence":
        prev_amount = hist[:, -1] if hist.shape[1] else np.zeros(n_test, dtype=float)
        p_hat = (prev_amount > 0).astype(float)
        mu_hat = np.maximum(prev_amount, 0.0)
        return p_hat, mu_hat, extra

    raise ValueError(f"Unsupported history baseline family={spec.family!r}")


def infer_mode(seeds: list[int], step_indices: list[int]) -> str:
    full_steps = len(MONTH_COLS) - INITIAL_WINDOW
    if len(seeds) == 1 and len(step_indices) <= 2:
        return "smoke"
    if len(seeds) <= 2 and len(step_indices) < full_steps:
        return "discovery"
    if len(step_indices) == full_steps and len(seeds) >= 3:
        return "full"
    return "custom"


def run_classical_baseline_experiment(
    *,
    specs: list[ClassicalBaselineSpec],
    output_dir: Path,
    experiment_slug: str,
    experiment_name: str,
    paper_role: str,
    objective: str,
    comparisons: list[str],
    extra_notes: list[str],
    data_path: str | None = None,
    seeds: list[int] | None = None,
    max_steps: int = 0,
) -> dict[str, pd.DataFrame]:
    seeds = list(seeds or [42, 52, 62])
    n_steps_total = len(MONTH_COLS) - INITIAL_WINDOW
    n_steps = n_steps_total if max_steps <= 0 else min(max_steps, n_steps_total)
    step_indices = list(range(n_steps))
    mode = infer_mode(seeds, step_indices)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        for path in pred_dir.glob(f"seed_*_step_*_{spec.config_id}*"):
            if path.is_file():
                path.unlink()

    df = load_panel_data(data_path or None)
    types = classify_types(df)
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in step_indices}
    split_map = build_shared_split_map(len(df), seeds, step_indices, y_by_step)

    detail_rows: list[dict] = []
    run_status_rows: list[dict] = []
    config_metadata = {spec.config_id: spec.to_dict() for spec in specs}

    log("=" * 70)
    log(experiment_name)
    log(f"Seeds: {seeds}")
    log(f"Configs: {[spec.config_id for spec in specs]}")
    log(f"Steps: {n_steps}/{n_steps_total}")
    log("=" * 70)

    for seed in seeds:
        log(f"\n--- Seed {seed} ---")
        for spec in specs:
            log(f"  Config={spec.config_id} family={spec.family}")
            for step in step_indices:
                t_target = INITIAL_WINDOW + step
                month = MONTH_COLS[t_target]
                y_bin = build_target(df, t_target)
                y_amt = build_regression_target(df, t_target)

                if int(y_bin.sum()) < 5:
                    run_status_rows.append(
                        {
                            "config_id": spec.config_id,
                            "seed": int(seed),
                            "step": int(step),
                            "month": month,
                            "status": "skipped",
                            "reason": "too_few_positives",
                            "n_positive_total": int(y_bin.sum()),
                        }
                    )
                    continue

                try:
                    train_idx, test_idx = split_map[(int(seed), int(step))]
                    y_train_bin = y_bin[train_idx]
                    y_test_bin = y_bin[test_idx]
                    y_train_amt = y_amt[train_idx]
                    y_test_amt = y_amt[test_idx]
                    types_test = types.iloc[test_idx].to_numpy()

                    if spec.family in {"history_mean", "prev_month_persistence"}:
                        p_hat, mu_hat, fit_extra = predict_history_baseline(
                            spec=spec,
                            df=df,
                            t_target=t_target,
                            test_idx=test_idx,
                        )
                    else:
                        X_df = build_raw_features(df, t_target)
                        X_train_df = X_df.iloc[train_idx]
                        X_test_df = X_df.iloc[test_idx]
                        p_hat, mu_hat, fit_extra = fit_predict_two_part_baseline(
                            spec=spec,
                            X_train_df=X_train_df,
                            y_train_bin=y_train_bin,
                            y_train_amt=y_train_amt,
                            X_test_df=X_test_df,
                            seed=seed + step,
                        )

                    pred_df = build_prediction_frame(
                        test_idx=test_idx,
                        p_hat=p_hat,
                        mu_hat=mu_hat,
                        y_binary=y_test_bin,
                        y_amount=y_test_amt,
                        types=types_test,
                        step=step,
                        seed=seed,
                        month=month,
                        config_id=spec.config_id,
                        experiment_id=spec.config_id,
                        mode=mode,
                        base_config_id=spec.config_id,
                        train_idx=train_idx,
                    )
                    pred_path = save_prediction_frame(
                        pred_df,
                        pred_dir / f"seed_{seed}_step_{step:02d}_{spec.config_id}.parquet",
                    )
                    metrics = compute_all_eda_metrics(p_hat, mu_hat, y_test_bin, y_test_amt, types_test, orig_idx=test_idx)
                    gap = type_a_gap_summary(pred_df, threshold=0.5)
                    detail_rows.append(
                        {
                            **spec.to_dict(),
                            "seed": int(seed),
                            "step": int(step),
                            "month": month,
                            "mode": mode,
                            "n_train": int(len(train_idx)),
                            "n_test": int(len(test_idx)),
                            "split_id": pred_df["split_id"].iloc[0],
                            "train_index_hash": pred_df["train_index_hash"].iloc[0],
                            "test_index_hash": pred_df["test_index_hash"].iloc[0],
                            "pos_rate": float(np.mean(y_test_bin)),
                            **metrics,
                            **gap,
                            **fit_extra,
                            "prediction_path": repo_relative(pred_path),
                        }
                    )
                    run_status_rows.append(
                        {
                            "config_id": spec.config_id,
                            "seed": int(seed),
                            "step": int(step),
                            "month": month,
                            "status": "success",
                            "reason": "",
                            "n_train": int(len(train_idx)),
                            "n_test": int(len(test_idx)),
                            "split_id": pred_df["split_id"].iloc[0],
                            "train_index_hash": pred_df["train_index_hash"].iloc[0],
                            "test_index_hash": pred_df["test_index_hash"].iloc[0],
                            "n_positive_train": int(y_train_bin.sum()),
                            "n_positive_test": int(y_test_bin.sum()),
                            "prediction_path": repo_relative(pred_path),
                        }
                    )
                    log(
                        f"    step={step} month={month} "
                        f"AUC={metrics.get('overall_auc_roc', float('nan')):.4f} "
                        f"CRPS={metrics.get('overall_crps', float('nan')):.1f} "
                        f"AW-AUC={metrics.get('overall_aw_auc', float('nan')):.4f}"
                    )
                except Exception as exc:
                    run_status_rows.append(
                        {
                            "config_id": spec.config_id,
                            "seed": int(seed),
                            "step": int(step),
                            "month": month,
                            "status": "failed",
                            "reason": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    log(f"    step={step} month={month} FAILED: {type(exc).__name__}: {exc}")

    detail_df = pd.DataFrame(detail_rows)
    if detail_df.empty:
        raise RuntimeError(f"No results were produced for {experiment_name}.")

    summary_df = summarize_detail(detail_df, config_metadata=config_metadata)
    by_seed_df = summarize_by_seed(detail_df)
    run_status_df = pd.DataFrame(run_status_rows)

    frames = {spec.config_id: detail_df[detail_df["config_id"] == spec.config_id].copy() for spec in specs}
    comparison_rows: list[tuple[str, str, str]] = []
    for baseline_id in comparisons:
        frames[baseline_id] = load_internal_frame(baseline_id)
        for spec in specs:
            comparison_rows.append((f"{spec.config_id}_vs_{baseline_id}", baseline_id, spec.config_id))
    significance_df = compute_significance_table(frames, comparison_rows)

    baseline_ids = {spec.config_id for spec in specs}
    _write_detail_table(detail_df, "internal_baseline_detail")
    _write_summary_table(
        [
            ("internal_baseline_summary", summary_df),
            ("internal_baseline_by_seed", by_seed_df),
            ("internal_baseline_run_status", run_status_df),
            ("internal_baseline_significance", significance_df),
        ],
        replace_sources={
            "internal_baseline_summary",
            "internal_baseline_by_seed",
            "internal_baseline_run_status",
            "internal_baseline_significance",
            "summary",
            "by_seed",
            "run_status",
            "significance_vs_baselines",
        },
        replace_config_ids=baseline_ids,
    )

    return {
        "detail": detail_df,
        "summary": summary_df,
        "by_seed": by_seed_df,
        "run_status": run_status_df,
        "significance": significance_df,
    }


def run_lr_baseline(*, data_path: str | None, seeds: list[int], max_steps: int) -> dict[str, pd.DataFrame]:
    return run_classical_baseline_experiment(
        specs=LR_BASELINE_SPECS,
        output_dir=INTERNAL_RESULTS_DIR,
        experiment_slug="baseline_lr",
        experiment_name="SSMD LR baseline",
        paper_role="main-text",
        objective="Reviewer-friendly classical two-part baseline with logistic occurrence and log-linear severity.",
        comparisons=DEFAULT_SSMD_COMPARISONS,
        extra_notes=[
            "Occurrence head uses class-balanced logistic regression.",
            "Severity head uses positive-only log-linear regression on log1p(amount).",
            "This run anchors the classical baseline row for the main paper table.",
        ],
        data_path=data_path,
        seeds=seeds,
        max_steps=max_steps,
    )


def run_history_baselines(*, data_path: str | None, seeds: list[int], max_steps: int) -> dict[str, pd.DataFrame]:
    return run_classical_baseline_experiment(
        specs=HISTORY_BASELINE_SPECS,
        output_dir=INTERNAL_RESULTS_DIR,
        experiment_slug="baseline_history",
        experiment_name="SSMD history-only baselines",
        paper_role="main-text",
        objective=(
            "Deterministic history-only baselines that test whether the exposure target is explained "
            "by account-level persistence or historical positive-amount averaging."
        ),
        comparisons=DEFAULT_SSMD_COMPARISONS,
        extra_notes=[
            "HistoryMean uses only pre-target monthly amount history: p_hat is the account-level historical positive rate and mu_hat is the account-level historical positive mean.",
            "PrevMonth_persistence uses only the immediately preceding monthly amount: p_hat is the previous-month positive indicator and mu_hat is the previous-month amount.",
            "Both baselines use the same seed-step held-out accounts as SSMD and classical baselines.",
        ],
        data_path=data_path,
        seeds=seeds,
        max_steps=max_steps,
    )


def run_sparse_baselines(*, data_path: str | None, seeds: list[int], max_steps: int) -> dict[str, pd.DataFrame]:
    return run_classical_baseline_experiment(
        specs=SPARSE_BASELINE_SPECS,
        output_dir=INTERNAL_RESULTS_DIR,
        experiment_slug="baseline_sparse",
        experiment_name="SSMD sparse linear baselines",
        paper_role="appendix_or_main_text_candidate",
        objective="Sparse classical two-part baselines using fixed-strength L1 and elastic-net regularization.",
        comparisons=[*DEFAULT_SSMD_COMPARISONS, "LR_two_part"],
        extra_notes=[
            "L1 strength is fixed rather than tuned to keep the run baseline-oriented rather than sweep-oriented.",
        ],
        data_path=data_path,
        seeds=seeds,
        max_steps=max_steps,
    )


def run_cart_baseline(*, data_path: str | None, seeds: list[int], max_steps: int) -> dict[str, pd.DataFrame]:
    return run_classical_baseline_experiment(
        specs=CART_BASELINE_SPECS,
        output_dir=INTERNAL_RESULTS_DIR,
        experiment_slug="baseline_cart",
        experiment_name="SSMD CART baseline",
        paper_role="appendix",
        objective="Interpretable single-tree two-part baseline with minimal complexity and no hyperparameter sweep.",
        comparisons=DEFAULT_SSMD_COMPARISONS,
        extra_notes=[
            "Both occurrence and severity heads are single CART models.",
            "Tree depth is fixed at 4 to preserve interpretability.",
            "Leaf-size floors are conservative and scale with fold size to avoid brittle tiny leaves.",
        ],
        data_path=data_path,
        seeds=seeds,
        max_steps=max_steps,
    )


def run_all_experiments(
    *,
    data_path: str | None = None,
    seeds: list[int] | None = None,
    max_steps: int = 0,
    skip_history: bool = False,
    include_lr: bool = False,
    skip_sparse: bool = False,
    include_cart: bool = False,
) -> dict[str, dict[str, pd.DataFrame]]:
    """LR and CART baselines are not reported in the manuscript and are opt-in."""
    resolved_seeds = list(seeds or DEFAULT_SEEDS)
    results: dict[str, dict[str, pd.DataFrame]] = {}
    if not skip_history:
        results["history"] = run_history_baselines(data_path=data_path, seeds=resolved_seeds, max_steps=max_steps)
    if include_lr:
        results["lr"] = run_lr_baseline(data_path=data_path, seeds=resolved_seeds, max_steps=max_steps)
    if not skip_sparse:
        results["sparse"] = run_sparse_baselines(data_path=data_path, seeds=resolved_seeds, max_steps=max_steps)
    if include_cart:
        results["cart"] = run_cart_baseline(data_path=data_path, seeds=resolved_seeds, max_steps=max_steps)
    return results


def run_baseline_experiment_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SSMD classical baselines.")
    parser.add_argument("--data-path", type=str, default="", help="Optional path to card_transaction_SSMD.csv.")
    parser.add_argument("--seeds", type=str, default="42,52,62", help="Comma-separated random seeds.")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test helper. 0 means full 13 steps.")
    parser.add_argument("--skip-history", action="store_true", help="Skip history-only baselines.")
    parser.add_argument("--include-cart", action="store_true", help="Run the unreported CART baseline.")
    parser.add_argument("--include-lr", action="store_true", help="Run the unreported logistic/log-linear LR baseline.")
    parser.add_argument("--skip-sparse", action="store_true", help="Skip LASSO / elastic-net baselines.")
    parser.add_argument(
        "--skip-lasso",
        action="store_true",
        help="Backward-compatible alias for --skip-sparse.",
    )
    args, _ = parser.parse_known_args(argv)

    run_all_experiments(
        data_path=args.data_path or None,
        seeds=parse_seed_list(args.seeds),
        max_steps=args.max_steps,
        skip_history=args.skip_history,
        include_lr=args.include_lr,
        skip_sparse=args.skip_sparse or args.skip_lasso,
        include_cart=args.include_cart,
    )



# ---------------------------------------------------------------------------
# Factorial sensitivity bundle: focal gamma x predictor enrichment x calibration
# ---------------------------------------------------------------------------

FACTORIAL_GAMMAS = {"G20": 2.0, "G05": 0.5}
# (tag, focal_gamma, use_focal, feature_sets) — BCE counterfactual runs on the raw
# window only; it tests whether calibration alone reproduces the focal amount gains.
FACTORIAL_OBJECTIVES = [
    ("G20", 2.0, True, None),
    ("G05", 0.5, True, None),
    ("BCE", None, False, ("V0",)),
]
FACTORIAL_CALIBRATIONS = ("none", "iso", "platt")

FACTORIAL_SIG_METRICS_HIGHER = [
    "overall_auc_roc", "overall_aw_auc", "A_auc_roc", "A_aw_auc",
    "overall_f1_opt", "type_a_low_recall",
    "q5_captured_amt", "q5_capture_share", "q5_net_utility",
    "q10_captured_amt", "q10_capture_share", "q10_net_utility",
    "rule_net_utility",
]
FACTORIAL_SIG_METRICS_LOWER = [
    "overall_crps", "overall_tweedie_dev", "overall_mae", "overall_wape",
    "overall_brier", "overall_ece", "overall_mce",
    "A_tweedie_dev", "A_mae", "type_a_low_high_recall_gap",
    "type_a_low_mae", "type_a_high_mae",
    "q5_typea_missed_amt", "q10_typea_missed_amt", "rule_queue_frac",
]

FACTORIAL_SIGNIFICANCE_BLOCKS = [
    ("B1_gamma_main", "G05_V0_vs_G20_V0", "G20_V0_none", "G05_V0_none"),
    ("B2_features_g20", "G20_V3_vs_V0", "G20_V0_none", "G20_V3_none"),
    ("B2_features_g20", "G20_V1_vs_V0", "G20_V0_none", "G20_V1_none"),
    ("B2_features_g20", "G20_V2_vs_V0", "G20_V0_none", "G20_V2_none"),
    ("B2_features_g05", "G05_V3_vs_V0", "G05_V0_none", "G05_V3_none"),
    ("B2_features_g05", "G05_V1_vs_V0", "G05_V0_none", "G05_V1_none"),
    ("B2_features_g05", "G05_V2_vs_V0", "G05_V0_none", "G05_V2_none"),
    ("B3_calibration", "G20_V0_iso_vs_none", "G20_V0_none", "G20_V0_iso"),
    ("B3_calibration", "G20_V0_platt_vs_none", "G20_V0_none", "G20_V0_platt"),
    ("B3_calibration", "G05_V0_iso_vs_none", "G05_V0_none", "G05_V0_iso"),
    ("B3_calibration", "G05_V0_platt_vs_none", "G05_V0_none", "G05_V0_platt"),
    ("B3_calibration", "G20_V2_iso_vs_none", "G20_V2_none", "G20_V2_iso"),
    ("B3_calibration", "G05_V2_iso_vs_none", "G05_V2_none", "G05_V2_iso"),
    ("B5_vs_anchor", "G05_V2_vs_anchor", "G20_V0_none", "G05_V2_none"),
    ("B5_vs_anchor", "G05_V0_iso_vs_anchor", "G20_V0_none", "G05_V0_iso"),
    ("B5_vs_anchor", "G05_V2_iso_vs_anchor", "G20_V0_none", "G05_V2_iso"),
    ("B6_loss_counterfactual", "BCE_iso_vs_none", "BCE_V0_none", "BCE_V0_iso"),
    ("B6_loss_counterfactual", "F20_iso_vs_BCE_iso", "BCE_V0_iso", "G20_V0_iso"),
    ("B6_loss_counterfactual", "F20_vs_BCE_uncal", "BCE_V0_none", "G20_V0_none"),
]

FACTORIAL_INTERACTION_TESTS = [
    ("gamma_x_flags_V3", ("G05_V3_none", "G05_V0_none"), ("G20_V3_none", "G20_V0_none")),
    ("gamma_x_enriched_V2", ("G05_V2_none", "G05_V0_none"), ("G20_V2_none", "G20_V0_none")),
    ("gamma_x_derived_V1", ("G05_V1_none", "G05_V0_none"), ("G20_V1_none", "G20_V0_none")),
    ("gamma_x_isotonic", ("G05_V0_iso", "G05_V0_none"), ("G20_V0_iso", "G20_V0_none")),
]
FACTORIAL_INTERACTION_METRICS = [
    "overall_auc_roc", "overall_mae", "A_mae", "A_tweedie_dev", "A_aw_auc",
    "q5_captured_amt", "q5_typea_missed_amt", "q10_typea_missed_amt",
]


def _factorial_train_severity(X_tr, y_tr_amt, y_tr_bin, sample_weight, seed):
    pos_mask = y_tr_bin > 0
    if pos_mask.sum() < 5:
        return None
    return train_lgbm_amount_model(
        X_tr[pos_mask], y_tr_amt[pos_mask],
        sample_weight=sample_weight[pos_mask],
        seed=seed, objective="huber", target_transform="log1p",
    )


def run_factorial_cell_block(
    df: pd.DataFrame,
    types: pd.Series,
    seed: int,
    step: int,
    split_map: dict,
    X_by_fs: dict[str, np.ndarray],
    y_bin: np.ndarray,
    y_amt: np.ndarray,
    save_preds: bool,
) -> list[dict]:
    """Train 8 (feature-set x gamma) models for one (seed, step); emit 24 calibrated rows.

    The severity head does not depend on the occurrence loss, so it is trained once per
    feature set and reused across gamma levels. The inner fit/validation split is
    deterministic per (seed, step) and shared by every cell, so paired comparisons
    isolate configuration effects.

    Both heads use target-month training-customer outcomes. The occurrence
    early-stopping fold is reused for unweighted probability calibration, while
    severity fitting uses positive observations from the outer training sample.
    """
    t_target = INITIAL_WINDOW + step
    month = MONTH_COLS[t_target]
    train_idx, test_idx = split_map[(int(seed), int(step))]
    types_tr = types.iloc[train_idx].to_numpy()
    types_te = types.iloc[test_idx].to_numpy()
    y_tr_bin, y_te_bin = y_bin[train_idx], y_bin[test_idx]
    y_tr_amt, y_te_amt = y_amt[train_idx], y_amt[test_idx]

    sample_weight = compute_group_weights(types_tr, y_tr_bin)
    inner_rng = np.random.RandomState(seed * 1000 + step)
    fit_idx, val_idx = rolling_split(
        len(y_tr_bin), inner_rng, train_ratio=0.8, stratify_labels=y_tr_bin
    )

    rows: list[dict] = []
    for fs in FACTORIAL_FEATURE_SETS:
        X_full = X_by_fs[fs]
        X_tr, X_te = X_full[train_idx], X_full[test_idx]
        severity = _factorial_train_severity(X_tr, y_tr_amt, y_tr_bin, sample_weight, seed)
        mu_hat = (
            predict_lgbm_amount_model(severity, X_te)
            if severity is not None else np.zeros(len(X_te), dtype=float)
        )

        for gamma_tag, gamma, use_focal, fs_filter in FACTORIAL_OBJECTIVES:
            if fs_filter is not None and fs not in fs_filter:
                continue
            booster = train_lgbm_classifier(
                X_tr[fit_idx], y_tr_bin[fit_idx], sample_weight[fit_idx],
                X_tr[val_idx], y_tr_bin[val_idx],
                use_focal=use_focal, seed=seed,
                focal_gamma=gamma if gamma is not None else 2.0,
            )
            def _raw_margin(X):
                pred = np.asarray(booster.predict(X), dtype=float)
                if use_focal:
                    return pred
                pred = np.clip(pred, 1e-7, 1 - 1e-7)  # binary objective returns probabilities
                return np.log(pred / (1.0 - pred))
            z_val = _raw_margin(X_tr[val_idx])
            z_te = _raw_margin(X_te)
            calibrators = fit_probability_calibrators(z_val, y_tr_bin[val_idx])

            for calib in FACTORIAL_CALIBRATIONS:
                cid = f"{gamma_tag}_{fs}_{calib}"
                p_hat = apply_probability_calibration(z_te, calib, calibrators)

                cell = compute_all_eda_metrics(p_hat, mu_hat, y_te_bin, y_te_amt, types_te, orig_idx=test_idx)
                cell["overall_ece"] = compute_ece(y_te_bin, p_hat, n_bins=10)
                cell["overall_mce"] = compute_mce(y_te_bin, p_hat, n_bins=10)
                cell.update(compute_queue_metrics(p_hat, mu_hat, y_te_amt, types_te, orig_idx=test_idx))

                pred_df = build_prediction_frame(
                    test_idx=test_idx, p_hat=p_hat, mu_hat=mu_hat,
                    y_binary=y_te_bin, y_amount=y_te_amt, types=types_te,
                    step=step, seed=seed, month=month, config_id=cid,
                    experiment_id=cid, mode="model", base_config_id=cid,
                    train_idx=train_idx,
                )
                cell.update(type_a_gap_summary(pred_df, threshold=0.5))
                if save_preds:
                    pred_dir = FACTORIAL_PREDICTIONS_DIR / cid
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    save_prediction_frame(pred_df, pred_dir / f"seed_{seed}_step_{step:02d}.parquet")

                rows.append({
                    "config_id": cid,
                    "gamma_tag": gamma_tag,
                    "gamma": gamma if gamma is not None else float("nan"),
                    "feature_set": fs,
                    "calibration": calib,
                    "seed": int(seed),
                    "step": int(step),
                    "month": month,
                    "n_features": int(X_tr.shape[1]),
                    "split_id": make_split_id(seed, step),
                    "train_index_hash": index_hash(train_idx),
                    "test_index_hash": index_hash(test_idx),
                    **cell,
                })
    return rows


def summarize_factorial_results(detail_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        c for c in detail_df.columns
        if detail_df[c].dtype != object and c not in ("seed", "step", "gamma", "n_features")
    ]
    rows = []
    for cid, sub in detail_df.groupby("config_id"):
        row = {
            "config_id": cid,
            "gamma": float(sub["gamma"].iloc[0]),
            "feature_set": sub["feature_set"].iloc[0],
            "calibration": sub["calibration"].iloc[0],
            "n_cells": int(len(sub)),
        }
        for m in metric_cols:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_std"] = float(sub[m].std())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("config_id").reset_index(drop=True)


def compute_factorial_significance(detail_df: pd.DataFrame) -> pd.DataFrame:
    metrics = FACTORIAL_SIG_METRICS_HIGHER + FACTORIAL_SIG_METRICS_LOWER
    rows = []
    for block, label, ctrl_id, var_id in FACTORIAL_SIGNIFICANCE_BLOCKS:
        ctrl = detail_df[detail_df["config_id"] == ctrl_id]
        var = detail_df[detail_df["config_id"] == var_id]
        if ctrl.empty or var.empty:
            continue
        merged = ctrl.merge(var, on=["seed", "step"], suffixes=("_c", "_v"))
        if merged.empty:
            continue
        block_rows = []
        for metric in metrics:
            cc, cv = f"{metric}_c", f"{metric}_v"
            if cc not in merged.columns or cv not in merged.columns:
                continue
            res = paired_bootstrap_test(
                merged[cc].to_numpy(dtype=float), merged[cv].to_numpy(dtype=float)
            )
            lower = metric in FACTORIAL_SIG_METRICS_LOWER
            block_rows.append({
                "block": block,
                "comparison": label,
                "control": ctrl_id,
                "variant": var_id,
                "metric": metric,
                "direction": "lower_better" if lower else "higher_better",
                "n_pairs": res["n"],
                "mean_control": float(merged[cc].mean()),
                "mean_variant": float(merged[cv].mean()),
                "delta_variant_minus_control": res["delta"],
                "ci_lower": res["ci_lower"],
                "ci_upper": res["ci_upper"],
                "p_value": res["p_value"],
            })
        block_df = pd.DataFrame(block_rows)
        if not block_df.empty:
            block_df = add_multiplicity_columns(block_df, "p_value", "p")
        rows.append(block_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def compute_factorial_interactions(detail_df: pd.DataFrame) -> pd.DataFrame:
    pivots = {
        cid: sub.set_index(["seed", "step"]).sort_index()
        for cid, sub in detail_df.groupby("config_id")
    }
    rows = []
    for label, (x_var, x_ctrl), (y_var, y_ctrl) in FACTORIAL_INTERACTION_TESTS:
        if any(c not in pivots for c in (x_var, x_ctrl, y_var, y_ctrl)):
            continue
        idx = pivots[x_var].index
        for other in (x_ctrl, y_var, y_ctrl):
            idx = idx.intersection(pivots[other].index)
        if len(idx) < 2:
            continue
        test_rows = []
        for metric in FACTORIAL_INTERACTION_METRICS:
            if metric not in pivots[x_var].columns:
                continue
            d_g05 = (
                pivots[x_var].loc[idx, metric].to_numpy(dtype=float)
                - pivots[x_ctrl].loc[idx, metric].to_numpy(dtype=float)
            )
            d_g20 = (
                pivots[y_var].loc[idx, metric].to_numpy(dtype=float)
                - pivots[y_ctrl].loc[idx, metric].to_numpy(dtype=float)
            )
            res = paired_bootstrap_test(d_g20, d_g05)
            test_rows.append({
                "interaction": label,
                "metric": metric,
                "effect_at_g05_mean": float(np.nanmean(d_g05)),
                "effect_at_g20_mean": float(np.nanmean(d_g20)),
                "interaction_g05_minus_g20": res["delta"],
                "ci_lower": res["ci_lower"],
                "ci_upper": res["ci_upper"],
                "n_cells": res["n"],
                "p_value": res["p_value"],
            })
        block_df = pd.DataFrame(test_rows)
        if not block_df.empty:
            block_df = add_multiplicity_columns(block_df, "p_value", "p")
        rows.append(block_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_factorial_experiment_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the factorial calibration bundle.")
    parser.add_argument("--data-path", type=str, default="", help="Optional path to card_transaction_SSMD.csv.")
    parser.add_argument("--seeds", type=str, default="42,52,62", help="Comma-separated random seeds.")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test helper. 0 means full 13 steps.")
    parser.add_argument("--skip-predictions", action="store_true", help="Skip prediction parquet saving.")
    args, _ = parser.parse_known_args(argv)

    ensure_result_dirs()
    seeds = parse_seed_list(args.seeds)
    n_steps = args.max_steps if args.max_steps > 0 else len(MONTH_COLS) - INITIAL_WINDOW
    step_indices = list(range(n_steps))

    df = load_panel_data(args.data_path or None)
    types = classify_types(df)
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in step_indices}
    split_map = build_shared_split_map(
        n_rows=len(df), seeds=seeds, step_indices=step_indices, y_by_step=y_by_step
    )

    all_rows: list[dict] = []
    for step in step_indices:
        t_target = INITIAL_WINDOW + step
        y_bin = y_by_step[step]
        if y_bin.sum() < 5:
            continue
        y_amt = build_regression_target(df, t_target)
        X_by_fs = {
            fs: build_factorial_features(df, t_target, fs)[0]
            for fs in FACTORIAL_FEATURE_SETS
        }
        for seed in seeds:
            all_rows.extend(
                run_factorial_cell_block(
                    df=df, types=types, seed=seed, step=step, split_map=split_map,
                    X_by_fs=X_by_fs, y_bin=y_bin, y_amt=y_amt,
                    save_preds=not args.skip_predictions,
                )
            )
        pd.DataFrame(all_rows).to_csv(FACTORIAL_DIR / "detail.csv", index=False)

    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(FACTORIAL_DIR / "detail.csv", index=False)
    summarize_factorial_results(detail_df).to_csv(FACTORIAL_DIR / "summary.csv", index=False)
    compute_factorial_significance(detail_df).to_csv(
        FACTORIAL_DIR / "significance_blocks.csv", index=False
    )
    compute_factorial_interactions(detail_df).to_csv(
        FACTORIAL_DIR / "interaction_tests.csv", index=False
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SSMD model and baseline experiments.")
    parser.add_argument("--task", choices=["model", "baselines", "factorial", "all"], default="all")
    args, rest = parser.parse_known_args(argv)
    if args.task in {"model", "all"}:
        run_model_experiment_cli(rest)
    if args.task in {"baselines", "all"}:
        run_baseline_experiment_cli(rest)
    if args.task in {"factorial", "all"}:
        run_factorial_experiment_cli(rest)


if __name__ == "__main__":
    main()
