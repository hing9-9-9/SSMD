# Description: Pre-submission follow-up verification & chronological external-flag comparison for JTAER-4555309.
# Input: data/card_transaction_SSMD.csv, results/internal/detail.csv, results/jtaer_r2/06c_chronological_expanding_summary.csv
# Output:
#   - results/jtaer_r2/02b_table_a8_f1.csv (reconciled Table A11 validation-threshold F1 for TP_F20_G0)
#   - results/jtaer_r2/02c_f1_protocol_reconciliation.csv (39-split G0 vs G1T audit comparing nested OOF vs single-split ES)
#   - results/jtaer_r2/06e_chronological_flg_summary.csv (7m x 3 seeds summary for TP_F20_G1, TP_F20_Flg [7 raw], TP_F20_Flg_cb9 [9 encoded])
#   - results/jtaer_r2/06f_chronological_flg_monthly_paired.csv (7 monthly paired Flg - G1 rows + 7-month summary & x/7 counts)
#   - results/jtaer_r2/06g_chronological_flg_cell_detail.csv (21 cell-level rows per model/calibration; aggregated metrics only)
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    EXTERNAL_COLS,
    INITIAL_WINDOW,
    MONTH_COLS,
    TYPE_ORDER,
    build_cb_flag_features,
    build_raw_features,
    build_regression_target,
    build_shared_split_map,
    build_target,
    classify_types,
    compute_group_weights,
    load_panel_data,
    rolling_split,
)
from decision_support import (  # noqa: E402
    TEMPORAL_BASE_FEATURE_COLS,
    build_temporal_stress_panel,
)
from jtaer_r2_revision_experiments import (  # noqa: E402
    OUT_DIR,
    SEEDS,
    STEPS,
    _as_float32,
    _raw_margin_from_booster,
    eval_score_metrics,
    log,
    train_lgbm_amount_custom,
    train_lgbm_classifier_custom,
)
from models import (  # noqa: E402
    _sigmoid,
    apply_probability_calibration,
    evaluate_global_threshold_metrics,
    evaluate_per_type_threshold_metrics,
    find_optimal_threshold_global,
    find_optimal_threshold_per_type,
    fit_probability_calibrators,
    get_sample_weights,
    predict_arch_a,
    predict_lgbm_amount_model,
    predict_lgbm_probability,
)
from paths import INTERNAL_RESULTS_DIR  # noqa: E402


def run_part_a_f1_audit(df: pd.DataFrame, types: pd.Series) -> dict:
    """Audit all 39 splits for TP_F20_G0 vs TP_F20_G1 (A_Focal_G1T) under run_single_config protocol."""
    log("Part A: 39-split F1 protocol audit (TP_F20_G0 vs TP_F20_G1 / A_Focal_G1T)")
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in STEPS}
    split_map = build_shared_split_map(
        n_rows=len(df), seeds=SEEDS, step_indices=STEPS, y_by_step=y_by_step,
    )

    internal_detail = pd.read_csv(INTERNAL_RESULTS_DIR / "detail.csv")
    g1t_detail = internal_detail[internal_detail["config_id"] == "A_Focal_G1T"].copy()
    g1t_lookup = {
        (int(r.seed), int(r.step)): r
        for r in g1t_detail.itertuples(index=False)
    }

    audit_rows: list[dict] = []
    aligned_f1_rows: list[dict] = []

    for seed in SEEDS:
        rng_main_g0 = np.random.RandomState(seed)
        rng_val_g0 = np.random.RandomState(seed + 1)
        rng_main_g1 = np.random.RandomState(seed)
        rng_val_g1 = np.random.RandomState(seed + 1)

        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            month = MONTH_COLS[t_target]
            y_bin = y_by_step[step]
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(int(seed), int(step))]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_tr_bin, y_te_bin = y_bin[train_idx], y_bin[test_idx]
            y_tr_amt = y_amt[train_idx]
            types_tr = types.iloc[train_idx].to_numpy()
            types_te = types.iloc[test_idx].to_numpy()

            # Exact run_single_config outer p_hat for G0 and G1T
            p_hat_g0, _ = predict_arch_a(
                X_tr, y_tr_bin, y_tr_amt, X_te, types_tr,
                use_focal=True, group_level=0, seed=seed, rng=rng_main_g0,
                severity_head="log_huber", history_X_te=X_te,
            )
            p_hat_g1, _ = predict_arch_a(
                X_tr, y_tr_bin, y_tr_amt, X_te, types_tr,
                use_focal=True, group_level=1, seed=seed, rng=rng_main_g1,
                severity_head="log_huber", history_X_te=X_te,
            )

            # Exact run_single_config nested out-of-fold validation for G0 and G1T
            inner_g0, val_g0 = rolling_split(len(y_tr_bin), rng_val_g0, train_ratio=0.8, stratify_labels=y_tr_bin)
            p_val_g0, _ = predict_arch_a(
                X_tr[inner_g0], y_tr_bin[inner_g0], y_tr_amt[inner_g0], X_tr[val_g0],
                types_tr[inner_g0], use_focal=True, group_level=0, seed=seed, rng=rng_val_g0,
                severity_head="log_huber", history_X_te=X_tr[val_g0],
            )
            inner_g1, val_g1 = rolling_split(len(y_tr_bin), rng_val_g1, train_ratio=0.8, stratify_labels=y_tr_bin)
            p_val_g1, _ = predict_arch_a(
                X_tr[inner_g1], y_tr_bin[inner_g1], y_tr_amt[inner_g1], X_tr[val_g1],
                types_tr[inner_g1], use_focal=True, group_level=1, seed=seed, rng=rng_val_g1,
                severity_head="log_huber", history_X_te=X_tr[val_g1],
            )

            g_thr_g0 = find_optimal_threshold_global(y_tr_bin[val_g0], p_val_g0)
            pt_thr_g0 = find_optimal_threshold_per_type(y_tr_bin[val_g0], p_val_g0, types_tr[val_g0])
            mg_g0 = evaluate_global_threshold_metrics(y_te_bin, p_hat_g0, types_te, g_thr_g0)
            mp_g0 = evaluate_per_type_threshold_metrics(y_te_bin, p_hat_g0, types_te, pt_thr_g0)

            g_thr_g1 = find_optimal_threshold_global(y_tr_bin[val_g1], p_val_g1)
            pt_thr_g1 = find_optimal_threshold_per_type(y_tr_bin[val_g1], p_val_g1, types_tr[val_g1])
            mg_g1 = evaluate_global_threshold_metrics(y_te_bin, p_hat_g1, types_te, g_thr_g1)
            mp_g1 = evaluate_per_type_threshold_metrics(y_te_bin, p_hat_g1, types_te, pt_thr_g1)

            ref_row = g1t_lookup[(int(seed), int(step))]
            max_phat_diff = float(np.max(np.abs(p_hat_g0 - p_hat_g1)))
            max_pval_diff = float(np.max(np.abs(p_val_g0 - p_val_g1)))
            val_idx_exact = bool(np.array_equal(val_g0, val_g1))
            thr_diff_global = abs(float(g_thr_g0) - float(g_thr_g1))
            thr_diff_pertype_max = max(abs(float(pt_thr_g0[t]) - float(pt_thr_g1[t])) for t in TYPE_ORDER)
            ref_global_f1_diff = abs(mg_g0["overall_f1_globalval"] - float(ref_row.overall_f1_globalval))
            ref_pertype_f1_diff = abs(mp_g0["overall_f1_thresh"] - float(ref_row.overall_f1_thresh))

            audit_rows.append({
                "seed": seed,
                "step": step,
                "month": month,
                "val_idx_identical": val_idx_exact,
                "max_abs_phat_diff": max_phat_diff,
                "max_abs_pval_diff": max_pval_diff,
                "global_thr_g0": float(g_thr_g0),
                "global_thr_g1": float(g_thr_g1),
                "thr_diff_global": thr_diff_global,
                "thr_diff_pertype_max": thr_diff_pertype_max,
                "g0_overall_f1_globalval": mg_g0["overall_f1_globalval"],
                "g1_overall_f1_globalval": mg_g1["overall_f1_globalval"],
                "g1t_saved_overall_f1_globalval": float(ref_row.overall_f1_globalval),
                "g0_overall_f1_pertype": mp_g0["overall_f1_thresh"],
                "g1_overall_f1_pertype": mp_g1["overall_f1_thresh"],
                "g1t_saved_overall_f1_pertype": float(ref_row.overall_f1_thresh),
                "g0_A_f1_globalval": mg_g0["A_f1_globalval"],
                "g1_A_f1_globalval": mg_g1["A_f1_globalval"],
                "g0_A_f1_pertype": mp_g0["A_f1_thresh"],
                "g1_A_f1_pertype": mp_g1["A_f1_thresh"],
                "diff_vs_saved_g1t_global": ref_global_f1_diff,
                "diff_vs_saved_g1t_pertype": ref_pertype_f1_diff,
            })
            aligned_f1_rows.append({
                "config": "TP_F20_G0",
                "seed": seed,
                "step": step,
                "auc_check": float(roc_auc_score(y_te_bin, p_hat_g0)),
                "overall_f1_globalval": mg_g0["overall_f1_globalval"],
                "overall_f1_pertype": mp_g0["overall_f1_thresh"],
                "A_f1_globalval": mg_g0["A_f1_globalval"],
                "A_f1_pertype": mp_g0["A_f1_thresh"],
            })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUT_DIR / "02c_f1_protocol_reconciliation.csv", index=False)

    f1_summary = pd.DataFrame(aligned_f1_rows).groupby("config", as_index=False).mean(numeric_only=True)
    f1_summary.to_csv(OUT_DIR / "02b_table_a8_f1.csv", index=False)

    summary = {
        "n_splits": len(audit_df),
        "all_val_idx_identical": bool(audit_df["val_idx_identical"].all()),
        "max_abs_phat_diff": float(audit_df["max_abs_phat_diff"].max()),
        "max_abs_pval_diff": float(audit_df["max_abs_pval_diff"].max()),
        "max_thr_diff_global": float(audit_df["thr_diff_global"].max()),
        "max_thr_diff_pertype": float(audit_df["thr_diff_pertype_max"].max()),
        "max_diff_vs_saved_g1t_global": float(audit_df["diff_vs_saved_g1t_global"].max()),
        "max_diff_vs_saved_g1t_pertype": float(audit_df["diff_vs_saved_g1t_pertype"].max()),
        "aligned_g0_overall_f1_global": float(audit_df["g0_overall_f1_globalval"].mean()),
        "aligned_g0_overall_f1_pertype": float(audit_df["g0_overall_f1_pertype"].mean()),
        "aligned_g0_A_f1_global": float(audit_df["g0_A_f1_globalval"].mean()),
        "aligned_g0_A_f1_pertype": float(audit_df["g0_A_f1_pertype"].mean()),
    }
    log(f"  Part A summary: {summary}")
    return summary


def run_part_b_tweedie_link_check(df: pd.DataFrame) -> dict:
    """Verify LightGBM 4.6.0 built-in Tweedie uses log-link internally with zero double-exponentiation."""
    log("Part B: LightGBM 4.6.0 Tweedie link & prediction scale verification")
    t_target = INITIAL_WINDOW + 6
    X = _as_float32(build_raw_features(df, t_target))
    y_amt = build_regression_target(df, t_target)
    pos = y_amt > 0
    fitted = train_lgbm_amount_custom(
        X[pos], y_amt[pos], None, seed=42,
        objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
    )
    X_sample = X[:5000]
    raw_margin = fitted["model"].predict(X_sample, raw_score=True)
    pred_builtin = fitted["model"].predict(X_sample)
    pred_wrapper = predict_lgbm_amount_model(fitted, X_sample)
    max_exp_vs_pred = float(np.max(np.abs(np.exp(raw_margin) - pred_builtin)))
    max_wrapper_vs_builtin = float(np.max(np.abs(pred_wrapper - np.maximum(pred_builtin, 0.0))))
    res = {
        "target_transform": fitted["target_transform"],
        "max_abs_exp_raw_minus_pred": max_exp_vs_pred,
        "max_abs_wrapper_minus_builtin": max_wrapper_vs_builtin,
        "mean_pred_krw": float(np.mean(pred_wrapper)),
    }
    log(f"  Part B Tweedie check: {res}")
    return res


def run_part_c_chronological_flg(df: pd.DataFrame, types: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological expanding-window TP_F20_G1 vs TP_F20_Flg (none & lag_iso) over 202007..202101 x 3 seeds."""
    log("Part C: Chronological TP_F20_G1 vs TP_F20_Flg (7 origins x 3 seeds, full 184,190 panel)")
    types_arr = types.to_numpy(dtype=str)
    n_cust = len(df)
    all_idx = np.arange(n_cust, dtype=int)

    ext_raw = df[EXTERNAL_COLS].fillna(0.0).to_numpy(dtype=np.float32)
    ext_cb9, _ = build_cb_flag_features(df)

    panel = build_temporal_stress_panel(df)
    X_base_by_step: dict[int, np.ndarray] = {}
    X_flg7_by_step: dict[int, np.ndarray] = {}
    X_flg9_by_step: dict[int, np.ndarray] = {}
    y_bin_by_step: dict[int, np.ndarray] = {}
    y_amt_by_step: dict[int, np.ndarray] = {}

    for step in range(13):
        sub = panel[panel["step"] == step].sort_values("orig_idx")
        xb = sub[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
        X_base_by_step[step] = xb
        X_flg7_by_step[step] = np.hstack([xb, ext_raw]).astype(np.float32, copy=False)
        X_flg9_by_step[step] = np.hstack([xb, ext_cb9]).astype(np.float32, copy=False)
        y_bin_by_step[step] = sub["y_binary"].to_numpy(dtype=int)
        y_amt_by_step[step] = sub["y_amount"].to_numpy(dtype=float)

    eval_steps = list(range(6, 13))  # 202007..202101
    rows: list[dict] = []

    for seed in SEEDS:
        log(f"  Part C seed={seed}")
        for test_step in eval_steps:
            test_month = MONTH_COLS[INITIAL_WINDOW + test_step]
            cal_step = test_step - 1
            train_steps = list(range(0, test_step - 1))  # 202001 .. t-2

            # Exact same customer-disjoint fit/ES split and t-1 50/50 calibration split as Stage 6B
            cust_rng = np.random.RandomState(seed * 100 + test_step)
            perm = cust_rng.permutation(n_cust)
            n_fit_c = int(0.8 * n_cust)
            fit_cust = np.sort(perm[:n_fit_c])
            es_cust = np.sort(perm[n_fit_c:])

            y_fit_bin = np.concatenate([y_bin_by_step[s][fit_cust] for s in train_steps])
            t_fit = np.concatenate([types_arr[fit_cust] for _ in train_steps])
            y_es_bin = np.concatenate([y_bin_by_step[s][es_cust] for s in train_steps])
            y_past_bin = np.concatenate([y_bin_by_step[s] for s in train_steps])
            y_past_amt = np.concatenate([y_amt_by_step[s] for s in train_steps])
            t_past_all = np.concatenate([types_arr for _ in train_steps])
            pos_past = y_past_bin > 0

            sw_fit_g1 = get_sample_weights(1, t_fit, y_fit_bin)
            sw_past_g1 = compute_group_weights(t_past_all, y_past_bin)

            y_cal_bin = y_bin_by_step[cal_step]
            cal_rng = np.random.RandomState(seed * 300 + test_step)
            cal_prob_idx, _ = rolling_split(n_cust, cal_rng, train_ratio=0.50, stratify_labels=y_cal_bin)

            y_te_bin = y_bin_by_step[test_step]
            y_te_amt = y_amt_by_step[test_step]

            model_specs = [
                ("TP_F20_G1", X_base_by_step),
                ("TP_F20_Flg", X_flg7_by_step),
                ("TP_F20_Flg_cb9", X_flg9_by_step),
            ]
            for name, x_map in model_specs:
                X_fit = np.vstack([x_map[s][fit_cust] for s in train_steps])
                X_es = np.vstack([x_map[s][es_cust] for s in train_steps])
                X_past_all = np.vstack([x_map[s] for s in train_steps])
                X_cal = x_map[cal_step]
                X_te = x_map[test_step]

                sev = train_lgbm_amount_custom(
                    X_past_all[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past],
                    seed=seed, objective="huber", target_transform="log1p",
                )
                mu_te = predict_lgbm_amount_model(sev, X_te)

                booster = train_lgbm_classifier_custom(
                    X_fit, y_fit_bin, sw_fit_g1, X_es, y_es_bin,
                    use_focal=True, seed=seed, focal_gamma=2.0,
                )
                z_cal = _raw_margin_from_booster(booster, X_cal, True)
                z_te = _raw_margin_from_booster(booster, X_te, True)
                p_uncal = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)

                rows.append({
                    "model": name, "calibration": "none", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin.sum()), "n_iso_levels": np.nan, "scale_factor": 1.0,
                    **eval_score_metrics(p_uncal * mu_te, p_uncal, y_te_bin, y_te_amt, types_arr, all_idx),
                })

                cals = fit_probability_calibrators(z_cal[cal_prob_idx], y_cal_bin[cal_prob_idx])
                p_iso = apply_probability_calibration(z_te, "iso", cals)
                rows.append({
                    "model": name, "calibration": "lag_iso", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()),
                    "n_iso_levels": int(len(np.unique(p_iso))),
                    "scale_factor": 1.0,
                    **eval_score_metrics(p_iso * mu_te, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                })

    cell_df = pd.DataFrame(rows)
    cell_df.to_csv(OUT_DIR / "06g_chronological_flg_cell_detail.csv", index=False)

    sum_df = cell_df.groupby(["model", "calibration", "train_start"], as_index=False).mean(numeric_only=True)
    sum_df.to_csv(OUT_DIR / "06e_chronological_flg_summary.csv", index=False)

    # Verify exact reproduction of TP_F20_G1 against 06c_chronological_expanding_summary.csv
    ref_06c = pd.read_csv(OUT_DIR / "06c_chronological_expanding_summary.csv")
    check_cols = ["auc", "ap", "ece_width", "amount_ratio", "mae", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "queue_100k_frac"]
    for cal_mode in ["none", "lag_iso"]:
        r_ref = ref_06c[(ref_06c["model"] == "TP_F20_G1") & (ref_06c["calibration"] == cal_mode) & (ref_06c["train_start"] == "202001")].iloc[0]
        r_new = sum_df[(sum_df["model"] == "TP_F20_G1") & (sum_df["calibration"] == cal_mode)].iloc[0]
        diffs = {c: abs(float(r_new[c]) - float(r_ref[c])) for c in check_cols}
        max_d = max(diffs.values())
        log(f"  Verify TP_F20_G1 ({cal_mode}) vs 06c max abs diff = {max_d:.3e}")
        if max_d > 1e-6:
            raise RuntimeError(f"TP_F20_G1 ({cal_mode}) mismatch vs 06c: {diffs}")

    # Compute paired (Flg - G1) per (month, seed), then average across 3 seeds within each month
    paired_metrics = [
        "auc", "ap", "ece_width", "amount_ratio", "mae",
        "cap5_share", "cap5_krw", "a_miss5_krw",
        "cap10_share", "cap10_krw", "a_miss10_krw", "queue_100k_frac",
    ]
    paired_rows: list[dict] = []
    for flg_name in ["TP_F20_Flg", "TP_F20_Flg_cb9"]:
        for cal_mode in ["none", "lag_iso"]:
            g1_sub = cell_df[(cell_df["model"] == "TP_F20_G1") & (cell_df["calibration"] == cal_mode)].set_index(["month", "seed"])
            fl_sub = cell_df[(cell_df["model"] == flg_name) & (cell_df["calibration"] == cal_mode)].set_index(["month", "seed"])
            diff_df = (fl_sub[paired_metrics] - g1_sub[paired_metrics]).reset_index()
            monthly_diff = diff_df.groupby("month", as_index=False)[paired_metrics].mean()
            monthly_g1 = g1_sub.reset_index().groupby("month", as_index=False)[["a_miss5_krw", "a_miss10_krw", "auc", "ap", "cap5_share", "cap10_share"]].mean()
            monthly_fl = fl_sub.reset_index().groupby("month", as_index=False)[["a_miss5_krw", "a_miss10_krw", "auc", "ap", "cap5_share", "cap10_share"]].mean()
            for m in sorted(monthly_diff["month"].unique()):
                rm = monthly_diff[monthly_diff["month"] == m].iloc[0]
                rg = monthly_g1[monthly_g1["month"] == m].iloc[0]
                rf = monthly_fl[monthly_fl["month"] == m].iloc[0]
                rec = {
                    "comparison": f"{flg_name}_minus_TP_F20_G1",
                    "calibration": cal_mode,
                    "month": m,
                    "g1_auc": float(rg["auc"]),
                    "flg_auc": float(rf["auc"]),
                    "g1_a_miss5_krw": float(rg["a_miss5_krw"]),
                    "flg_a_miss5_krw": float(rf["a_miss5_krw"]),
                    "g1_a_miss10_krw": float(rg["a_miss10_krw"]),
                    "flg_a_miss10_krw": float(rf["a_miss10_krw"]),
                }
                for col in paired_metrics:
                    rec[f"delta_{col}"] = float(rm[col])
                paired_rows.append(rec)

            # Summary row over 7 months
            sub_m = [r for r in paired_rows if r["comparison"] == f"{flg_name}_minus_TP_F20_G1" and r["calibration"] == cal_mode]
            sub_df = pd.DataFrame(sub_m)
            sum_rec = {
                "comparison": f"{flg_name}_minus_TP_F20_G1",
                "calibration": cal_mode,
                "month": "MEAN_7M",
                "g1_auc": float(sub_df["g1_auc"].mean()),
                "flg_auc": float(sub_df["flg_auc"].mean()),
                "g1_a_miss5_krw": float(sub_df["g1_a_miss5_krw"].mean()),
                "flg_a_miss5_krw": float(sub_df["flg_a_miss5_krw"].mean()),
                "g1_a_miss10_krw": float(sub_df["g1_a_miss10_krw"].mean()),
                "flg_a_miss10_krw": float(sub_df["flg_a_miss10_krw"].mean()),
                "months_a_miss5_increased_of_7": int((sub_df["delta_a_miss5_krw"] > 0).sum()),
                "months_a_miss10_increased_of_7": int((sub_df["delta_a_miss10_krw"] > 0).sum()),
            }
            for col in paired_metrics:
                sum_rec[f"delta_{col}"] = float(sub_df[f"delta_{col}"].mean())
            paired_rows.append(sum_rec)

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT_DIR / "06f_chronological_flg_monthly_paired.csv", index=False)
    return sum_df, paired_df


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_panel_data()
    types = classify_types(df)

    run_part_a_f1_audit(df, types)
    run_part_b_tweedie_link_check(df)
    sum_df, paired_df = run_part_c_chronological_flg(df, types)

    print("\n=== Chronological Summary (06e) ===")
    cols = ["model", "calibration", "auc", "ap", "ece_width", "amount_ratio", "mae", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "queue_100k_frac"]
    print(sum_df[cols].to_string(index=False))

    print("\n=== Monthly Paired Differences: TP_F20_Flg - TP_F20_G1 (06f) ===")
    p_cols = [
        "calibration", "month", "delta_auc", "delta_ap", "delta_ece_width",
        "delta_cap5_share", "delta_a_miss5_krw", "delta_cap10_share", "delta_a_miss10_krw",
        "months_a_miss5_increased_of_7", "months_a_miss10_increased_of_7",
    ]
    print(paired_df[paired_df["comparison"] == "TP_F20_Flg_minus_TP_F20_G1"][p_cols].to_string(index=False))

    print("\n=== Secondary Check: TP_F20_Flg_cb9 - TP_F20_G1 (MEAN_7M) ===")
    print(paired_df[(paired_df["comparison"] == "TP_F20_Flg_cb9_minus_TP_F20_G1") & (paired_df["month"] == "MEAN_7M")][p_cols].to_string(index=False))

    log(f"All follow-up checks finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Run chronological external-flag paired audit (Table 9/A13) and 39-split F1 audit (Table A11).").parse_args()
    main()
