# Description: Stage 6B chronological expanding-window validation on the 12 expanding-history summary features (201901..t-1), matching Table A6 & HistMean's information set with strict out-of-time calibration.
# Input: data/card_transaction_SSMD.csv
# Output: results/jtaer_r2/06c_chronological_expanding_summary.csv & 06d_chronological_expanding_monthly.csv
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import INITIAL_WINDOW, MONTH_COLS, classify_types, compute_group_weights, load_panel_data, rolling_split  # noqa: E402
from decision_support import (  # noqa: E402
    TEMPORAL_BASE_FEATURE_COLS,
    TEMPORAL_TYPE_FEATURE_COLS,
    build_temporal_stress_panel,
)
from jtaer_r2_revision_experiments import (  # noqa: E402
    OUT_DIR,
    SEEDS,
    _raw_margin_from_booster,
    eval_score_metrics,
    log,
    train_lgbm_amount_custom,
    train_lgbm_classifier_custom,
)
from models import (  # noqa: E402
    _sigmoid,
    apply_probability_calibration,
    fit_probability_calibrators,
    get_sample_weights,
    predict_lgbm_amount_model,
)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("Stage 6B: Chronological expanding-window validation (12 expanding-history summary features, 7 origins x 3 seeds)")
    df = load_panel_data()
    types = classify_types(df)
    types_arr = types.to_numpy(dtype=str)
    n_cust = len(df)
    all_idx = np.arange(n_cust, dtype=int)
    monthly = df[MONTH_COLS].fillna(0.0).to_numpy(dtype=np.float64)

    panel = build_temporal_stress_panel(df)
    X_base_by_step: dict[int, np.ndarray] = {}
    X_g2_by_step: dict[int, np.ndarray] = {}
    y_bin_by_step: dict[int, np.ndarray] = {}
    y_amt_by_step: dict[int, np.ndarray] = {}

    for step in range(13):
        sub = panel[panel["step"] == step].sort_values("orig_idx")
        X_base_by_step[step] = sub[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
        X_g2_by_step[step] = sub[TEMPORAL_BASE_FEATURE_COLS + TEMPORAL_TYPE_FEATURE_COLS].to_numpy(dtype=np.float32)
        y_bin_by_step[step] = sub["y_binary"].to_numpy(dtype=int)
        y_amt_by_step[step] = sub["y_amount"].to_numpy(dtype=float)

    eval_steps = list(range(6, 13))  # 202007..202101
    rows = []

    for seed in SEEDS:
        log(f"  Stage 6B seed={seed}")
        for test_step in eval_steps:
            test_month = MONTH_COLS[INITIAL_WINDOW + test_step]
            cal_step = test_step - 1
            train_steps = list(range(0, test_step - 1))  # 202001 .. t-2

            cust_rng = np.random.RandomState(seed * 100 + test_step)
            perm = cust_rng.permutation(n_cust)
            n_fit_c = int(0.8 * n_cust)
            fit_cust = np.sort(perm[:n_fit_c])
            es_cust = np.sort(perm[n_fit_c:])

            X_fit = np.vstack([X_base_by_step[s][fit_cust] for s in train_steps])
            X_fit_g2 = np.vstack([X_g2_by_step[s][fit_cust] for s in train_steps])
            y_fit_bin = np.concatenate([y_bin_by_step[s][fit_cust] for s in train_steps])
            t_fit = np.concatenate([types_arr[fit_cust] for _ in train_steps])

            X_es = np.vstack([X_base_by_step[s][es_cust] for s in train_steps])
            X_es_g2 = np.vstack([X_g2_by_step[s][es_cust] for s in train_steps])
            y_es_bin = np.concatenate([y_bin_by_step[s][es_cust] for s in train_steps])

            X_past_all = np.vstack([X_base_by_step[s] for s in train_steps])
            X_past_g2 = np.vstack([X_g2_by_step[s] for s in train_steps])
            y_past_bin = np.concatenate([y_bin_by_step[s] for s in train_steps])
            y_past_amt = np.concatenate([y_amt_by_step[s] for s in train_steps])
            t_past_all = np.concatenate([types_arr for _ in train_steps])

            X_cal = X_base_by_step[cal_step]
            X_cal_g2 = X_g2_by_step[cal_step]
            y_cal_bin = y_bin_by_step[cal_step]
            y_cal_amt = y_amt_by_step[cal_step]
            cal_rng = np.random.RandomState(seed * 300 + test_step)
            cal_prob_idx, cal_amt_idx = rolling_split(n_cust, cal_rng, train_ratio=0.50, stratify_labels=y_cal_bin)

            X_te = X_base_by_step[test_step]
            X_te_g2 = X_g2_by_step[test_step]
            y_te_bin = y_bin_by_step[test_step]
            y_te_amt = y_amt_by_step[test_step]

            # HistMean (exact same 201901..t-1 information window)
            hist_exp = monthly[:, :INITIAL_WINDOW + test_step]
            pos_h = hist_exp > 0
            p_hm = pos_h.mean(axis=1)
            cnt_h = pos_h.sum(axis=1)
            mu_hm = np.divide(hist_exp.sum(axis=1), cnt_h, out=np.zeros(n_cust), where=cnt_h > 0)
            s_hm = p_hm * np.maximum(mu_hm, 0.0)
            rows.append({
                "model": "HistMean", "calibration": "none", "train_start": "202001",
                "seed": seed, "step": test_step, "month": test_month,
                "n_pos_cal": int(y_cal_bin.sum()), "n_iso_levels": np.nan, "scale_factor": 1.0,
                **eval_score_metrics(s_hm, p_hm, y_te_bin, y_te_amt, types_arr, all_idx),
            })

            # Severity heads on past positives <= t-2
            pos_past = y_past_bin > 0
            sw_past_g1 = compute_group_weights(t_past_all, y_past_bin)
            sev_g0 = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], None, seed=seed,
                objective="huber", target_transform="log1p",
            )
            sev_g1 = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past], seed=seed,
                objective="huber", target_transform="log1p",
            )
            sev_tw = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], None, seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )
            sev_g2 = train_lgbm_amount_custom(
                X_past_g2[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past], seed=seed,
                objective="huber", target_transform="log1p",
            )

            mu_cal_g0, mu_te_g0 = predict_lgbm_amount_model(sev_g0, X_cal), predict_lgbm_amount_model(sev_g0, X_te)
            mu_cal_g1, mu_te_g1 = predict_lgbm_amount_model(sev_g1, X_cal), predict_lgbm_amount_model(sev_g1, X_te)
            mu_te_tw = predict_lgbm_amount_model(sev_tw, X_te)
            mu_cal_g2, mu_te_g2 = predict_lgbm_amount_model(sev_g2, X_cal_g2), predict_lgbm_amount_model(sev_g2, X_te_g2)

            tp_specs = [
                ("TP_BCE_G0", False, 0, X_fit, X_es, X_cal, X_te, mu_cal_g0, mu_te_g0),
                ("TP_F20_G0", True, 0, X_fit, X_es, X_cal, X_te, mu_cal_g0, mu_te_g0),
                ("TP_F20_G1", True, 1, X_fit, X_es, X_cal, X_te, mu_cal_g1, mu_te_g1),
                ("TP_F20_G2", True, 2, X_fit_g2, X_es_g2, X_cal_g2, X_te_g2, mu_cal_g2, mu_te_g2),
            ]
            for name, use_focal, glvl, xf, xe, xc, xt, muc, mut in tp_specs:
                sw_f = get_sample_weights(glvl, t_fit, y_fit_bin)
                b = train_lgbm_classifier_custom(
                    xf, y_fit_bin, sw_f, xe, y_es_bin,
                    use_focal=use_focal, seed=seed, focal_gamma=2.0,
                )
                z_cal = _raw_margin_from_booster(b, xc, use_focal)
                z_te = _raw_margin_from_booster(b, xt, use_focal)
                p_uncal = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)

                rows.append({
                    "model": name, "calibration": "none", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin.sum()), "n_iso_levels": np.nan, "scale_factor": 1.0,
                    **eval_score_metrics(p_uncal * mut, p_uncal, y_te_bin, y_te_amt, types_arr, all_idx),
                })

                cals = fit_probability_calibrators(z_cal[cal_prob_idx], y_cal_bin[cal_prob_idx])
                p_iso = apply_probability_calibration(z_te, "iso", cals)
                n_iso_levels = int(len(np.unique(p_iso)))
                rows.append({
                    "model": name, "calibration": "lag_iso", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()), "n_iso_levels": n_iso_levels, "scale_factor": 1.0,
                    **eval_score_metrics(p_iso * mut, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                })

                if name == "TP_F20_G1":
                    p_cal_amt = apply_probability_calibration(z_cal[cal_amt_idx], "iso", cals)
                    s_cal_amt = p_cal_amt * muc[cal_amt_idx]
                    a_t = float(y_cal_amt[cal_amt_idx].sum() / s_cal_amt.sum()) if s_cal_amt.sum() > 0 else np.nan
                    if np.isfinite(a_t):
                        rows.append({
                            "model": "TP_F20_G1_LagScale", "calibration": "lag_iso_scale", "train_start": "202001",
                            "seed": seed, "step": test_step, "month": test_month,
                            "n_pos_cal": int(y_cal_bin[cal_amt_idx].sum()), "n_iso_levels": n_iso_levels, "scale_factor": a_t,
                            **eval_score_metrics(p_iso * mut * a_t, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                        })
                    rows.append({
                        "model": "TP_F20_G1_TweedieSev", "calibration": "lag_iso", "train_start": "202001",
                        "seed": seed, "step": test_step, "month": test_month,
                        "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()), "n_iso_levels": n_iso_levels, "scale_factor": 1.0,
                        **eval_score_metrics(p_iso * mu_te_tw, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                    })

            # One-stage direct Tweedie
            os_tw = train_lgbm_amount_custom(
                X_past_all, y_past_amt, None, seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )
            s_os_tw = predict_lgbm_amount_model(os_tw, X_te)
            rows.append({
                "model": "OS_Tweedie_G0", "calibration": "none", "train_start": "202001",
                "seed": seed, "step": test_step, "month": test_month,
                "n_pos_cal": int(y_cal_bin.sum()), "n_iso_levels": np.nan, "scale_factor": 1.0,
                **eval_score_metrics(s_os_tw, None, y_te_bin, y_te_amt, types_arr, all_idx),
            })

            # Jan-2020 excluded sensitivity on TP_F20_G1
            ts_nj = list(range(1, test_step - 1))
            X_fit_nj = np.vstack([X_base_by_step[s][fit_cust] for s in ts_nj])
            y_fit_nj = np.concatenate([y_bin_by_step[s][fit_cust] for s in ts_nj])
            t_fit_nj = np.concatenate([types_arr[fit_cust] for _ in ts_nj])
            X_es_nj = np.vstack([X_base_by_step[s][es_cust] for s in ts_nj])
            y_es_nj = np.concatenate([y_bin_by_step[s][es_cust] for s in ts_nj])
            X_past_nj = np.vstack([X_base_by_step[s] for s in ts_nj])
            y_pbin_nj = np.concatenate([y_bin_by_step[s] for s in ts_nj])
            y_pamt_nj = np.concatenate([y_amt_by_step[s] for s in ts_nj])
            t_past_nj = np.concatenate([types_arr for _ in ts_nj])
            sw_nj = compute_group_weights(t_fit_nj, y_fit_nj)
            sw_past_nj = compute_group_weights(t_past_nj, y_pbin_nj)
            b_nj = train_lgbm_classifier_custom(
                X_fit_nj, y_fit_nj, sw_nj, X_es_nj, y_es_nj,
                use_focal=True, seed=seed, focal_gamma=2.0,
            )
            sev_nj = train_lgbm_amount_custom(
                X_past_nj[y_pbin_nj > 0], y_pamt_nj[y_pbin_nj > 0], sw_past_nj[y_pbin_nj > 0], seed=seed,
                objective="huber", target_transform="log1p",
            )
            z_cal_nj = _raw_margin_from_booster(b_nj, X_cal, True)
            z_te_nj = _raw_margin_from_booster(b_nj, X_te, True)
            cals_nj = fit_probability_calibrators(z_cal_nj[cal_prob_idx], y_cal_bin[cal_prob_idx])
            p_iso_nj = apply_probability_calibration(z_te_nj, "iso", cals_nj)
            mu_te_nj = predict_lgbm_amount_model(sev_nj, X_te)
            rows.append({
                "model": "TP_F20_G1", "calibration": "lag_iso", "train_start": "202002_noJan",
                "seed": seed, "step": test_step, "month": test_month,
                "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()), "n_iso_levels": int(len(np.unique(p_iso_nj))),
                "scale_factor": 1.0,
                **eval_score_metrics(p_iso_nj * mu_te_nj, p_iso_nj, y_te_bin, y_te_amt, types_arr, all_idx),
            })

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(OUT_DIR / "06d_chronological_expanding_monthly.csv", index=False)
    sum_df = detail_df.groupby(["model", "calibration", "train_start"], as_index=False).mean(numeric_only=True)
    sum_df.to_csv(OUT_DIR / "06c_chronological_expanding_summary.csv", index=False)
    print(sum_df[["model", "calibration", "train_start", "auc", "ap", "ece_width", "amount_ratio", "mae", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "queue_100k_frac"]].to_string(index=False))
    log(f"Stage 6B complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Run Stage 6B expanding-window 3-seed chronological benchmark (Table 9).").parse_args()
    main()
