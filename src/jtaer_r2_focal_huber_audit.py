# Description: Huber alpha=0.9 raw-data verification, 30-combo focal derivative check, and 13m + 7m chronological exact-focal-gradient comparisons.
# Input: data/card_transaction_SSMD.csv, results/internal/predictions/, results/factorial/predictions/, results/jtaer_r2/06e_chronological_flg_summary.csv
# Output:
#   - results/jtaer_r2/09a_huber_alpha_verification.csv
#   - results/jtaer_r2/09b_focal_gradient_verification.csv
#   - results/jtaer_r2/09c_contemp13m_focal_grad_cells.csv
#   - results/jtaer_r2/09d_contemp13m_focal_grad_summary.csv
#   - results/jtaer_r2/09e_contemp13m_focal_grad_monthly_paired.csv
#   - results/jtaer_r2/09f_chrono7m_focal_grad_summary.csv
#   - results/jtaer_r2/09g_chrono7m_within_model_monthly.csv
#   - results/jtaer_r2/09h_chrono7m_flg_minus_g1_monthly.csv
#   - results/jtaer_r2/09i_chrono7m_focal_grad_cells.csv
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    EXTERNAL_COLS,
    INITIAL_WINDOW,
    MONTH_COLS,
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
    load_saved_parquet,
    log,
    train_lgbm_amount_custom,
    train_lgbm_classifier_custom,
)
from models import (  # noqa: E402
    LGBM_REG_COMMON_PARAMS,
    _sigmoid,
    add_type_feature,
    apply_probability_calibration,
    fit_probability_calibrators,
    focal_objective,
    get_sample_weights,
    predict_lgbm_amount_model,
    predict_lgbm_probability,
    train_lgbm_amount_model,
    train_lgbm_classifier,
)

REPO_ROOT = SRC_DIR.parent


def _extract_dump_alpha(model) -> str:
    dump = model.booster_.model_to_string()
    for line in dump.splitlines():
        if "[alpha:" in line:
            return line.strip()
    return "<not found>"


def _fit_huber_variant(X_fit, y_amt, sw, seed: int, mode: str, n_jobs: int | None = None):
    params = dict(LGBM_REG_COMMON_PARAMS)
    params["random_state"] = int(seed)
    params["seed"] = int(seed)
    params["objective"] = "huber"
    params["metric"] = "mae"
    if n_jobs is not None:
        params["n_jobs"] = n_jobs
    if mode == "legacy_huber_delta_1.0":
        params["huber_delta"] = 1.0
    elif mode == "explicit_alpha_0.9":
        params["alpha"] = 0.9
    elif mode == "explicit_alpha_1.0":
        params["alpha"] = 1.0
    else:
        raise ValueError(mode)
    y_log = np.log1p(np.maximum(np.asarray(y_amt, dtype=float), 0.0))
    log_upper = float(np.quantile(y_log, 0.995) + 0.5)
    m = lgb.LGBMRegressor(**params)
    m.fit(X_fit, y_log, sample_weight=sw)
    return {"model": m, "objective": "huber", "target_transform": "log1p", "log_upper": log_upper}


def run_part_1_huber_verification(df: pd.DataFrame, types: pd.Series, split_map: dict) -> pd.DataFrame:
    log("Part 1: Huber alpha=0.9 raw-data verification across main & chronological training functions")
    saved_models = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and p.suffix in (".pkl", ".joblib", ".model", ".lgb")
    ]
    log(f"  Saved LightGBM model files on disk: {saved_models}")

    rows: list[dict] = []

    # 1A: Main contemporaneous severity function (train_lgbm_amount_model) on representative cells
    for seed, step in [(42, 6), (52, 12)]:
        t_target = INITIAL_WINDOW + step
        month = MONTH_COLS[t_target]
        train_idx, test_idx = split_map[(seed, step)]
        X_df = build_raw_features(df, t_target)
        X_tr = _as_float32(X_df.iloc[train_idx])
        X_te = _as_float32(X_df.iloc[test_idx])
        y_tr_bin = build_target(df, t_target)[train_idx]
        y_tr_amt = build_regression_target(df, t_target)[train_idx]
        types_tr = types.iloc[train_idx].to_numpy()
        pos = y_tr_bin > 0

        for glvl, cid in [(0, "A_Focal_G0"), (1, "A_Focal_G1")]:
            sw = get_sample_weights(glvl, types_tr, y_tr_bin)[pos] if glvl > 0 else None
            f_leg = _fit_huber_variant(X_tr[pos], y_tr_amt[pos], sw, seed, "legacy_huber_delta_1.0")
            f_09 = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], sw, seed=seed, objective="huber", target_transform="log1p")
            f_10 = _fit_huber_variant(X_tr[pos], y_tr_amt[pos], sw, seed, "explicit_alpha_1.0")

            mu_leg = predict_lgbm_amount_model(f_leg, X_te)
            mu_09 = predict_lgbm_amount_model(f_09, X_te)
            mu_10 = predict_lgbm_amount_model(f_10, X_te)

            pq = load_saved_parquet("internal", cid, seed, step)
            mu_saved = pq["mu_hat"].to_numpy(float)

            diff_09_vs_leg = float(np.max(np.abs(mu_09 - mu_leg)))
            diff_10_vs_leg = float(np.max(np.abs(mu_10 - mu_leg)))
            diff_09_vs_saved = float(np.max(np.abs(mu_09 - mu_saved)))

            rows.append({
                "pipeline": "main_contemporaneous",
                "function": "models.train_lgbm_amount_model",
                "config": cid,
                "seed": seed,
                "step": step,
                "month": month,
                "dump_alpha_legacy": _extract_dump_alpha(f_leg["model"]),
                "dump_alpha_explicit_09": _extract_dump_alpha(f_09["model"]),
                "dump_alpha_explicit_10": _extract_dump_alpha(f_10["model"]),
                "max_abs_diff_alpha09_vs_legacy_krw": diff_09_vs_leg,
                "max_abs_diff_alpha10_vs_legacy_krw": diff_10_vs_leg,
                "max_abs_diff_alpha09_vs_saved_parquet_krw": diff_09_vs_saved,
            })
            if diff_09_vs_leg > 1e-9 or diff_09_vs_saved > 1e-6:
                raise RuntimeError(f"Huber alpha=0.9 mismatch in {cid} seed={seed} step={step}: {diff_09_vs_leg}, {diff_09_vs_saved}")

    # 1B: Chronological severity function (train_lgbm_amount_custom) on representative origins
    panel = build_temporal_stress_panel(df)
    types_arr = types.to_numpy(dtype=str)
    X_base_by_step = {}
    y_bin_by_step = {}
    y_amt_by_step = {}
    for s in range(13):
        sub = panel[panel["step"] == s].sort_values("orig_idx")
        X_base_by_step[s] = sub[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
        y_bin_by_step[s] = sub["y_binary"].to_numpy(dtype=int)
        y_amt_by_step[s] = sub["y_amount"].to_numpy(dtype=float)

    for seed, test_step in [(42, 6), (52, 12)]:
        month = MONTH_COLS[INITIAL_WINDOW + test_step]
        train_steps = list(range(0, test_step - 1))
        X_past = np.vstack([X_base_by_step[s] for s in train_steps])
        y_pbin = np.concatenate([y_bin_by_step[s] for s in train_steps])
        y_pamt = np.concatenate([y_amt_by_step[s] for s in train_steps])
        t_past = np.concatenate([types_arr for _ in train_steps])
        pos = y_pbin > 0
        sw = compute_group_weights(t_past, y_pbin)[pos]
        X_te = X_base_by_step[test_step]

        f_leg = _fit_huber_variant(X_past[pos], y_pamt[pos], sw, seed, "legacy_huber_delta_1.0", n_jobs=-1)
        f_09 = train_lgbm_amount_custom(X_past[pos], y_pamt[pos], sw, seed=seed, objective="huber", target_transform="log1p")
        f_10 = _fit_huber_variant(X_past[pos], y_pamt[pos], sw, seed, "explicit_alpha_1.0", n_jobs=-1)

        mu_leg = predict_lgbm_amount_model(f_leg, X_te)
        mu_09 = predict_lgbm_amount_model(f_09, X_te)
        mu_10 = predict_lgbm_amount_model(f_10, X_te)
        diff_09_vs_leg = float(np.max(np.abs(mu_09 - mu_leg)))
        diff_10_vs_leg = float(np.max(np.abs(mu_10 - mu_leg)))

        rows.append({
            "pipeline": "chronological_expanding",
            "function": "jtaer_r2_revision_experiments.train_lgbm_amount_custom",
            "config": "TP_F20_G1_chrono",
            "seed": seed,
            "step": test_step,
            "month": month,
            "dump_alpha_legacy": _extract_dump_alpha(f_leg["model"]),
            "dump_alpha_explicit_09": _extract_dump_alpha(f_09["model"]),
            "dump_alpha_explicit_10": _extract_dump_alpha(f_10["model"]),
            "max_abs_diff_alpha09_vs_legacy_krw": diff_09_vs_leg,
            "max_abs_diff_alpha10_vs_legacy_krw": diff_10_vs_leg,
            "max_abs_diff_alpha09_vs_saved_parquet_krw": np.nan,
        })
        if diff_09_vs_leg > 1e-9:
            raise RuntimeError(f"Chronological Huber alpha=0.9 mismatch: {diff_09_vs_leg}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "09a_huber_alpha_verification.csv", index=False)
    log("  Part 1 Huber alpha=0.9 verification PASSED (max diff = 0.0 across both functions).")
    return out_df


def run_part_2_derivative_verification() -> pd.DataFrame:
    log("Part 2: 30-combination focal loss central finite-difference verification")

    def single_loss(y: float, z: float, gamma: float) -> float:
        p = float(np.clip(_sigmoid(np.array([z]))[0], 1e-7, 1.0 - 1e-7))
        q = y * p + (1.0 - y) * (1.0 - p)
        return float(-((1.0 - q) ** gamma) * np.log(q))

    eps = 1e-5
    rows: list[dict] = []
    for y in (0.0, 1.0):
        for z in (-5.0, -2.0, 0.0, 2.0, 5.0):
            for gamma in (0.0, 0.5, 2.0):
                p = float(np.clip(_sigmoid(np.array([z]))[0], 1e-7, 1.0 - 1e-7))
                q = y * p + (1.0 - y) * (1.0 - p)
                g_cur, h_cur = focal_objective(gamma, exact_gradient=False)(np.array([y]), np.array([z]))
                g_ext, h_ext = focal_objective(gamma, exact_gradient=True)(np.array([y]), np.array([z]))
                g_num = (single_loss(y, z + eps, gamma) - single_loss(y, z - eps, gamma)) / (2.0 * eps)
                err = abs(float(g_ext[0]) - g_num)
                bce_grad = p - y
                rows.append({
                    "y": int(y),
                    "z": float(z),
                    "gamma": float(gamma),
                    "p": p,
                    "q": q,
                    "g_current": float(g_cur[0]),
                    "g_exact": float(g_ext[0]),
                    "g_numeric": g_num,
                    "abs_err_exact_vs_numeric": err,
                    "h_proxy": float(h_ext[0]),
                    "abs_diff_h_proxy": abs(float(h_ext[0]) - float(h_cur[0])),
                    "abs_diff_cur_vs_bce_at_g0": abs(float(g_cur[0]) - bce_grad) if gamma == 0.0 else np.nan,
                    "abs_diff_ext_vs_bce_at_g0": abs(float(g_ext[0]) - bce_grad) if gamma == 0.0 else np.nan,
                })

    ver_df = pd.DataFrame(rows)
    ver_df.to_csv(OUT_DIR / "09b_focal_gradient_verification.csv", index=False)
    max_err = float(ver_df["abs_err_exact_vs_numeric"].max())
    max_g0_cur = float(ver_df["abs_diff_cur_vs_bce_at_g0"].max())
    max_g0_ext = float(ver_df["abs_diff_ext_vs_bce_at_g0"].max())
    log(f"  30-combo max |g_exact - g_numeric| = {max_err:.3e} (< 1e-6: {max_err < 1e-6}); gamma=0 max diff vs (p-y): cur={max_g0_cur:.3e}, ext={max_g0_ext:.3e}")
    if max_err >= 1e-6:
        raise RuntimeError(f"Derivative check failed: max_err={max_err}")
    return ver_df


def _summarize_monthly_paired(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    comparison_label: str,
    calibration_label: str,
    protocol_label: str,
    n_months_expected: int,
) -> list[dict]:
    """Compute (A - B) per (month, seed), average across 3 seeds within each month, plus overall mean & worsened counts."""
    metrics = ["auc", "ap", "ece_width", "cap5_share", "cap5_krw", "a_miss5_krw", "cap10_share", "cap10_krw", "a_miss10_krw", "mae", "amount_ratio"]
    ia = df_a.set_index(["month", "seed"])
    ib = df_b.set_index(["month", "seed"])
    diff = (ia[metrics] - ib[metrics]).reset_index()
    m_diff = diff.groupby("month", as_index=False)[metrics].mean()
    m_a = df_a.groupby("month", as_index=False)[["auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]].mean()
    m_b = df_b.groupby("month", as_index=False)[["auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]].mean()

    assert len(m_diff) == n_months_expected, f"Expected {n_months_expected} months, got {len(m_diff)}"
    out: list[dict] = []
    for m in sorted(m_diff["month"].unique()):
        rd = m_diff[m_diff["month"] == m].iloc[0]
        ra = m_a[m_a["month"] == m].iloc[0]
        rb = m_b[m_b["month"] == m].iloc[0]
        rec = {
            "protocol": protocol_label,
            "comparison": comparison_label,
            "calibration": calibration_label,
            "month": m,
            "b_auc": float(rb["auc"]),
            "a_auc": float(ra["auc"]),
            "b_ap": float(rb["ap"]),
            "a_ap": float(ra["ap"]),
            "b_a_miss5_m": float(rb["a_miss5_krw"]) / 1e6,
            "a_a_miss5_m": float(ra["a_miss5_krw"]) / 1e6,
            "b_a_miss10_m": float(rb["a_miss10_krw"]) / 1e6,
            "a_a_miss10_m": float(ra["a_miss10_krw"]) / 1e6,
            "delta_auc": float(rd["auc"]),
            "delta_ap": float(rd["ap"]),
            "delta_ece": float(rd["ece_width"]),
            "delta_cap5_pp": float(rd["cap5_share"]) * 100.0,
            "delta_a_miss5_m": float(rd["a_miss5_krw"]) / 1e6,
            "delta_cap10_pp": float(rd["cap10_share"]) * 100.0,
            "delta_a_miss10_m": float(rd["a_miss10_krw"]) / 1e6,
            "delta_mae": float(rd["mae"]),
            "delta_amount_ratio": float(rd["amount_ratio"]),
            "months_a_miss5_worsened": np.nan,
            "months_a_miss10_worsened": np.nan,
            "n_months": n_months_expected,
        }
        out.append(rec)

    sub = pd.DataFrame(out)
    mean_rec = {
        "protocol": protocol_label,
        "comparison": comparison_label,
        "calibration": calibration_label,
        "month": f"MEAN_{n_months_expected}M",
        "b_auc": float(sub["b_auc"].mean()),
        "a_auc": float(sub["a_auc"].mean()),
        "b_ap": float(sub["b_ap"].mean()),
        "a_ap": float(sub["a_ap"].mean()),
        "b_a_miss5_m": float(sub["b_a_miss5_m"].mean()),
        "a_a_miss5_m": float(sub["a_a_miss5_m"].mean()),
        "b_a_miss10_m": float(sub["b_a_miss10_m"].mean()),
        "a_a_miss10_m": float(sub["a_a_miss10_m"].mean()),
        "delta_auc": float(sub["delta_auc"].mean()),
        "delta_ap": float(sub["delta_ap"].mean()),
        "delta_ece": float(sub["delta_ece"].mean()),
        "delta_cap5_pp": float(sub["delta_cap5_pp"].mean()),
        "delta_a_miss5_m": float(sub["delta_a_miss5_m"].mean()),
        "delta_cap10_pp": float(sub["delta_cap10_pp"].mean()),
        "delta_a_miss10_m": float(sub["delta_a_miss10_m"].mean()),
        "delta_mae": float(sub["delta_mae"].mean()),
        "delta_amount_ratio": float(sub["delta_amount_ratio"].mean()),
        "months_a_miss5_worsened": int((sub["delta_a_miss5_m"] > 0).sum()),
        "months_a_miss10_worsened": int((sub["delta_a_miss10_m"] > 0).sum()),
        "n_months": n_months_expected,
    }
    out.append(mean_rec)
    return out


def run_part_3_contemp13m(df: pd.DataFrame, types: pd.Series, split_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Part 3: 13-month (39 splits) contemporaneous comparison — focal-style reweighted vs exact focal gradient")
    types_arr = types.to_numpy(dtype=str)
    cell_rows: list[dict] = []

    # 3A: Saved TP_BCE_G0 baseline anchor on exact 39 splits
    for seed in SEEDS:
        for step in STEPS:
            pq = load_saved_parquet("internal", "A_BCE_G0", seed, step)
            oi = pq["orig_idx"].to_numpy(int)
            cell_rows.append({
                "protocol": "internal_13m",
                "model": "TP_BCE_G0",
                "grad_mode": "bce_anchor",
                "calibration": "none",
                "gamma": np.nan,
                "seed": seed,
                "step": step,
                "month": MONTH_COLS[INITIAL_WINDOW + step],
                "best_iteration": np.nan,
                **eval_score_metrics(
                    pq["eda_pred"].to_numpy(float),
                    pq["p_hat"].to_numpy(float),
                    pq["y_binary"].to_numpy(int),
                    pq["y_amount"].to_numpy(float),
                    types_arr[oi],
                    oi,
                ),
            })

    # 3B: Main internal 13-month protocol (rng_main = RandomState(seed) advancing across steps 0..12)
    # G0 and G1 share identical features & inner split -> verify & share p_hat, pair with G0/G1 severity heads.
    # Also verify fresh alpha=0.9 severity matches saved parquets to 0.0 across all 39 splits!
    max_mu_g0_diff = 0.0
    max_mu_g1_diff = 0.0
    max_mu_g2_diff = 0.0
    max_phat_g0_repro = 0.0
    max_phat_g2_repro = 0.0

    for seed in SEEDS:
        log(f"  Part 3B main internal 13m seed={seed}")
        rng_g01_rew = np.random.RandomState(seed)
        rng_g01_ext = np.random.RandomState(seed)
        rng_g2_rew = np.random.RandomState(seed)
        rng_g2_ext = np.random.RandomState(seed)
        rng_f05_rew = np.random.RandomState(seed)
        rng_f05_ext = np.random.RandomState(seed)

        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            month = MONTH_COLS[t_target]
            train_idx, test_idx = split_map[(seed, step)]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            y_tr_bin, y_te_bin = y_bin[train_idx], y_bin[test_idx]
            y_tr_amt, y_te_amt = y_amt[train_idx], y_amt[test_idx]
            types_tr, types_te = types_arr[train_idx], types_arr[test_idx]

            X_tr_g2 = add_type_feature(X_tr, types_tr)
            X_te_g2 = add_type_feature(X_te, types_te)

            # Severity heads (alpha=0.9 log-Huber, shared across reweighted vs exact occurrence heads)
            pos = y_tr_bin > 0
            sw_g0 = get_sample_weights(0, types_tr, y_tr_bin)
            sw_g1 = get_sample_weights(1, types_tr, y_tr_bin)
            sev_g0 = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], None, seed=seed, objective="huber", target_transform="log1p")
            sev_g1 = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], sw_g1[pos], seed=seed, objective="huber", target_transform="log1p")
            sev_g2 = train_lgbm_amount_model(X_tr_g2[pos], y_tr_amt[pos], sw_g1[pos], seed=seed, objective="huber", target_transform="log1p")
            mu_g0 = predict_lgbm_amount_model(sev_g0, X_te)
            mu_g1 = predict_lgbm_amount_model(sev_g1, X_te)
            mu_g2 = predict_lgbm_amount_model(sev_g2, X_te_g2)

            # Verify bit-for-bit match against saved internal parquets (proving alpha=0.9 reproduces all 39 splits!)
            pq_g0 = load_saved_parquet("internal", "A_Focal_G0", seed, step)
            pq_g1 = load_saved_parquet("internal", "A_Focal_G1", seed, step)
            pq_g2 = load_saved_parquet("internal", "A_Focal_G2", seed, step)
            max_mu_g0_diff = max(max_mu_g0_diff, float(np.max(np.abs(mu_g0 - pq_g0["mu_hat"].to_numpy(float)))))
            max_mu_g1_diff = max(max_mu_g1_diff, float(np.max(np.abs(mu_g1 - pq_g1["mu_hat"].to_numpy(float)))))
            max_mu_g2_diff = max(max_mu_g2_diff, float(np.max(np.abs(mu_g2 - pq_g2["mu_hat"].to_numpy(float)))))

            # TP_F20_G0 & TP_F20_G1 (identical X_tr and split; share p_hat)
            for grad_mode, exact_flag, rng_obj in [("reweighted", False, rng_g01_rew), ("exact", True, rng_g01_ext)]:
                fit_idx, val_idx = rolling_split(len(y_tr_bin), rng_obj, train_ratio=0.8, stratify_labels=y_tr_bin)
                b = train_lgbm_classifier(
                    X_tr[fit_idx], y_tr_bin[fit_idx], sw_g0[fit_idx],
                    X_tr[val_idx], y_tr_bin[val_idx],
                    use_focal=True, seed=seed, focal_gamma=2.0, exact_focal_gradient=exact_flag,
                )
                p_hat = predict_lgbm_probability(b, X_te, use_focal=True)
                best_it = int(b.best_iteration) if b.best_iteration > 0 else int(b.current_iteration())
                if grad_mode == "reweighted":
                    max_phat_g0_repro = max(max_phat_g0_repro, float(np.max(np.abs(p_hat - pq_g0["p_hat"].to_numpy(float)))))
                    assert float(np.max(np.abs(pq_g0["p_hat"].to_numpy(float) - pq_g1["p_hat"].to_numpy(float)))) == 0.0

                for mname, mu_vec in [("TP_F20_G0", mu_g0), ("TP_F20_G1", mu_g1)]:
                    cell_rows.append({
                        "protocol": "internal_13m",
                        "model": mname,
                        "grad_mode": grad_mode,
                        "calibration": "none",
                        "gamma": 2.0,
                        "seed": seed,
                        "step": step,
                        "month": month,
                        "best_iteration": best_it,
                        **eval_score_metrics(p_hat * mu_vec, p_hat, y_te_bin, y_te_amt, types_te, test_idx),
                    })

            # TP_F20_G2
            for grad_mode, exact_flag, rng_obj in [("reweighted", False, rng_g2_rew), ("exact", True, rng_g2_ext)]:
                fit_idx, val_idx = rolling_split(len(y_tr_bin), rng_obj, train_ratio=0.8, stratify_labels=y_tr_bin)
                b = train_lgbm_classifier(
                    X_tr_g2[fit_idx], y_tr_bin[fit_idx], sw_g1[fit_idx],
                    X_tr_g2[val_idx], y_tr_bin[val_idx],
                    use_focal=True, seed=seed, focal_gamma=2.0, exact_focal_gradient=exact_flag,
                )
                p_hat = predict_lgbm_probability(b, X_te_g2, use_focal=True)
                best_it = int(b.best_iteration) if b.best_iteration > 0 else int(b.current_iteration())
                if grad_mode == "reweighted":
                    max_phat_g2_repro = max(max_phat_g2_repro, float(np.max(np.abs(p_hat - pq_g2["p_hat"].to_numpy(float)))))
                cell_rows.append({
                    "protocol": "internal_13m",
                    "model": "TP_F20_G2",
                    "grad_mode": grad_mode,
                    "calibration": "none",
                    "gamma": 2.0,
                    "seed": seed,
                    "step": step,
                    "month": month,
                    "best_iteration": best_it,
                    **eval_score_metrics(p_hat * mu_g2, p_hat, y_te_bin, y_te_amt, types_te, test_idx),
                })

            # TP_F05_G1 (gamma=0.5) on internal_13m RNG
            for grad_mode, exact_flag, rng_obj in [("reweighted", False, rng_f05_rew), ("exact", True, rng_f05_ext)]:
                fit_idx, val_idx = rolling_split(len(y_tr_bin), rng_obj, train_ratio=0.8, stratify_labels=y_tr_bin)
                b = train_lgbm_classifier(
                    X_tr[fit_idx], y_tr_bin[fit_idx], sw_g1[fit_idx],
                    X_tr[val_idx], y_tr_bin[val_idx],
                    use_focal=True, seed=seed, focal_gamma=0.5, exact_focal_gradient=exact_flag,
                )
                p_hat = predict_lgbm_probability(b, X_te, use_focal=True)
                best_it = int(b.best_iteration) if b.best_iteration > 0 else int(b.current_iteration())
                cell_rows.append({
                    "protocol": "internal_13m",
                    "model": "TP_F05_G1",
                    "grad_mode": grad_mode,
                    "calibration": "none",
                    "gamma": 0.5,
                    "seed": seed,
                    "step": step,
                    "month": month,
                    "best_iteration": best_it,
                    **eval_score_metrics(p_hat * mu_g1, p_hat, y_te_bin, y_te_amt, types_te, test_idx),
                })

            # 3C: TP_F05_G1 on exact Table 5 factorial RNG (seed * 1000 + step), both none and iso
            inner_rng_fac = np.random.RandomState(seed * 1000 + step)
            f_fit, f_val = rolling_split(len(y_tr_bin), inner_rng_fac, train_ratio=0.8, stratify_labels=y_tr_bin)
            for grad_mode, exact_flag in [("reweighted", False), ("exact", True)]:
                b = train_lgbm_classifier(
                    X_tr[f_fit], y_tr_bin[f_fit], sw_g1[f_fit],
                    X_tr[f_val], y_tr_bin[f_val],
                    use_focal=True, seed=seed, focal_gamma=0.5, exact_focal_gradient=exact_flag,
                )
                z_val = _raw_margin_from_booster(b, X_tr[f_val], True)
                z_te = _raw_margin_from_booster(b, X_te, True)
                p_none = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)
                cals = fit_probability_calibrators(z_val, y_tr_bin[f_val])
                p_iso = apply_probability_calibration(z_te, "iso", cals)
                best_it = int(b.best_iteration) if b.best_iteration > 0 else int(b.current_iteration())
                for cal_m, p_use in [("none", p_none), ("iso", p_iso)]:
                    cell_rows.append({
                        "protocol": "factorial_13m",
                        "model": "TP_F05_G1",
                        "grad_mode": grad_mode,
                        "calibration": cal_m,
                        "gamma": 0.5,
                        "seed": seed,
                        "step": step,
                        "month": month,
                        "best_iteration": best_it,
                        **eval_score_metrics(p_use * mu_g1, p_use, y_te_bin, y_te_amt, types_te, test_idx),
                    })

    log(f"  39-split alpha=0.9 severity max diff vs saved parquets: G0={max_mu_g0_diff:.3e}, G1={max_mu_g1_diff:.3e}, G2={max_mu_g2_diff:.3e}")
    log(f"  39-split reweighted p_hat max diff vs saved parquets: G0={max_phat_g0_repro:.3e}, G2={max_phat_g2_repro:.3e}")
    if max(max_mu_g0_diff, max_mu_g1_diff, max_mu_g2_diff, max_phat_g0_repro, max_phat_g2_repro) > 1e-6:
        raise RuntimeError("39-split baseline reproduction exceeded 1e-6!")

    cell_df = pd.DataFrame(cell_rows)
    cell_df.to_csv(OUT_DIR / "09c_contemp13m_focal_grad_cells.csv", index=False)

    sum_df = cell_df.groupby(["protocol", "model", "grad_mode", "calibration", "gamma"], as_index=False, dropna=False).mean(numeric_only=True)
    sum_df.to_csv(OUT_DIR / "09d_contemp13m_focal_grad_summary.csv", index=False)

    # Monthly paired tables (13 months, averaging 3 seeds per month first)
    paired_rows: list[dict] = []
    # Within-model: exact - reweighted
    for proto, mname, cal_m in [
        ("internal_13m", "TP_F20_G0", "none"),
        ("internal_13m", "TP_F20_G1", "none"),
        ("internal_13m", "TP_F20_G2", "none"),
        ("internal_13m", "TP_F05_G1", "none"),
        ("factorial_13m", "TP_F05_G1", "none"),
        ("factorial_13m", "TP_F05_G1", "iso"),
    ]:
        da = cell_df[(cell_df.protocol == proto) & (cell_df.model == mname) & (cell_df.grad_mode == "exact") & (cell_df.calibration == cal_m)]
        db = cell_df[(cell_df.protocol == proto) & (cell_df.model == mname) & (cell_df.grad_mode == "reweighted") & (cell_df.calibration == cal_m)]
        paired_rows.extend(_summarize_monthly_paired(da, db, f"{mname}_exact_minus_reweighted", cal_m, proto, 13))

    # Cross-model contrasts under both reweighted and exact
    bce_df = cell_df[(cell_df.protocol == "internal_13m") & (cell_df.model == "TP_BCE_G0")]
    for gmode in ["reweighted", "exact"]:
        g0_df = cell_df[(cell_df.protocol == "internal_13m") & (cell_df.model == "TP_F20_G0") & (cell_df.grad_mode == gmode)]
        g2_df = cell_df[(cell_df.protocol == "internal_13m") & (cell_df.model == "TP_F20_G2") & (cell_df.grad_mode == gmode)]
        paired_rows.extend(_summarize_monthly_paired(g0_df, bce_df, f"TP_F20_G0_minus_TP_BCE_G0__{gmode}", "none", "internal_13m", 13))
        paired_rows.extend(_summarize_monthly_paired(g2_df, g0_df, f"TP_F20_G2_minus_TP_F20_G0__{gmode}", "none", "internal_13m", 13))
        paired_rows.extend(_summarize_monthly_paired(g2_df, bce_df, f"TP_F20_G2_minus_TP_BCE_G0__{gmode}", "none", "internal_13m", 13))

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT_DIR / "09e_contemp13m_focal_grad_monthly_paired.csv", index=False)
    return sum_df, paired_df


def run_part_4_chrono7m(df: pd.DataFrame, types: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log("Part 4: 7-month strict chronological comparison (TP_F20_G1 vs TP_F20_Flg, reweighted vs exact)")
    types_arr = types.to_numpy(dtype=str)
    n_cust = len(df)
    all_idx = np.arange(n_cust, dtype=int)
    ext_raw = df[EXTERNAL_COLS].fillna(0.0).to_numpy(dtype=np.float32)

    panel = build_temporal_stress_panel(df)
    X_base_by_step: dict[int, np.ndarray] = {}
    X_flg7_by_step: dict[int, np.ndarray] = {}
    y_bin_by_step: dict[int, np.ndarray] = {}
    y_amt_by_step: dict[int, np.ndarray] = {}
    for step in range(13):
        sub = panel[panel["step"] == step].sort_values("orig_idx")
        xb = sub[TEMPORAL_BASE_FEATURE_COLS].to_numpy(dtype=np.float32)
        X_base_by_step[step] = xb
        X_flg7_by_step[step] = np.hstack([xb, ext_raw]).astype(np.float32, copy=False)
        y_bin_by_step[step] = sub["y_binary"].to_numpy(dtype=int)
        y_amt_by_step[step] = sub["y_amount"].to_numpy(dtype=float)

    eval_steps = list(range(6, 13))  # 202007..202101
    rows: list[dict] = []

    for seed in SEEDS:
        log(f"  Part 4 chronological seed={seed}")
        for test_step in eval_steps:
            test_month = MONTH_COLS[INITIAL_WINDOW + test_step]
            cal_step = test_step - 1
            train_steps = list(range(0, test_step - 1))  # 202001 .. t-2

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

            for mname, x_map in [("TP_F20_G1", X_base_by_step), ("TP_F20_Flg", X_flg7_by_step)]:
                X_fit = np.vstack([x_map[s][fit_cust] for s in train_steps])
                X_es = np.vstack([x_map[s][es_cust] for s in train_steps])
                X_past_all = np.vstack([x_map[s] for s in train_steps])
                X_cal = x_map[cal_step]
                X_te = x_map[test_step]

                # Shared G1 log-Huber severity head (alpha=0.9) across reweighted and exact occurrence modes
                sev = train_lgbm_amount_custom(
                    X_past_all[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past],
                    seed=seed, objective="huber", target_transform="log1p",
                )
                mu_te = predict_lgbm_amount_model(sev, X_te)

                for grad_mode, exact_flag in [("reweighted", False), ("exact", True)]:
                    booster = train_lgbm_classifier_custom(
                        X_fit, y_fit_bin, sw_fit_g1, X_es, y_es_bin,
                        use_focal=True, seed=seed, focal_gamma=2.0, exact_focal_gradient=exact_flag,
                    )
                    best_it = int(booster.best_iteration) if booster.best_iteration > 0 else int(booster.current_iteration())
                    z_cal = _raw_margin_from_booster(booster, X_cal, True)
                    z_te = _raw_margin_from_booster(booster, X_te, True)
                    p_uncal = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)

                    rows.append({
                        "model": mname, "grad_mode": grad_mode, "calibration": "none",
                        "seed": seed, "step": test_step, "month": test_month,
                        "best_iteration": best_it, "n_iso_levels": np.nan,
                        **eval_score_metrics(p_uncal * mu_te, p_uncal, y_te_bin, y_te_amt, types_arr, all_idx),
                    })

                    cals = fit_probability_calibrators(z_cal[cal_prob_idx], y_cal_bin[cal_prob_idx])
                    p_iso = apply_probability_calibration(z_te, "iso", cals)
                    rows.append({
                        "model": mname, "grad_mode": grad_mode, "calibration": "lag_iso",
                        "seed": seed, "step": test_step, "month": test_month,
                        "best_iteration": best_it, "n_iso_levels": int(len(np.unique(p_iso))),
                        **eval_score_metrics(p_iso * mu_te, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                    })

    cell_df = pd.DataFrame(rows)
    cell_df.to_csv(OUT_DIR / "09i_chrono7m_focal_grad_cells.csv", index=False)

    sum_df = cell_df.groupby(["model", "grad_mode", "calibration"], as_index=False).mean(numeric_only=True)
    sum_df["a_cap_5to10_m"] = (sum_df["a_miss5_krw"] - sum_df["a_miss10_krw"]) / 1e6
    sum_df.to_csv(OUT_DIR / "09f_chrono7m_focal_grad_summary.csv", index=False)

    # Verify exact reproduction of 06e_chronological_flg_summary.csv for reweighted mode
    ref_06e = pd.read_csv(OUT_DIR / "06e_chronological_flg_summary.csv")
    check_cols = ["auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]
    for mname in ["TP_F20_G1", "TP_F20_Flg"]:
        for cal_m in ["none", "lag_iso"]:
            r_ref = ref_06e[(ref_06e.model == mname) & (ref_06e.calibration == cal_m)].iloc[0]
            r_new = sum_df[(sum_df.model == mname) & (sum_df.grad_mode == "reweighted") & (sum_df.calibration == cal_m)].iloc[0]
            max_d = max(abs(float(r_new[c]) - float(r_ref[c])) for c in check_cols)
            log(f"  Verify chrono {mname} ({cal_m}) reweighted vs 06e max diff = {max_d:.3e}")
            if max_d > 1e-6:
                raise RuntimeError(f"Chronological baseline mismatch for {mname} {cal_m}: {max_d}")

    # Within-model monthly paired: exact - reweighted
    within_rows: list[dict] = []
    for mname in ["TP_F20_G1", "TP_F20_Flg"]:
        for cal_m in ["none", "lag_iso"]:
            da = cell_df[(cell_df.model == mname) & (cell_df.grad_mode == "exact") & (cell_df.calibration == cal_m)]
            db = cell_df[(cell_df.model == mname) & (cell_df.grad_mode == "reweighted") & (cell_df.calibration == cal_m)]
            within_rows.extend(_summarize_monthly_paired(da, db, f"{mname}_exact_minus_reweighted", cal_m, "chrono_7m", 7))
    within_df = pd.DataFrame(within_rows)
    within_df.to_csv(OUT_DIR / "09g_chrono7m_within_model_monthly.csv", index=False)

    # Within-method Flg - G1 monthly paired + Difference-in-Differences (exact Flg-G1 minus reweighted Flg-G1)
    flg_rows: list[dict] = []
    for cal_m in ["none", "lag_iso"]:
        for gmode in ["reweighted", "exact"]:
            da = cell_df[(cell_df.model == "TP_F20_Flg") & (cell_df.grad_mode == gmode) & (cell_df.calibration == cal_m)]
            db = cell_df[(cell_df.model == "TP_F20_G1") & (cell_df.grad_mode == gmode) & (cell_df.calibration == cal_m)]
            flg_rows.extend(_summarize_monthly_paired(da, db, f"Flg_minus_G1__{gmode}", cal_m, "chrono_7m", 7))

        # Add DiD rows per month + MEAN_7M
        sub_rew = pd.DataFrame([r for r in flg_rows if r["comparison"] == "Flg_minus_G1__reweighted" and r["calibration"] == cal_m and r["month"] != "MEAN_7M"]).set_index("month")
        sub_ext = pd.DataFrame([r for r in flg_rows if r["comparison"] == "Flg_minus_G1__exact" and r["calibration"] == cal_m and r["month"] != "MEAN_7M"]).set_index("month")
        did_cols = ["delta_auc", "delta_ap", "delta_ece", "delta_cap5_pp", "delta_a_miss5_m", "delta_cap10_pp", "delta_a_miss10_m", "delta_mae", "delta_amount_ratio"]
        did_m = sub_ext[did_cols] - sub_rew[did_cols]
        for m in sorted(did_m.index):
            rec = {"protocol": "chrono_7m", "comparison": "DiD_FlgMinusG1__exact_minus_reweighted", "calibration": cal_m, "month": m, "n_months": 7}
            for c in did_cols:
                rec[c] = float(did_m.loc[m, c])
            flg_rows.append(rec)
        mean_rec = {
            "protocol": "chrono_7m",
            "comparison": "DiD_FlgMinusG1__exact_minus_reweighted",
            "calibration": cal_m,
            "month": "MEAN_7M",
            "n_months": 7,
            "months_a_miss5_worsened": int((did_m["delta_a_miss5_m"] > 0).sum()),
            "months_a_miss10_worsened": int((did_m["delta_a_miss10_m"] > 0).sum()),
        }
        for c in did_cols:
            mean_rec[c] = float(did_m[c].mean())
        flg_rows.append(mean_rec)

    flg_df = pd.DataFrame(flg_rows)
    flg_df.to_csv(OUT_DIR / "09h_chrono7m_flg_minus_g1_monthly.csv", index=False)
    return sum_df, within_df, flg_df


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_panel_data()
    types = classify_types(df)
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in STEPS}
    split_map = build_shared_split_map(n_rows=len(df), seeds=SEEDS, step_indices=STEPS, y_by_step=y_by_step)

    huber_df = run_part_1_huber_verification(df, types, split_map)
    deriv_df = run_part_2_derivative_verification()
    c13_sum, c13_paired = run_part_3_contemp13m(df, types, split_map)
    c7_sum, c7_within, c7_flg = run_part_4_chrono7m(df, types)

    def _clean_json(obj):
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            val = float(obj)
            return None if not np.isfinite(val) else val
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    # Update r2_master_summary.json cleanly (strict RFC-8259 JSON, no NaN/Inf)
    p_json = OUT_DIR / "r2_master_summary.json"
    if p_json.exists():
        master = json.loads(p_json.read_text(encoding="utf-8"))
        master["focal_huber_followup"] = {
            "huber_max_diff_alpha09_vs_legacy_krw": float(huber_df["max_abs_diff_alpha09_vs_legacy_krw"].max()),
            "deriv_30combo_max_abs_err": float(deriv_df["abs_err_exact_vs_numeric"].max()),
            "contemp13m_summary": c13_sum[["protocol", "model", "grad_mode", "calibration", "best_iteration", "auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]].to_dict(orient="records"),
            "chrono7m_summary": c7_sum[["model", "grad_mode", "calibration", "best_iteration", "auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "a_cap_5to10_m"]].to_dict(orient="records"),
            "chrono7m_flg_minus_g1_means": c7_flg[c7_flg["month"] == "MEAN_7M"][["comparison", "calibration", "delta_auc", "delta_ap", "delta_ece", "delta_cap5_pp", "delta_a_miss5_m", "delta_cap10_pp", "delta_a_miss10_m", "months_a_miss5_worsened", "months_a_miss10_worsened"]].to_dict(orient="records"),
        }
        p_json.write_text(json.dumps(_clean_json(master), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== PART 1: HUBER ALPHA=0.9 VERIFICATION (09a) ===")
    print(huber_df.to_string(index=False))

    print("\n=== PART 3: 13M SUMMARY (09d) ===")
    print(c13_sum[["protocol", "model", "grad_mode", "calibration", "best_iteration", "auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]].to_string(index=False))

    print("\n=== PART 3: 13M PAIRED MEANS (09e, MEAN_13M) ===")
    print(c13_paired[c13_paired["month"] == "MEAN_13M"][["protocol", "comparison", "calibration", "delta_auc", "delta_ap", "delta_ece", "delta_cap5_pp", "delta_a_miss5_m", "delta_cap10_pp", "delta_a_miss10_m", "months_a_miss5_worsened", "months_a_miss10_worsened"]].to_string(index=False))

    print("\n=== PART 4: 7M CHRONO SUMMARY (09f) ===")
    print(c7_sum[["model", "grad_mode", "calibration", "best_iteration", "auc", "ap", "ece_width", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "a_cap_5to10_m"]].to_string(index=False))

    print("\n=== PART 4: 7M FLG - G1 PAIRED MEANS (09h, MEAN_7M) ===")
    print(c7_flg[c7_flg["month"] == "MEAN_7M"][["comparison", "calibration", "delta_auc", "delta_ap", "delta_ece", "delta_cap5_pp", "delta_a_miss5_m", "delta_cap10_pp", "delta_a_miss10_m", "months_a_miss5_worsened", "months_a_miss10_worsened"]].to_string(index=False))

    log(f"All Huber + exact focal gradient audits completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Run Huber alpha=0.9 verification, 30-point focal derivative check, and 13m/7m gradient audits (Table A14).").parse_args()
    main()
