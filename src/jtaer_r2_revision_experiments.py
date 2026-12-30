# Description: Non-destructive empirical audit and revision experiments for JTAER-4555309 Round 2.
# Input: data/card_transaction_SSMD.csv, data/splits/seed_target_month_splits.csv, saved prediction parquets.
# Output: CSV and JSON result tables under results/jtaer_r2/ (existing tracked CSVs are untouched).
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    EXTERNAL_COLS,
    INITIAL_WINDOW,
    MONTH_COLS,
    TYPE_MAP,
    TYPE_ORDER,
    build_cb_flag_features,
    build_raw_features,
    build_regression_target,
    build_shared_split_map,
    build_target,
    classify_types,
    compute_group_weights,
    index_hash,
    load_panel_data,
    rolling_split,
)
from decision_support import _design_matrix, build_type_a_persistence_panel  # noqa: E402
from metrics import compute_aw_auc, monitoring_topk_indices  # noqa: E402
from models import (  # noqa: E402
    _as_float32,
    _sigmoid,
    add_type_feature,
    apply_probability_calibration,
    evaluate_global_threshold_metrics,
    evaluate_per_type_threshold_metrics,
    find_optimal_threshold_global,
    find_optimal_threshold_per_type,
    fit_probability_calibrators,
    focal_eval,
    focal_objective,
    get_sample_weights,
    predict_lgbm_amount_model,
    predict_lgbm_probability,
    train_lgbm_amount_model,
    train_lgbm_classifier,
)
from paths import (  # noqa: E402
    FACTORIAL_PREDICTIONS_DIR,
    PREDICTIONS_DIR,
    REPO_ROOT,
    RESULTS_ROOT,
)

OUT_DIR = RESULTS_ROOT / "jtaer_r2"
SEEDS = [42, 52, 62]
STEPS = list(range(13))
K_FRACS = (0.05, 0.10)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ece_equal_width(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def ece_equal_mass(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    qs = np.quantile(p, np.linspace(0.0, 1.0, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    idx = np.clip(np.digitize(p, qs[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def eval_score_metrics(
    score: np.ndarray,
    p_hat: np.ndarray | None,
    y_bin: np.ndarray,
    y_amt: np.ndarray,
    types: np.ndarray,
    orig_idx: np.ndarray,
) -> dict[str, float]:
    y_pos = np.maximum(y_amt, 0.0)
    is_a = types == "A"
    total_y = float(y_pos.sum())
    total_a = float(y_pos[is_a].sum())
    total_s = float(np.maximum(score, 0.0).sum())

    occ_score = p_hat if p_hat is not None else score
    auc = float(roc_auc_score(y_bin, occ_score)) if len(np.unique(y_bin)) == 2 else np.nan
    ap = float(average_precision_score(y_bin, occ_score)) if y_bin.sum() > 0 else np.nan
    a_aw_auc = float(compute_aw_auc(y_bin[is_a], occ_score[is_a], y_pos[is_a])) if is_a.sum() > 0 else np.nan
    ece_w = ece_equal_width(p_hat, y_bin) if p_hat is not None else np.nan
    ece_m = ece_equal_mass(p_hat, y_bin) if p_hat is not None else np.nan

    top5 = monitoring_topk_indices(score, orig_idx, 0.05)
    top10 = monitoring_topk_indices(score, orig_idx, 0.10)
    cap5 = float(y_pos[top5].sum())
    cap10 = float(y_pos[top10].sum())
    a_miss5 = total_a - float(y_pos[top5][is_a[top5]].sum())
    a_miss10 = total_a - float(y_pos[top10][is_a[top10]].sum())

    s_nn = np.maximum(score, 0.0)
    err = s_nn - y_pos
    q100 = s_nn >= 100_000.0
    q65 = s_nn >= 65_320.0
    rule_val = 0.10 * float(y_pos[q100].sum()) - 10_000.0 * float(q100.sum())

    out = {
        "auc": auc,
        "ap": ap,
        "a_aw_auc": a_aw_auc,
        "ece_width": ece_w,
        "ece_mass": ece_m,
        "mae": float(np.mean(np.abs(err))),
        "a_mae": float(np.mean(np.abs(err[is_a]))) if is_a.sum() else np.nan,
        "mean_bias": float(np.mean(err)),
        "amount_ratio": (total_s / total_y) if total_y > 0 else np.nan,
        "sum_pred": total_s,
        "sum_obs": total_y,
        "cap5_krw": cap5,
        "cap5_share": (cap5 / total_y) if total_y > 0 else np.nan,
        "a_miss5_krw": a_miss5,
        "cap10_krw": cap10,
        "cap10_share": (cap10 / total_y) if total_y > 0 else np.nan,
        "a_miss10_krw": a_miss10,
        "queue_100k_frac": float(q100.mean()),
        "queue_65320_frac": float(q65.mean()),
        "rule_val_krw": rule_val,
    }
    for g in TYPE_ORDER:
        m = types == g
        obs_g = float(y_pos[m].sum())
        pred_g = float(s_nn[m].sum())
        out[f"ratio_{g}"] = (pred_g / obs_g) if obs_g > 0 else np.nan
    return out


def _raw_margin_from_booster(booster, X: np.ndarray, use_focal: bool) -> np.ndarray:
    pred = np.asarray(booster.predict(X), dtype=float)
    if use_focal:
        return pred
    pred = np.clip(pred, 1e-7, 1.0 - 1e-7)
    return np.log(pred / (1.0 - pred))


def train_lgbm_classifier_custom(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weight: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    use_focal: bool,
    seed: int,
    focal_gamma: float = 2.0,
    max_depth: int = 5,
    num_leaves: int = 31,
    exact_focal_gradient: bool = False,
):
    params = {
        "verbosity": -1,
        "verbose": -1,
        "num_leaves": int(num_leaves),
        "max_depth": int(max_depth),
        "learning_rate": 0.05,
        "seed": int(seed),
        "random_state": int(seed),
        "n_jobs": -1,
    }
    if use_focal:
        params["objective"] = focal_objective(focal_gamma, exact_gradient=exact_focal_gradient)
        feval = focal_eval(focal_gamma)
    else:
        params["objective"] = "binary"
        params["metric"] = "binary_logloss"
        feval = None

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=sample_weight)
    kwargs = {
        "params": params,
        "train_set": dtrain,
        "num_boost_round": 200,
        "callbacks": [lgb.log_evaluation(-1)],
    }
    if feval is not None:
        kwargs["feval"] = feval
    if X_val is not None and y_val is not None and len(y_val) > 0 and 0 < y_val.sum() < len(y_val):
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        kwargs["valid_sets"] = [dval]
        kwargs["callbacks"] = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)]
    return lgb.train(**kwargs)


def train_lgbm_amount_custom(
    X_tr: np.ndarray,
    y_amt: np.ndarray,
    sample_weight: np.ndarray | None,
    seed: int,
    objective: str = "huber",
    target_transform: str = "log1p",
    tweedie_variance_power: float = 1.5,
    max_depth: int = 5,
    num_leaves: int = 31,
):
    params = {
        "verbosity": -1,
        "num_leaves": int(num_leaves),
        "max_depth": int(max_depth),
        "learning_rate": 0.05,
        "n_estimators": 200,
        "random_state": int(seed),
        "seed": int(seed),
        "n_jobs": -1,
    }
    if objective == "huber":
        params["objective"] = "huber"
        params["metric"] = "mae"
        params["alpha"] = 0.9
    elif objective == "tweedie":
        params["objective"] = "tweedie"
        params["metric"] = "tweedie"
        params["tweedie_variance_power"] = float(tweedie_variance_power)
    elif objective in ("l2", "regression"):
        params["objective"] = "regression"
        params["metric"] = "l2"
    else:
        raise ValueError(f"Unsupported objective={objective!r}")

    log_upper = np.nan
    if target_transform == "identity":
        y_fit = np.asarray(y_amt, dtype=float)
    elif target_transform == "log1p":
        y_fit = np.log1p(np.maximum(np.asarray(y_amt, dtype=float), 0.0))
        log_upper = float(np.quantile(y_fit, 0.995) + 0.5) if len(y_fit) else np.nan
    else:
        raise ValueError(f"Unsupported target_transform={target_transform!r}")

    model = lgb.LGBMRegressor(**params)
    model.fit(X_tr, y_fit, sample_weight=sample_weight)
    return {
        "model": model,
        "objective": objective,
        "target_transform": target_transform,
        "log_upper": log_upper,
    }


def load_saved_parquet(source: str, config_id: str, seed: int, step: int) -> pd.DataFrame:
    if source == "internal":
        p = PREDICTIONS_DIR / f"seed_{seed}_step_{step:02d}_{config_id}.parquet"
    elif source == "factorial":
        p = FACTORIAL_PREDICTIONS_DIR / config_id / f"seed_{seed}_step_{step:02d}.parquet"
    else:
        raise ValueError(source)
    return pd.read_parquet(p)


# ---------------------------------------------------------------------------
# Stage 1: 13-month Leakage Audit & Jan-2020 Exclusion Sensitivity
# ---------------------------------------------------------------------------
def run_stage_1(df: pd.DataFrame, split_map: dict) -> dict:
    log("Stage 1: 13-month leakage audit & Jan-2020 exclusion sensitivity")
    splits_csv = pd.read_csv(REPO_ROOT / "data" / "splits" / "seed_target_month_splits.csv")
    hash_lookup = {
        (int(r.seed), int(r.step)): (str(r.train_index_hash), str(r.test_index_hash))
        for r in splits_csv.itertuples(index=False)
    }

    leak_rows = []
    for step in STEPS:
        t_target = INITIAL_WINDOW + step
        month = MONTH_COLS[t_target]
        feat_cols = MONTH_COLS[:t_target]
        assert month not in feat_cols, f"Feature/target overlap at {month}"
        overlaps = []
        pos_counts = []
        for seed in SEEDS:
            tr, te = split_map[(seed, step)]
            h_tr, h_te = index_hash(tr), index_hash(te)
            exp_tr, exp_te = hash_lookup[(seed, step)]
            assert h_tr == exp_tr and h_te == exp_te, f"Split hash mismatch at {(seed, step)}"
            overlaps.append(int(len(np.intersect1d(tr, te))))
            y_b = build_target(df, t_target)
            pos_counts.append(int(y_b[te].sum()))
        assert all(o == 0 for o in overlaps)
        y_all = build_target(df, t_target)
        leak_rows.append({
            "step": step,
            "target_month": month,
            "internal_feature_start": feat_cols[0],
            "internal_feature_end": feat_cols[-1],
            "n_raw_features": len(feat_cols),
            "external_info_cutoff": "201912",
            "external_extract_month": "202001",
            "feature_target_col_overlap": 0,
            "max_train_test_customer_overlap": max(overlaps),
            "total_positives": int(y_all.sum()),
            "pos_rate": float(y_all.mean()),
            "mean_test_positives": float(np.mean(pos_counts)),
            "same_month_other_customer_outcomes_used_main": True,
            "jan2020_access_overlap_flag": (step == 0),
        })
    leak_df = pd.DataFrame(leak_rows)
    leak_df.to_csv(OUT_DIR / "01b_leakage_audit_13m.csv", index=False)

    configs = [
        ("internal", "A_BCE_G0", "TP_BCE_G0"),
        ("internal", "A_Focal_G0", "TP_F20_G0"),
        ("internal", "A_Focal_G1", "TP_F20_G1_int"),
        ("internal", "A_Focal_G2", "TP_F20_G2"),
        ("internal", "HistoryMean", "HistMean"),
        ("internal", "LASSO_two_part", "Lasso"),
        ("factorial", "BCE_V0_iso", "TP_BCEi_G1"),
        ("factorial", "G20_V0_none", "TP_F20_G1"),
        ("factorial", "G20_V0_iso", "TP_F20i_G1"),
        ("factorial", "G20_V3_none", "TP_F20_Flg"),
        ("factorial", "G05_V0_iso", "TP_F05i_G1"),
        ("factorial", "G05_V2_iso", "TP_F05i_Enr"),
    ]
    cell_rows = []
    for src, cid, label in configs:
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = load_saved_parquet(src, cid, seed, step)
            m = eval_score_metrics(
                pq["eda_pred"].to_numpy(float),
                pq["p_hat"].to_numpy(float),
                pq["y_binary"].to_numpy(int),
                pq["y_amount"].to_numpy(float),
                pq["type"].astype(str).to_numpy(),
                pq["orig_idx"].to_numpy(int),
            )
            cell_rows.append({"label": label, "config_id": cid, "seed": seed, "step": step, **m})
    cdf = pd.DataFrame(cell_rows)

    summary_rows = []
    for window_name, mask in [("all_13m_202001_202101", cdf["step"] >= 0), ("excl_jan_12m_202002_202101", cdf["step"] >= 1)]:
        g = cdf[mask].groupby("label", as_index=False).mean(numeric_only=True)
        g.insert(0, "window", window_name)
        summary_rows.append(g)
    jan_df = pd.concat(summary_rows, ignore_index=True)
    jan_df.to_csv(OUT_DIR / "01_leakage_and_jan_exclusion.csv", index=False)
    return {"leakage_months_verified": len(leak_df), "all_split_hashes_verified": True}


# ---------------------------------------------------------------------------
# Stage 2: Rare-Event AP & Table A8 F20_G0 Validation-Selected F1
# ---------------------------------------------------------------------------
def run_stage_2(df: pd.DataFrame, types: pd.Series, split_map: dict) -> dict:
    log("Stage 2: Rare-event AP & Table A8 F20_G0 validation-selected F1")
    configs = [
        ("internal", "A_BCE_G0", "TP_BCE_G0"),
        ("internal", "A_Focal_G0", "TP_F20_G0"),
        ("internal", "A_Focal_G1", "TP_F20_G1_int"),
        ("internal", "A_Focal_G2", "TP_F20_G2"),
        ("internal", "HistoryMean", "HistMean"),
        ("internal", "LASSO_two_part", "Lasso"),
        ("factorial", "BCE_V0_none", "TP_BCE_G1"),
        ("factorial", "BCE_V0_iso", "TP_BCEi_G1"),
        ("factorial", "G20_V0_none", "TP_F20_G1"),
        ("factorial", "G20_V0_iso", "TP_F20i_G1"),
        ("factorial", "G05_V0_none", "TP_F05_G1"),
        ("factorial", "G05_V0_iso", "TP_F05i_G1"),
        ("factorial", "G20_V3_none", "TP_F20_Flg"),
        ("factorial", "G20_V1_none", "TP_F20_Drv"),
        ("factorial", "G05_V2_iso", "TP_F05i_Enr"),
    ]
    rows = []
    for src, cid, label in configs:
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = load_saved_parquet(src, cid, seed, step)
            yb = pq["y_binary"].to_numpy(int)
            ph = pq["p_hat"].to_numpy(float)
            tp = pq["type"].astype(str).to_numpy()
            rec = {
                "label": label,
                "config_id": cid,
                "seed": seed,
                "step": step,
                "overall_prevalence": float(yb.mean()),
                "overall_auc": float(roc_auc_score(yb, ph)),
                "overall_ap": float(average_precision_score(yb, ph)),
            }
            for g in TYPE_ORDER:
                m = tp == g
                rec[f"{g}_prevalence"] = float(yb[m].mean()) if m.sum() else np.nan
                rec[f"{g}_ap"] = float(average_precision_score(yb[m], ph[m])) if yb[m].sum() > 0 else np.nan
            rows.append(rec)
    ap_df = pd.DataFrame(rows).groupby(["label", "config_id"], as_index=False).mean(numeric_only=True)
    ap_df.to_csv(OUT_DIR / "02_rare_event_ap_and_f1.csv", index=False)

    # Compute A_Focal_G0 validation-selected F1 under the exact run_single_config nested rng_main/rng_val protocol
    from models import predict_arch_a
    f1_rows = []
    for seed in SEEDS:
        rng_main = np.random.RandomState(seed)
        rng_val = np.random.RandomState(seed + 1)
        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(seed, step)]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_tr_bin = y_bin[train_idx]
            y_te_bin = y_bin[test_idx]
            y_tr_amt = y_amt[train_idx]
            types_tr = types.iloc[train_idx].to_numpy()
            types_te = types.iloc[test_idx].to_numpy()

            p_te, _ = predict_arch_a(
                X_tr, y_tr_bin, y_tr_amt, X_te, types_tr,
                use_focal=True, group_level=0, seed=seed, rng=rng_main,
                severity_head="log_huber", history_X_te=X_te,
            )
            inner_idx, val_idx = rolling_split(len(y_tr_bin), rng_val, train_ratio=0.8, stratify_labels=y_tr_bin)
            p_val, _ = predict_arch_a(
                X_tr[inner_idx], y_tr_bin[inner_idx], y_tr_amt[inner_idx], X_tr[val_idx],
                types_tr[inner_idx], use_focal=True, group_level=0, seed=seed, rng=rng_val,
                severity_head="log_huber", history_X_te=X_tr[val_idx],
            )

            g_thr = find_optimal_threshold_global(y_tr_bin[val_idx], p_val)
            pt_thr = find_optimal_threshold_per_type(y_tr_bin[val_idx], p_val, types_tr[val_idx])
            mg = evaluate_global_threshold_metrics(y_te_bin, p_te, types_te, g_thr)
            mp = evaluate_per_type_threshold_metrics(y_te_bin, p_te, types_te, pt_thr)
            f1_rows.append({
                "config": "TP_F20_G0",
                "seed": seed,
                "step": step,
                "auc_check": float(roc_auc_score(y_te_bin, p_te)),
                "overall_f1_globalval": mg["overall_f1_globalval"],
                "overall_f1_pertype": mp["overall_f1_thresh"],
                "A_f1_globalval": mg["A_f1_globalval"],
                "A_f1_pertype": mp["A_f1_thresh"],
            })
    f1_summary = pd.DataFrame(f1_rows).groupby("config", as_index=False).mean(numeric_only=True)
    f1_summary.to_csv(OUT_DIR / "02b_table_a8_f1.csv", index=False)
    return {
        "F20_G0_val_f1": f1_summary.to_dict(orient="records")[0],
        "ap_HistMean": float(ap_df.loc[ap_df.label == "HistMean", "overall_ap"].iloc[0]),
        "ap_TP_F20_G2": float(ap_df.loc[ap_df.label == "TP_F20_G2", "overall_ap"].iloc[0]),
    }


# ---------------------------------------------------------------------------
# Stage 3: Disaggregated Monetary Calibration & Conditional-Mean Severity Alternatives
# ---------------------------------------------------------------------------
def smear_log1p(pred_log, smear_factor):
    """Apply the factor on the 1 + Y scale, then remove the unit offset."""
    return np.maximum(np.exp(pred_log) * smear_factor - 1.0, 0.0)


def run_stage_3(df: pd.DataFrame, types: pd.Series, split_map: dict) -> dict:
    log("Stage 3: Disaggregated monetary calibration & conditional-mean severity alternatives")
    # 3A: Disaggregated monetary diagnostics for TP_F20i_G1, TP_BCEi_G1, TP_F05i_G1, HistMean
    strata_rows = []
    for src, cid, label in [
        ("factorial", "G20_V0_iso", "TP_F20i_G1"),
        ("factorial", "BCE_V0_iso", "TP_BCEi_G1"),
        ("factorial", "G05_V0_iso", "TP_F05i_G1"),
        ("internal", "HistoryMean", "HistMean"),
    ]:
        frames = []
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = load_saved_parquet(src, cid, seed, step)
            pq = pq[["orig_idx", "eda_pred", "y_binary", "y_amount", "type", "step", "seed", "month"]].copy()
            # Deterministic rank-based decile (1=lowest, 10=highest)
            ranks = pq["eda_pred"].rank(method="first")
            pq["decile"] = pd.qcut(ranks, 10, labels=[f"D{i}" for i in range(1, 11)]).astype(str)
            frames.append(pq)
        full = pd.concat(frames, ignore_index=True)

        for axis_name, col in [("month", "month"), ("type", "type"), ("decile", "decile")]:
            for val, sub in full.groupby(col):
                # Cell-level ratios across (seed, step)
                cell_ratios = []
                for (_, _), csub in sub.groupby(["seed", "step"]):
                    sy = float(csub["y_amount"].sum())
                    ss = float(csub["eda_pred"].sum())
                    if sy > 0:
                        cell_ratios.append(ss / sy)
                sum_pred = float(sub["eda_pred"].sum())
                sum_obs = float(sub["y_amount"].sum())
                err = sub["eda_pred"].to_numpy(float) - sub["y_amount"].to_numpy(float)
                strata_rows.append({
                    "model": label,
                    "axis": axis_name,
                    "stratum": str(val),
                    "n_obs": int(len(sub)),
                    "n_pos": int(sub["y_binary"].sum()),
                    "sum_pred_krw": sum_pred,
                    "sum_obs_krw": sum_obs,
                    "pooled_ratio": (sum_pred / sum_obs) if sum_obs > 0 else np.nan,
                    "mean_cell_ratio": float(np.mean(cell_ratios)) if cell_ratios else np.nan,
                    "mean_signed_bias_krw": float(np.mean(err)),
                    "mae_krw": float(np.mean(np.abs(err))),
                    "queue_100k_frac": float((sub["eda_pred"] >= 100_000.0).mean()),
                    "queue_65320_frac": float((sub["eda_pred"] >= 65_320.0).mean()),
                })
    pd.DataFrame(strata_rows).to_csv(OUT_DIR / "03_monetary_calibration_disaggregated.csv", index=False)

    # 3B: Conditional-mean severity alternatives ("완벽 방어선") on shared 39 splits
    # Hold TP_F20i_G1 occurrence probability p_hat fixed so severity-head effects are strictly isolated!
    alt_cells = []
    # Preload G20_V0_iso parquets to compute strictly lagged out-of-sample a_t = sum(y_{t-1})/sum(s_{t-1})
    iso_cache: dict[tuple[int, int], pd.DataFrame] = {}
    for seed, step in itertools.product(SEEDS, STEPS):
        iso_cache[(seed, step)] = load_saved_parquet("factorial", "G20_V0_iso", seed, step)

    for seed in SEEDS:
        log(f"  Stage 3B severity alternatives seed={seed}")
        cum_y_prev = 0.0
        cum_s_prev = 0.0
        prev_y = 0.0
        prev_s = 0.0
        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(seed, step)]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_tr_bin = y_bin[train_idx]
            y_te_bin = y_bin[test_idx]
            y_tr_amt = y_amt[train_idx]
            y_te_amt = y_amt[test_idx]
            types_tr = types.iloc[train_idx].to_numpy()
            types_te = types.iloc[test_idx].to_numpy()

            pq_iso = iso_cache[(seed, step)].set_index("orig_idx").loc[test_idx]
            p_iso = pq_iso["p_hat"].to_numpy(float)
            s_base = pq_iso["eda_pred"].to_numpy(float)
            assert np.allclose(pq_iso["y_amount"].to_numpy(float), y_te_amt)

            # 1) Baseline TP_F20i_G1 (log1p-Huber)
            alt_cells.append({
                "model": "TP_F20i_G1_LogHuber", "seed": seed, "step": step,
                **eval_score_metrics(s_base, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
            })

            # 2) Lagged 1-month ratio scaling (a_t from step-1 held-out predictions)
            if step >= 1 and prev_s > 0:
                a_lag1 = prev_y / prev_s
                a_exp = cum_y_prev / cum_s_prev
                alt_cells.append({
                    "model": "TP_F20i_G1_Lag1Scale", "seed": seed, "step": step,
                    "scale_factor": a_lag1,
                    **eval_score_metrics(s_base * a_lag1, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
                })
                alt_cells.append({
                    "model": "TP_F20i_G1_ExpScale", "seed": seed, "step": step,
                    "scale_factor": a_exp,
                    **eval_score_metrics(s_base * a_exp, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
                })

            # Update past totals AFTER scoring step
            prev_y = float(y_te_amt.sum())
            prev_s = float(s_base.sum())
            cum_y_prev += prev_y
            cum_s_prev += prev_s

            # 3) Two-part direct conditional-mean Tweedie severity head (unweighted & G1-weighted)
            pos_mask = y_tr_bin > 0
            sw_g1 = compute_group_weights(types_tr, y_tr_bin)
            sev_tw_unw = train_lgbm_amount_custom(
                X_tr[pos_mask], y_tr_amt[pos_mask], None, seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )
            mu_tw_unw = predict_lgbm_amount_model(sev_tw_unw, X_te)
            alt_cells.append({
                "model": "TP_F20i_G1_TweedieSev_Unw", "seed": seed, "step": step,
                **eval_score_metrics(p_iso * mu_tw_unw, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
            })

            sev_tw_g1w = train_lgbm_amount_custom(
                X_tr[pos_mask], y_tr_amt[pos_mask], sw_g1[pos_mask], seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )
            mu_tw_g1w = predict_lgbm_amount_model(sev_tw_g1w, X_te)
            alt_cells.append({
                "model": "TP_F20i_G1_TweedieSev_G1W", "seed": seed, "step": step,
                **eval_score_metrics(p_iso * mu_tw_g1w, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
            })

            # 4) Two-part log1p-L2 + out-of-sample Duan smearing (fit on 80% pos, smearing on 20% pos inner-val)
            inner_rng = np.random.RandomState(seed * 1000 + step)
            fit_idx, val_idx = rolling_split(len(y_tr_bin), inner_rng, train_ratio=0.8, stratify_labels=y_tr_bin)
            pos_fit = fit_idx[y_tr_bin[fit_idx] > 0]
            pos_val = val_idx[y_tr_bin[val_idx] > 0]
            sev_l2 = train_lgbm_amount_custom(
                X_tr[pos_fit], y_tr_amt[pos_fit], None, seed=seed,
                objective="l2", target_transform="log1p",
            )
            pred_log_val = np.clip(sev_l2["model"].predict(X_tr[pos_val]), 0.0, sev_l2["log_upper"])
            resid_val = np.log1p(y_tr_amt[pos_val]) - pred_log_val
            smear_factor = float(np.mean(np.exp(np.clip(resid_val, -10.0, 10.0))))
            pred_log_te = np.clip(sev_l2["model"].predict(X_te), 0.0, sev_l2["log_upper"])
            mu_l2_smear = smear_log1p(pred_log_te, smear_factor)
            alt_cells.append({
                "model": "TP_F20i_G1_L2Smear_Unw", "seed": seed, "step": step,
                "scale_factor": smear_factor,
                **eval_score_metrics(p_iso * mu_l2_smear, p_iso, y_te_bin, y_te_amt, types_te, test_idx),
            })

            # 5) One-stage direct Tweedie (G0 unweighted)
            os_tw = train_lgbm_amount_custom(
                X_tr, y_tr_amt, None, seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )
            s_os_tw = predict_lgbm_amount_model(os_tw, X_te)
            alt_cells.append({
                "model": "OS_Tweedie_G0", "seed": seed, "step": step,
                **eval_score_metrics(s_os_tw, None, y_te_bin, y_te_amt, types_te, test_idx),
            })

            # 6) HistMean comparator on identical split
            pq_hm = load_saved_parquet("internal", "HistoryMean", seed, step).set_index("orig_idx").loc[test_idx]
            alt_cells.append({
                "model": "HistMean", "seed": seed, "step": step,
                **eval_score_metrics(
                    pq_hm["eda_pred"].to_numpy(float), pq_hm["p_hat"].to_numpy(float),
                    y_te_bin, y_te_amt, types_te, test_idx,
                ),
            })

    alt_df = pd.DataFrame(alt_cells)
    alt_df.to_csv(OUT_DIR / "03b_severity_alternatives_detail.csv", index=False)
    sum_all = alt_df.groupby("model", as_index=False).mean(numeric_only=True)
    sum_all.insert(0, "window", "all_available_months")
    sum_12 = alt_df[alt_df["step"] >= 1].groupby("model", as_index=False).mean(numeric_only=True)
    sum_12.insert(0, "window", "common_12m_202002_202101")
    out_alt = pd.concat([sum_all, sum_12], ignore_index=True)
    out_alt.to_csv(OUT_DIR / "03b_severity_alternatives.csv", index=False)
    return {
        "common_12m_models": out_alt[out_alt.window == "common_12m_202002_202101"][
            ["model", "amount_ratio", "mean_bias", "mae", "a_mae", "queue_100k_frac", "cap5_share", "a_miss10_krw"]
        ].to_dict(orient="records")
    }


# ---------------------------------------------------------------------------
# Stage 4: Subperiod Drift (First 6 Months vs Last 7 Months)
# ---------------------------------------------------------------------------
def run_stage_4(df: pd.DataFrame) -> dict:
    log("Stage 4: Subperiod drift (202001-202006 vs 202007-202101)")
    # Panel-level descriptive stats
    panel_rows = []
    for period_name, steps_sub in [("early_6m_202001_202006", list(range(0, 6))), ("late_7m_202007_202101", list(range(6, 13)))]:
        prevs, pos_means, tot_amts = [], [], []
        for s in steps_sub:
            y = build_regression_target(df, INITIAL_WINDOW + s)
            prevs.append(float((y > 0).mean()))
            pos_means.append(float(y[y > 0].mean()))
            tot_amts.append(float(y.sum()))
        panel_rows.append({
            "period": period_name,
            "mean_prevalence": float(np.mean(prevs)),
            "mean_positive_balance_krw": float(np.mean(pos_means)),
            "mean_monthly_total_krw": float(np.mean(tot_amts)),
        })

    rows = []
    for src, cid, label in [
        ("internal", "A_BCE_G0", "TP_BCE_G0"),
        ("internal", "A_Focal_G0", "TP_F20_G0"),
        ("internal", "A_Focal_G2", "TP_F20_G2"),
        ("internal", "HistoryMean", "HistMean"),
        ("factorial", "G20_V0_none", "TP_F20_G1"),
        ("factorial", "G20_V0_iso", "TP_F20i_G1"),
    ]:
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = load_saved_parquet(src, cid, seed, step)
            period = "early_6m_202001_202006" if step <= 5 else "late_7m_202007_202101"
            m = eval_score_metrics(
                pq["eda_pred"].to_numpy(float),
                pq["p_hat"].to_numpy(float),
                pq["y_binary"].to_numpy(int),
                pq["y_amount"].to_numpy(float),
                pq["type"].astype(str).to_numpy(),
                pq["orig_idx"].to_numpy(int),
            )
            rows.append({"period": period, "model": label, "seed": seed, "step": step, **m})
    drift_df = pd.DataFrame(rows).groupby(["period", "model"], as_index=False).mean(numeric_only=True)
    drift_df.to_csv(OUT_DIR / "04_subperiod_drift_6v7.csv", index=False)
    pd.DataFrame(panel_rows).to_csv(OUT_DIR / "04b_subperiod_panel_stats.csv", index=False)
    return {"panel_subperiods": panel_rows}


# ---------------------------------------------------------------------------
# Stage 5: 3-Way Customer-Disjoint Split (60% Fit / 10% ES / 10% Cal) on Main 13m Design
# ---------------------------------------------------------------------------
def run_stage_5(df: pd.DataFrame, types: pd.Series, split_map: dict) -> dict:
    log("Stage 5: 3-way disjoint ES/calibration check (60/10/10 vs 64/16 shared)")
    rows = []
    specs = [
        ("TP_BCE_G1", False, 2.0),
        ("TP_F20_G1", True, 2.0),
        ("TP_F05_G1", True, 0.5),
    ]
    for seed in SEEDS:
        log(f"  Stage 5 seed={seed}")
        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(seed, step)]
            X_df = build_raw_features(df, t_target)
            X_tr = _as_float32(X_df.iloc[train_idx])
            X_te = _as_float32(X_df.iloc[test_idx])
            y_tr_bin = y_bin[train_idx]
            y_te_bin = y_bin[test_idx]
            y_tr_amt = y_amt[train_idx]
            y_te_amt = y_amt[test_idx]
            types_tr = types.iloc[train_idx].to_numpy()
            types_te = types.iloc[test_idx].to_numpy()
            sw = compute_group_weights(types_tr, y_tr_bin)

            # Shared 64/16 split (exact factorial inner split)
            rng_sh = np.random.RandomState(seed * 1000 + step)
            fit_sh, val_sh = rolling_split(len(y_tr_bin), rng_sh, train_ratio=0.8, stratify_labels=y_tr_bin)

            # Disjoint 3-way split inside 80% outer train: 75% fit (=60% total), 12.5% ES (=10% total), 12.5% cal (=10% total)
            rng_3w = np.random.RandomState(seed * 2000 + step)
            fit_3w, hold_3w = rolling_split(len(y_tr_bin), rng_3w, train_ratio=0.75, stratify_labels=y_tr_bin)
            es_rel, cal_rel = rolling_split(len(hold_3w), rng_3w, train_ratio=0.50, stratify_labels=y_tr_bin[hold_3w])
            es_3w = hold_3w[es_rel]
            cal_3w = hold_3w[cal_rel]
            assert len(np.intersect1d(fit_3w, es_3w)) == 0
            assert len(np.intersect1d(fit_3w, cal_3w)) == 0
            assert len(np.intersect1d(es_3w, cal_3w)) == 0

            # Severity head shared on positive outer train (same as factorial)
            pos_mask = y_tr_bin > 0
            sev = train_lgbm_amount_custom(
                X_tr[pos_mask], y_tr_amt[pos_mask], sw[pos_mask], seed=seed,
                objective="huber", target_transform="log1p",
            )
            mu_te = predict_lgbm_amount_model(sev, X_te)

            for label, use_focal, gamma in specs:
                # Shared ES+Cal
                b_sh = train_lgbm_classifier_custom(
                    X_tr[fit_sh], y_tr_bin[fit_sh], sw[fit_sh],
                    X_tr[val_sh], y_tr_bin[val_sh],
                    use_focal=use_focal, seed=seed, focal_gamma=gamma,
                )
                z_val_sh = _raw_margin_from_booster(b_sh, X_tr[val_sh], use_focal)
                z_te_sh = _raw_margin_from_booster(b_sh, X_te, use_focal)
                cal_sh = fit_probability_calibrators(z_val_sh, y_tr_bin[val_sh])
                p_sh_iso = apply_probability_calibration(z_te_sh, "iso", cal_sh)
                rows.append({
                    "model": label, "protocol": "shared_64_16", "seed": seed, "step": step,
                    "n_fit": len(fit_sh), "n_es": len(val_sh), "n_cal": len(val_sh),
                    **eval_score_metrics(p_sh_iso * mu_te, p_sh_iso, y_te_bin, y_te_amt, types_te, test_idx),
                })

                # Disjoint 60/10/10
                b_3w = train_lgbm_classifier_custom(
                    X_tr[fit_3w], y_tr_bin[fit_3w], sw[fit_3w],
                    X_tr[es_3w], y_tr_bin[es_3w],
                    use_focal=use_focal, seed=seed, focal_gamma=gamma,
                )
                z_cal_3w = _raw_margin_from_booster(b_3w, X_tr[cal_3w], use_focal)
                z_te_3w = _raw_margin_from_booster(b_3w, X_te, use_focal)
                cal_3w_map = fit_probability_calibrators(z_cal_3w, y_tr_bin[cal_3w])
                p_3w_iso = apply_probability_calibration(z_te_3w, "iso", cal_3w_map)
                rows.append({
                    "model": label, "protocol": "disjoint_60_10_10", "seed": seed, "step": step,
                    "n_fit": len(fit_3w), "n_es": len(es_3w), "n_cal": len(cal_3w),
                    **eval_score_metrics(p_3w_iso * mu_te, p_3w_iso, y_te_bin, y_te_amt, types_te, test_idx),
                })

    res_df = pd.DataFrame(rows).groupby(["model", "protocol"], as_index=False).mean(numeric_only=True)
    res_df.to_csv(OUT_DIR / "05_disjoint_es_cal_3way.csv", index=False)
    return {"disjoint_summary": res_df[["model", "protocol", "ece_width", "ece_mass", "mae", "a_mae", "queue_100k_frac", "cap5_share", "a_miss10_krw"]].to_dict(orient="records")}


# ---------------------------------------------------------------------------
# Stage 6: Unified Chronological Expanding-Window Validation (Fixed 12m Lags, Out-of-Time Cal)
# ---------------------------------------------------------------------------
def build_trailing_12m_lags(monthly: np.ndarray, t_target: int) -> np.ndarray:
    return monthly[:, t_target - 12: t_target].astype(np.float32, copy=False)


def run_stage_6(df: pd.DataFrame, types: pd.Series) -> dict:
    log("Stage 6: Chronological expanding-window validation (202007-202101, 3 seeds, fixed 12m lags)")
    monthly = df[MONTH_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    types_arr = types.to_numpy()
    n_cust = len(df)
    all_idx = np.arange(n_cust, dtype=int)

    # Precompute trailing-12m lag matrices and targets for steps 0..12
    X_lag_by_step = {s: build_trailing_12m_lags(monthly, INITIAL_WINDOW + s) for s in STEPS}
    y_bin_by_step = {s: (monthly[:, INITIAL_WINDOW + s] > 0).astype(int) for s in STEPS}
    y_amt_by_step = {s: monthly[:, INITIAL_WINDOW + s].astype(float) for s in STEPS}

    eval_steps = list(range(6, 13))  # 202007..202101
    rows = []

    for seed in SEEDS:
        log(f"  Stage 6 chronological seed={seed}")
        for test_step in eval_steps:
            test_month = MONTH_COLS[INITIAL_WINDOW + test_step]
            cal_step = test_step - 1
            train_steps = list(range(0, test_step - 1))  # 202001 .. t-2 (5 to 11 months)

            # Customer-level 80/20 split for fit vs early-stopping on train_steps
            cust_rng = np.random.RandomState(seed * 100 + test_step)
            perm = cust_rng.permutation(n_cust)
            n_fit_c = int(0.8 * n_cust)
            fit_cust = np.sort(perm[:n_fit_c])
            es_cust = np.sort(perm[n_fit_c:])

            # Stack train_steps for fit_cust and es_cust
            X_fit = np.vstack([X_lag_by_step[s][fit_cust] for s in train_steps])
            y_fit_bin = np.concatenate([y_bin_by_step[s][fit_cust] for s in train_steps])
            y_fit_amt = np.concatenate([y_amt_by_step[s][fit_cust] for s in train_steps])
            t_fit = np.concatenate([types_arr[fit_cust] for _ in train_steps])

            X_es = np.vstack([X_lag_by_step[s][es_cust] for s in train_steps])
            y_es_bin = np.concatenate([y_bin_by_step[s][es_cust] for s in train_steps])

            # All past training positives (fit + es, strictly <= t-2) for severity head
            X_past_all = np.vstack([X_lag_by_step[s] for s in train_steps])
            y_past_bin = np.concatenate([y_bin_by_step[s] for s in train_steps])
            y_past_amt = np.concatenate([y_amt_by_step[s] for s in train_steps])
            t_past_all = np.concatenate([types_arr for _ in train_steps])

            # Out-of-time calibration month (step = t-1), split 50/50 stratified into cal_prob & cal_amt
            X_cal = X_lag_by_step[cal_step]
            y_cal_bin = y_bin_by_step[cal_step]
            y_cal_amt = y_amt_by_step[cal_step]
            cal_rng = np.random.RandomState(seed * 300 + test_step)
            cal_prob_idx, cal_amt_idx = rolling_split(n_cust, cal_rng, train_ratio=0.50, stratify_labels=y_cal_bin)

            # Evaluation month t (full panel)
            X_te = X_lag_by_step[test_step]
            y_te_bin = y_bin_by_step[test_step]
            y_te_amt = y_amt_by_step[test_step]

            # HistMean (expanding all past months, exact paper definition)
            if seed == SEEDS[0]:  # deterministic across seeds, record for all seeds for easy pairing
                pass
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

            # Severity heads (strictly <= t-2 positives)
            pos_past = y_past_bin > 0
            sw_past_g1 = compute_group_weights(t_past_all, y_past_bin)
            sev_g0_lh = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], None, seed=seed,
                objective="huber", target_transform="log1p",
            )
            sev_g1_lh = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past], seed=seed,
                objective="huber", target_transform="log1p",
            )
            sev_g1_tw = train_lgbm_amount_custom(
                X_past_all[pos_past], y_past_amt[pos_past], None, seed=seed,
                objective="tweedie", target_transform="identity", tweedie_variance_power=1.5,
            )

            mu_cal_g0 = predict_lgbm_amount_model(sev_g0_lh, X_cal)
            mu_te_g0 = predict_lgbm_amount_model(sev_g0_lh, X_te)
            mu_cal_g1 = predict_lgbm_amount_model(sev_g1_lh, X_cal)
            mu_te_g1 = predict_lgbm_amount_model(sev_g1_lh, X_te)
            mu_te_tw = predict_lgbm_amount_model(sev_g1_tw, X_te)

            # G2 features (+type)
            X_fit_g2 = add_type_feature(X_fit, t_fit)
            X_es_g2 = add_type_feature(X_es, np.concatenate([types_arr[es_cust] for _ in train_steps]))
            X_past_g2 = add_type_feature(X_past_all, t_past_all)
            X_cal_g2 = add_type_feature(X_cal, types_arr)
            X_te_g2 = add_type_feature(X_te, types_arr)
            sev_g2_lh = train_lgbm_amount_custom(
                X_past_g2[pos_past], y_past_amt[pos_past], sw_past_g1[pos_past], seed=seed,
                objective="huber", target_transform="log1p",
            )
            mu_cal_g2 = predict_lgbm_amount_model(sev_g2_lh, X_cal_g2)
            mu_te_g2 = predict_lgbm_amount_model(sev_g2_lh, X_te_g2)

            # Two-part classifiers
            tp_specs = [
                ("TP_BCE_G0", False, 0, False, X_fit, X_es, X_cal, X_te, mu_cal_g0, mu_te_g0),
                ("TP_F20_G0", True, 0, False, X_fit, X_es, X_cal, X_te, mu_cal_g0, mu_te_g0),
                ("TP_F20_G1", True, 1, False, X_fit, X_es, X_cal, X_te, mu_cal_g1, mu_te_g1),
                ("TP_F20_G2", True, 2, True, X_fit_g2, X_es_g2, X_cal_g2, X_te_g2, mu_cal_g2, mu_te_g2),
            ]
            for name, use_focal, glvl, _, xf, xe, xc, xt, muc, mut in tp_specs:
                sw_f = get_sample_weights(glvl, t_fit, y_fit_bin)
                b = train_lgbm_classifier_custom(
                    xf, y_fit_bin, sw_f, xe, y_es_bin,
                    use_focal=use_focal, seed=seed, focal_gamma=2.0,
                )
                z_cal = _raw_margin_from_booster(b, xc, use_focal)
                z_te = _raw_margin_from_booster(b, xt, use_focal)
                p_uncal = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)

                # Uncalibrated
                rows.append({
                    "model": name, "calibration": "none", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin.sum()), "n_iso_levels": np.nan, "scale_factor": 1.0,
                    **eval_score_metrics(p_uncal * mut, p_uncal, y_te_bin, y_te_amt, types_arr, all_idx),
                })

                # Lagged Isotonic (fit strictly on cal_prob_idx of t-1)
                cals = fit_probability_calibrators(z_cal[cal_prob_idx], y_cal_bin[cal_prob_idx])
                p_iso = apply_probability_calibration(z_te, "iso", cals)
                n_iso_levels = int(len(np.unique(p_iso)))
                rows.append({
                    "model": name, "calibration": "lag_iso", "train_start": "202001",
                    "seed": seed, "step": test_step, "month": test_month,
                    "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()), "n_iso_levels": n_iso_levels, "scale_factor": 1.0,
                    **eval_score_metrics(p_iso * mut, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                })

                # Extra monetary variants on TP_F20_G1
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
                    # 2-stage conditional-mean Tweedie severity + lag_iso
                    rows.append({
                        "model": "TP_F20_G1_TweedieSev", "calibration": "lag_iso", "train_start": "202001",
                        "seed": seed, "step": test_step, "month": test_month,
                        "n_pos_cal": int(y_cal_bin[cal_prob_idx].sum()), "n_iso_levels": n_iso_levels, "scale_factor": 1.0,
                        **eval_score_metrics(p_iso * mu_te_tw, p_iso, y_te_bin, y_te_amt, types_arr, all_idx),
                    })

            # One-stage direct Tweedie (fit on all past rows <= t-2, unweighted)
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

            # Jan-2020 excluded chronological sensitivity (train_steps = 1..t-2) for TP_F20_G1 & TP_BCE_G0
            train_steps_nojan = list(range(1, test_step - 1))
            X_fit_nj = np.vstack([X_lag_by_step[s][fit_cust] for s in train_steps_nojan])
            y_fit_nj = np.concatenate([y_bin_by_step[s][fit_cust] for s in train_steps_nojan])
            t_fit_nj = np.concatenate([types_arr[fit_cust] for _ in train_steps_nojan])
            X_es_nj = np.vstack([X_lag_by_step[s][es_cust] for s in train_steps_nojan])
            y_es_nj = np.concatenate([y_bin_by_step[s][es_cust] for s in train_steps_nojan])
            X_past_nj = np.vstack([X_lag_by_step[s] for s in train_steps_nojan])
            y_pbin_nj = np.concatenate([y_bin_by_step[s] for s in train_steps_nojan])
            y_pamt_nj = np.concatenate([y_amt_by_step[s] for s in train_steps_nojan])
            t_past_nj = np.concatenate([types_arr for _ in train_steps_nojan])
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
    detail_df.to_csv(OUT_DIR / "06b_chronological_monthly.csv", index=False)
    sum_df = detail_df.groupby(["model", "calibration", "train_start"], as_index=False).mean(numeric_only=True)
    sum_df.to_csv(OUT_DIR / "06_chronological_rolling_validation.csv", index=False)
    return {
        "chronological_summary": sum_df[
            ["model", "calibration", "train_start", "auc", "ap", "ece_width", "amount_ratio", "mae", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw", "queue_100k_frac"]
        ].to_dict(orient="records")
    }


# ---------------------------------------------------------------------------
# Stage 7: Dependence Inference (MBB, Weighted Customer-Cluster Bootstrap, A2 Clustered SE, G0+Flags)
# ---------------------------------------------------------------------------
def moving_block_bootstrap_ci(deltas: np.ndarray, block_len: int, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    T = len(deltas)
    n_blocks = T - block_len + 1
    blocks = np.array([deltas[i:i + block_len] for i in range(n_blocks)])
    k_draw = int(np.ceil(T / block_len))
    starts = rng.integers(0, n_blocks, size=(n_boot, k_draw))
    sampled = blocks[starts].reshape(n_boot, -1)[:, :T]
    means = sampled.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def weighted_topk_stats(
    order: np.ndarray,
    y_sorted: np.ndarray,
    is_a_sorted: np.ndarray,
    orig_sorted: np.ndarray,
    weights_full: np.ndarray,
    frac: float,
) -> tuple[float, float]:
    w = weights_full[orig_sorted]
    W_tot = float(w.sum())
    if W_tot <= 0:
        return 0.0, 0.0
    K_w = float(np.ceil(frac * W_tot))
    cum_w = np.cumsum(w)
    # Full inclusion where cum_w <= K_w; boundary fractional inclusion at first index where cum_w > K_w
    idx_cut = int(np.searchsorted(cum_w, K_w, side="left"))
    cap = float(np.dot(w[:idx_cut], y_sorted[:idx_cut]))
    a_cap = float(np.dot(w[:idx_cut] * is_a_sorted[:idx_cut], y_sorted[:idx_cut]))
    if idx_cut < len(w):
        prev_cum = float(cum_w[idx_cut - 1]) if idx_cut > 0 else 0.0
        rem = K_w - prev_cum
        if rem > 0:
            cap += rem * float(y_sorted[idx_cut])
            if is_a_sorted[idx_cut]:
                a_cap += rem * float(y_sorted[idx_cut])
    a_tot = float(np.dot(w * is_a_sorted, y_sorted))
    return cap, a_tot - a_cap


def run_stage_7(df: pd.DataFrame, types: pd.Series, split_map: dict) -> dict:
    log("Stage 7: Temporal MBB, Weighted Customer-Cluster Bootstrap, A2 Clustered SE & Matched G0+Flags")
    contrasts = [
        ("TP_F20_G0_vs_TP_BCE_G0", ("internal", "A_Focal_G0"), ("internal", "A_BCE_G0")),
        ("TP_F20_G2_vs_TP_BCE_G0", ("internal", "A_Focal_G2"), ("internal", "A_BCE_G0")),
        ("HistMean_vs_TP_BCE_G0", ("internal", "HistoryMean"), ("internal", "A_BCE_G0")),
        ("HistMean_vs_TP_F20_G0", ("internal", "HistoryMean"), ("internal", "A_Focal_G0")),
        ("HistMean_vs_TP_F20_G2", ("internal", "HistoryMean"), ("internal", "A_Focal_G2")),
        ("TP_F20_Flg_vs_TP_F20_G1", ("factorial", "G20_V3_none"), ("factorial", "G20_V0_none")),
    ]

    # Pre-sort all needed model parquets once for ultra-fast vectorized MBB & cluster bootstrap
    needed_models = sorted({m for _, a, b in contrasts for m in (a, b)})
    sorted_cache: dict[tuple[str, str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    ones_w = np.ones(len(df), dtype=float)

    for src, cid in needed_models:
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = load_saved_parquet(src, cid, seed, step)
            sc = pq["eda_pred"].to_numpy(float)
            oi = pq["orig_idx"].to_numpy(int)
            y = np.maximum(pq["y_amount"].to_numpy(float), 0.0)
            is_a = (pq["type"].astype(str).to_numpy() == "A")
            order = np.lexsort((oi, -sc))
            sorted_cache[(src, cid, seed, step)] = (order, y[order], is_a[order], oi[order])
            # Assert exact identity between weighted_topk_stats(w=1) and monitoring_topk_indices
            if seed == SEEDS[0] and step == 0:
                for frac in K_FRACS:
                    c_w, am_w = weighted_topk_stats(order, y[order], is_a[order], oi[order], ones_w, frac)
                    top = monitoring_topk_indices(sc, oi, frac)
                    c_ref = float(y[top].sum())
                    am_ref = float(y[is_a].sum() - y[top][is_a[top]].sum())
                    assert abs(c_w - c_ref) < 1e-6 and abs(am_w - am_ref) < 1e-6, "Weighted topk identity mismatch!"

    # Compute exact 39-cell values & 13 monthly deltas
    rng_mbb = np.random.default_rng(20261224)
    # Draw B=500 Multinomial customer-cluster weights (vectorized speed + strong accuracy; check 1000 if fast)
    B_clust = 500
    rng_cl = np.random.default_rng(20261225)
    n_cust = len(df)
    log(f"  Running weighted customer-cluster bootstrap (B={B_clust}, N={n_cust})...")
    # Pre-sample Multinomial weights per bootstrap replicate on the fly to save RAM
    # For each replicate b, compute cell stats for all needed models once!
    clust_acc = {
        (name, frac, metric): np.zeros(B_clust, dtype=float)
        for name, _, _ in contrasts for frac in K_FRACS for metric in ("captured", "a_missed_red")
    }
    t0 = time.time()
    for b in range(B_clust):
        w_b = rng_cl.multinomial(n_cust, np.full(n_cust, 1.0 / n_cust)).astype(float)
        # Compute model x frac averages over 39 cells
        m_vals: dict[tuple[str, str, float], tuple[float, float]] = {}
        for src, cid in needed_models:
            for frac in K_FRACS:
                caps = 0.0
                amiss = 0.0
                for seed, step in itertools.product(SEEDS, STEPS):
                    order, ys, isa, ois = sorted_cache[(src, cid, seed, step)]
                    c, am = weighted_topk_stats(order, ys, isa, ois, w_b, frac)
                    caps += c
                    amiss += am
                m_vals[(src, cid, frac)] = (caps / 39.0, amiss / 39.0)
        for name, cand, anch in contrasts:
            for frac in K_FRACS:
                cc, cam = m_vals[(cand[0], cand[1], frac)]
                ac, aam = m_vals[(anch[0], anch[1], frac)]
                clust_acc[(name, frac, "captured")][b] = cc - ac
                clust_acc[(name, frac, "a_missed_red")][b] = aam - cam
        if (b + 1) % 100 == 0:
            log(f"    cluster bootstrap {b+1}/{B_clust} ({time.time() - t0:.1f}s)")

    inf_rows = []
    for name, cand, anch in contrasts:
        for frac in K_FRACS:
            # Exact monthly deltas (averaged across 3 seeds per month)
            m_cap = np.zeros(13, dtype=float)
            m_am = np.zeros(13, dtype=float)
            for step in STEPS:
                dc, dam = [], []
                for seed in SEEDS:
                    o1, y1, a1, i1 = sorted_cache[(cand[0], cand[1], seed, step)]
                    o0, y0, a0, i0 = sorted_cache[(anch[0], anch[1], seed, step)]
                    c1, am1 = weighted_topk_stats(o1, y1, a1, i1, ones_w, frac)
                    c0, am0 = weighted_topk_stats(o0, y0, a0, i0, ones_w, frac)
                    dc.append(c1 - c0)
                    dam.append(am0 - am1)
                m_cap[step] = float(np.mean(dc))
                m_am[step] = float(np.mean(dam))

            for metric, arr in [("captured", m_cap), ("a_missed_red", m_am)]:
                l2_lo, l2_hi = moving_block_bootstrap_ci(arr, 2, 5000, rng_mbb)
                l3_lo, l3_hi = moving_block_bootstrap_ci(arr, 3, 5000, rng_mbb)
                l4_lo, l4_hi = moving_block_bootstrap_ci(arr, 4, 5000, rng_mbb)
                lomo = [float(np.delete(arr, i).mean()) for i in range(13)]
                cl_vals = clust_acc[(name, frac, metric)]
                inf_rows.append({
                    "contrast": name,
                    "k_frac": frac,
                    "metric": metric,
                    "mean_delta_krw": float(arr.mean()),
                    "win_months_of_13": int((arr > 0).sum()),
                    "lomo_min_krw": float(min(lomo)),
                    "lomo_max_krw": float(max(lomo)),
                    "mbb_L2_lo_krw": l2_lo,
                    "mbb_L2_hi_krw": l2_hi,
                    "mbb_L3_lo_krw": l3_lo,
                    "mbb_L3_hi_krw": l3_hi,
                    "mbb_L4_lo_krw": l4_lo,
                    "mbb_L4_hi_krw": l4_hi,
                    "cust_cluster_lo_krw": float(np.percentile(cl_vals, 2.5)),
                    "cust_cluster_hi_krw": float(np.percentile(cl_vals, 97.5)),
                })
    inf_df = pd.DataFrame(inf_rows)
    inf_df.to_csv(OUT_DIR / "07_dependence_inference.csv", index=False)

    # 7B: Table A2 persistence regression with customer-clustered SEs vs HC0
    panel = build_type_a_persistence_panel(df).reset_index(drop=True)
    x_all = _design_matrix(panel)
    y_bin_p = panel["y_binary"].astype(float)
    y_log_p = panel["log_y_amount"].astype(float)
    groups_all = panel["orig_idx"].to_numpy()

    pos_panel = panel[panel["y_binary"] == 1].reset_index(drop=True)
    x_pos = _design_matrix(pos_panel)
    y_log_pos = pos_panel["log_y_amount"].astype(float)
    groups_pos = pos_panel["orig_idx"].to_numpy()

    a2_rows = []
    for cov_label, cov_type, kw in [
        ("HC0", "HC0", None),
        ("CustomerCluster", "cluster", {"groups": groups_all}),
    ]:
        glm = sm.GLM(y_bin_p, x_all, family=sm.families.Binomial()).fit(cov_type=cov_type, cov_kwds=kw)
        ols_all = sm.OLS(y_log_p, x_all).fit(cov_type=cov_type, cov_kwds=kw)
        kw_pos = {"groups": groups_pos} if cov_label == "CustomerCluster" else None
        ols_pos = sm.OLS(y_log_pos, x_pos).fit(cov_type=cov_type, cov_kwds=kw_pos)
        for mname, res, is_or in [
            ("occurrence_logit", glm, True),
            ("log_amount_ols_all_rows", ols_all, False),
            ("log_amount_ols_positive_rows", ols_pos, False),
        ]:
            coef = float(res.params["type_a"])
            se = float(res.bse["type_a"])
            pval = float(res.pvalues["type_a"])
            ci_lo = coef - 1.96 * se
            ci_hi = coef + 1.96 * se
            a2_rows.append({
                "model": mname,
                "cov_type": cov_label,
                "n_obs": int(res.nobs),
                "n_clusters": int(len(np.unique(groups_pos if mname.endswith("positive_rows") else groups_all))),
                "coef_type_a": coef,
                "se_type_a": se,
                "p_value": pval,
                "or_type_a": float(np.exp(coef)) if is_or else np.nan,
                "or_ci_lo": float(np.exp(ci_lo)) if is_or else np.nan,
                "or_ci_hi": float(np.exp(ci_hi)) if is_or else np.nan,
            })
    a2_df = pd.DataFrame(a2_rows)
    a2_df.to_csv(OUT_DIR / "07b_table_a2_clustered.csv", index=False)

    # 7C: Matched G0 internal-only vs G0 + external flags (no group weights, identical splits)
    flag_mat, _ = build_cb_flag_features(df)
    g0_rows = []
    for seed in SEEDS:
        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(seed, step)]
            X_raw = _as_float32(build_raw_features(df, t_target))
            X_flg = np.hstack([X_raw, flag_mat]).astype(np.float32, copy=False)
            y_tr_bin, y_te_bin = y_bin[train_idx], y_bin[test_idx]
            y_tr_amt, y_te_amt = y_amt[train_idx], y_amt[test_idx]
            types_tr, types_te = types.iloc[train_idx].to_numpy(), types.iloc[test_idx].to_numpy()

            sw0 = get_sample_weights(0, types_tr, y_tr_bin)
            rng_in = np.random.RandomState(seed * 1000 + step)
            fit_idx, val_idx = rolling_split(len(y_tr_bin), rng_in, train_ratio=0.8, stratify_labels=y_tr_bin)
            pos_mask = y_tr_bin > 0

            for variant, X_all in [("G0_InternalOnly", X_raw), ("G0_InternalPlusFlags", X_flg)]:
                X_tr, X_te = X_all[train_idx], X_all[test_idx]
                b = train_lgbm_classifier_custom(
                    X_tr[fit_idx], y_tr_bin[fit_idx], sw0[fit_idx],
                    X_tr[val_idx], y_tr_bin[val_idx],
                    use_focal=True, seed=seed, focal_gamma=2.0,
                )
                sev = train_lgbm_amount_custom(
                    X_tr[pos_mask], y_tr_amt[pos_mask], None, seed=seed,
                    objective="huber", target_transform="log1p",
                )
                z_val = _raw_margin_from_booster(b, X_tr[val_idx], True)
                z_te = _raw_margin_from_booster(b, X_te, True)
                cals = fit_probability_calibrators(z_val, y_tr_bin[val_idx])
                mu_te = predict_lgbm_amount_model(sev, X_te)
                for cal_m in ("none", "iso"):
                    p_te = apply_probability_calibration(z_te, cal_m, cals)
                    g0_rows.append({
                        "variant": variant, "calibration": cal_m, "seed": seed, "step": step,
                        **eval_score_metrics(p_te * mu_te, p_te, y_te_bin, y_te_amt, types_te, test_idx),
                    })
    g0_df = pd.DataFrame(g0_rows).groupby(["variant", "calibration"], as_index=False).mean(numeric_only=True)
    g0_df.to_csv(OUT_DIR / "07c_g0_external_matched.csv", index=False)
    return {
        "a2_clustered": a2_df.to_dict(orient="records"),
        "g0_matched": g0_df[["variant", "calibration", "auc", "ap", "cap5_share", "a_miss5_krw", "cap10_share", "a_miss10_krw"]].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# Stage 8: Hyperparameter Tree-Complexity Sensitivity (Depth 4/15, 5/31, 6/63)
# ---------------------------------------------------------------------------
def run_stage_8(df: pd.DataFrame, types: pd.Series, split_map: dict) -> dict:
    log("Stage 8: LightGBM tree-complexity sensitivity (depth 4/15, 5/31, 6/63)")
    grid = [(4, 15), (5, 31), (6, 63)]
    models_spec = [
        ("TP_BCE_G0", False, 0, False),
        ("TP_F20_G0", True, 0, False),
        ("TP_F20_G1", True, 1, False),
        ("TP_F20_G2", True, 2, True),
    ]
    rows = []
    for seed in SEEDS:
        log(f"  Stage 8 seed={seed}")
        for step in STEPS:
            t_target = INITIAL_WINDOW + step
            y_bin = build_target(df, t_target)
            y_amt = build_regression_target(df, t_target)
            train_idx, test_idx = split_map[(seed, step)]
            X_raw = _as_float32(build_raw_features(df, t_target))
            y_tr_bin, y_te_bin = y_bin[train_idx], y_bin[test_idx]
            y_tr_amt, y_te_amt = y_amt[train_idx], y_amt[test_idx]
            types_tr, types_te = types.iloc[train_idx].to_numpy(), types.iloc[test_idx].to_numpy()
            X_tr_raw, X_te_raw = X_raw[train_idx], X_raw[test_idx]
            X_tr_g2 = add_type_feature(X_tr_raw, types_tr)
            X_te_g2 = add_type_feature(X_te_raw, types_te)

            rng_in = np.random.RandomState(seed * 1000 + step)
            fit_idx, val_idx = rolling_split(len(y_tr_bin), rng_in, train_ratio=0.8, stratify_labels=y_tr_bin)
            pos_mask = y_tr_bin > 0

            for depth, leaves in grid:
                for mname, use_focal, glvl, add_t in models_spec:
                    X_tr = X_tr_g2 if add_t else X_tr_raw
                    X_te = X_te_g2 if add_t else X_te_raw
                    sw = get_sample_weights(glvl, types_tr, y_tr_bin)
                    b = train_lgbm_classifier_custom(
                        X_tr[fit_idx], y_tr_bin[fit_idx], sw[fit_idx],
                        X_tr[val_idx], y_tr_bin[val_idx],
                        use_focal=use_focal, seed=seed, focal_gamma=2.0,
                        max_depth=depth, num_leaves=leaves,
                    )
                    sw_reg = sw[pos_mask] if glvl > 0 else None
                    sev = train_lgbm_amount_custom(
                        X_tr[pos_mask], y_tr_amt[pos_mask], sw_reg, seed=seed,
                        objective="huber", target_transform="log1p",
                        max_depth=depth, num_leaves=leaves,
                    )
                    p_te = predict_lgbm_probability(b, X_te, use_focal)
                    mu_te = predict_lgbm_amount_model(sev, X_te)
                    rows.append({
                        "model": mname, "max_depth": depth, "num_leaves": leaves,
                        "seed": seed, "step": step,
                        **eval_score_metrics(p_te * mu_te, p_te, y_te_bin, y_te_amt, types_te, test_idx),
                    })
    hp_df = pd.DataFrame(rows).groupby(["model", "max_depth", "num_leaves"], as_index=False).mean(numeric_only=True)
    hp_df.to_csv(OUT_DIR / "08_hyperparam_depth_sensitivity.csv", index=False)
    return {
        "hp_summary": hp_df[["model", "max_depth", "num_leaves", "auc", "ap", "a_aw_auc", "mae", "cap5_share", "a_miss5_krw", "a_miss10_krw"]].to_dict(orient="records")
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="JTAER-4555309 Round 2 empirical audit and revision experiments.")
    parser.add_argument("--stage", default="all", help="all, or comma-separated stage numbers 1..8")
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stages = list(range(1, 9)) if args.stage == "all" else [int(x.strip()) for x in args.stage.split(",")]

    t_start = time.time()
    df = load_panel_data()
    types = classify_types(df)
    y_by_step = {s: build_target(df, INITIAL_WINDOW + s) for s in STEPS}
    split_map = build_shared_split_map(len(df), SEEDS, STEPS, y_by_step)

    master_path = OUT_DIR / "r2_master_summary.json"
    master = json.loads(master_path.read_text()) if master_path.exists() else {}

    if 1 in stages:
        master["stage_1"] = run_stage_1(df, split_map)
    if 2 in stages:
        master["stage_2"] = run_stage_2(df, types, split_map)
    if 3 in stages:
        master["stage_3"] = run_stage_3(df, types, split_map)
    if 4 in stages:
        master["stage_4"] = run_stage_4(df)
    if 5 in stages:
        master["stage_5"] = run_stage_5(df, types, split_map)
    if 6 in stages:
        master["stage_6"] = run_stage_6(df, types)
    if 7 in stages:
        master["stage_7"] = run_stage_7(df, types, split_map)
    if 8 in stages:
        master["stage_8"] = run_stage_8(df, types, split_map)

    master["elapsed_sec"] = round(time.time() - t_start, 2)
    def _clean_json(obj):
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        return obj
    master_path.write_text(json.dumps(_clean_json(master), indent=2, allow_nan=False) + "\n")
    log(f"Completed stages {stages} in {master['elapsed_sec']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
