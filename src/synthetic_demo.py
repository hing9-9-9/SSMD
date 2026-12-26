# Description: Self-contained synthetic-data reproducibility demo for the SSMD credit-monitoring audit framework.
# Input: None required (generates a deterministic synthetic panel with zero institutional data).
# Output: Summary CSVs demonstrating taxonomy, two-part scoring, isotonic calibration, lagged ratio scaling, and replacement-list audit.
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    EXTERNAL_COLS,
    INITIAL_WINDOW,
    MONTH_COLS,
    build_raw_features,
    classify_types,
    compute_group_weights,
    rolling_split,
)
from metrics import monitoring_topk_indices  # noqa: E402
from models import (  # noqa: E402
    _as_float32,
    _sigmoid,
    apply_probability_calibration,
    fit_probability_calibrators,
    get_sample_weights,
    predict_lgbm_amount_model,
    train_lgbm_amount_model,
    train_lgbm_classifier,
)


def generate_synthetic_panel(n_customers: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent_risk = rng.normal(0.0, 1.0, size=n_customers)
    ext_silent = rng.random(n_customers) < 0.72  # mimics externally silent internal delinquency

    data: dict[str, np.ndarray] = {
        "account_id": np.arange(1, n_customers + 1, dtype=int),
        "member_id": np.arange(100001, 100001 + n_customers, dtype=int),
        "age_band": rng.integers(2, 7, size=n_customers),
        "sex_code": rng.integers(0, 2, size=n_customers),
    }

    prev_pos = np.zeros(n_customers, dtype=float)
    for t_idx, m in enumerate(MONTH_COLS):
        # Zero-inflated persistent monthly delinquency balance (KRW)
        severity_scale = 1.0 if t_idx < 12 else 0.65
        logit_p = -3.7 + 1.1 * latent_risk + 2.2 * prev_pos
        prob = 1.0 / (1.0 + np.exp(-logit_p))
        is_pos = rng.random(n_customers) < prob
        amt = np.where(
            is_pos,
            np.round(np.exp(rng.normal(14.0, 0.9, size=n_customers)) * severity_scale, -2),
            0.0,
        )
        data[m] = amt
        prev_pos = is_pos.astype(float)

    # 7 synthetic static external adverse-signal flags observed through 201912
    has_hist = (np.column_stack([data[m] for m in MONTH_COLS[:12]]) > 0).any(axis=1)
    ext_base = (has_hist & ~ext_silent) | (~has_hist & (rng.random(n_customers) < 0.03))
    for i, col in enumerate(EXTERNAL_COLS, start=1):
        if i < 7:
            data[col] = (ext_base & (rng.random(n_customers) < 0.55)).astype(int)
        else:
            data[col] = np.where(ext_base, rng.integers(15, 120, size=n_customers), 0)
    # Ensure every flagged customer has at least one positive flag
    any_flag = np.column_stack([data[c] for c in EXTERNAL_COLS]).sum(axis=1) > 0
    fix_mask = ext_base & ~any_flag
    data[EXTERNAL_COLS[0]][fix_mask] = 1
    return pd.DataFrame(data)


def run_demo(out_dir: Path, n_customers: int = 2000, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_panel(n_customers=n_customers, seed=seed)
    types = classify_types(df)

    # 1. Taxonomy summary
    tax_rows = []
    eval_tot = df[MONTH_COLS[12:]].to_numpy(float).sum()
    for g in ("A", "B", "C", "D"):
        m = (types == g).to_numpy()
        g_amt = float(df.loc[m, MONTH_COLS[12:]].to_numpy(float).sum())
        tax_rows.append({
            "type": g,
            "customers": int(m.sum()),
            "customer_share": float(m.mean()),
            "eval_amount_krw": g_amt,
            "eval_amount_share": g_amt / eval_tot if eval_tot > 0 else np.nan,
        })
    pd.DataFrame(tax_rows).to_csv(out_dir / "synthetic_taxonomy.csv", index=False)

    # 2. Chronological demo on final target month (202101) trained on 202001..202011, calibrated on 202012
    monthly = df[MONTH_COLS].to_numpy(float)
    types_arr = types.to_numpy()
    orig_idx = np.arange(len(df), dtype=int)

    X_tr = np.vstack([monthly[:, s: s + 12] for s in range(0, 11)]).astype(np.float32)
    y_tr_bin = np.concatenate([(monthly[:, 12 + s] > 0).astype(int) for s in range(0, 11)])
    y_tr_amt = np.concatenate([monthly[:, 12 + s] for s in range(0, 11)])
    t_tr = np.concatenate([types_arr for _ in range(0, 11)])

    X_cal = monthly[:, 11:23].astype(np.float32)
    y_cal_bin = (monthly[:, 23] > 0).astype(int)
    y_cal_amt = monthly[:, 23]

    X_te = monthly[:, 12:24].astype(np.float32)
    y_te_bin = (monthly[:, 24] > 0).astype(int)
    y_te_amt = monthly[:, 24]

    rng = np.random.RandomState(seed)
    n_cust = len(df)
    ever_pos = (monthly[:, 12:23] > 0).any(axis=1).astype(int)
    fit_c, es_c = rolling_split(n_cust, rng, train_ratio=0.8, stratify_labels=ever_pos)
    fit_mask = np.zeros(n_cust, dtype=bool)
    fit_mask[fit_c] = True
    fit_row_mask = np.tile(fit_mask, 11)
    es_row_mask = ~fit_row_mask

    sw_g0 = get_sample_weights(0, t_tr, y_tr_bin)
    sw_g1 = compute_group_weights(t_tr, y_tr_bin)

    b_bce = train_lgbm_classifier(
        X_tr[fit_row_mask], y_tr_bin[fit_row_mask], sw_g0[fit_row_mask],
        X_tr[es_row_mask], y_tr_bin[es_row_mask], use_focal=False, seed=seed,
    )
    b_foc = train_lgbm_classifier(
        X_tr[fit_row_mask], y_tr_bin[fit_row_mask], sw_g1[fit_row_mask],
        X_tr[es_row_mask], y_tr_bin[es_row_mask], use_focal=True, seed=seed, focal_gamma=2.0,
    )

    pos = y_tr_bin > 0
    sev_lh_g0 = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], None, seed=seed, objective="huber", target_transform="log1p")
    sev_lh_g1 = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], sw_g1[pos], seed=seed, objective="huber", target_transform="log1p")
    sev_tw = train_lgbm_amount_model(X_tr[pos], y_tr_amt[pos], None, seed=seed, objective="tweedie", target_transform="identity")

    def raw_margin(booster, X, is_focal):
        pr = np.asarray(booster.predict(X), dtype=float)
        if is_focal:
            return pr
        pr = np.clip(pr, 1e-7, 1.0 - 1e-7)
        return np.log(pr / (1.0 - pr))

    # Disjoint 50/50 customer split of month t-1 (202012) for isotonic calibration vs. past-only scaling a_t
    cal_prob_idx, cal_amt_idx = rolling_split(n_cust, rng, train_ratio=0.5, stratify_labels=y_cal_bin)
    z_cal_f = raw_margin(b_foc, X_cal, True)
    z_te_f = raw_margin(b_foc, X_te, True)
    cals = fit_probability_calibrators(z_cal_f[cal_prob_idx], y_cal_bin[cal_prob_idx])
    p_iso = apply_probability_calibration(z_te_f, "iso", cals)
    p_bce = np.clip(np.asarray(b_bce.predict(X_te), dtype=float), 1e-7, 1.0 - 1e-7)

    mu_te_lh_g0 = predict_lgbm_amount_model(sev_lh_g0, X_te)
    mu_te_lh_g1 = predict_lgbm_amount_model(sev_lh_g1, X_te)
    mu_te_tw = predict_lgbm_amount_model(sev_tw, X_te)
    mu_cal_lh_g1 = predict_lgbm_amount_model(sev_lh_g1, X_cal[cal_amt_idx])
    p_cal_iso = apply_probability_calibration(z_cal_f[cal_amt_idx], "iso", cals)
    s_cal = p_cal_iso * mu_cal_lh_g1
    a_t = float(y_cal_amt[cal_amt_idx].sum() / s_cal.sum()) if s_cal.sum() > 0 else 1.0

    # HistMean
    pos_h = monthly[:, :24] > 0
    p_hm = pos_h.mean(axis=1)
    cnt_h = pos_h.sum(axis=1)
    mu_hm = np.divide(monthly[:, :24].sum(axis=1), cnt_h, out=np.zeros(len(df)), where=cnt_h > 0)

    scores = {
        "TP_BCE_G0": (p_bce, p_bce * mu_te_lh_g0),
        "TP_F20i_G1_LogHuber": (p_iso, p_iso * mu_te_lh_g1),
        "TP_F20i_G1_LagScale": (p_iso, p_iso * mu_te_lh_g1 * a_t),
        "TP_F20i_G1_TweedieSev": (p_iso, p_iso * mu_te_tw),
        "HistMean": (p_hm, p_hm * mu_hm),
    }

    is_a = types_arr == "A"
    top10_anchor = set(monitoring_topk_indices(scores["TP_BCE_G0"][1], orig_idx, 0.10).tolist())
    metric_rows = []
    for name, (ph, sc) in scores.items():
        top10 = monitoring_topk_indices(sc, orig_idx, 0.10)
        top10_set = set(top10.tolist())
        entrants = np.array(sorted(top10_set - top10_anchor), dtype=int)
        leavers = np.array(sorted(top10_anchor - top10_set), dtype=int)
        repl_delta = float(y_te_amt[entrants].sum() - y_te_amt[leavers].sum()) if len(entrants) else 0.0
        metric_rows.append({
            "model": name,
            "auc": float(roc_auc_score(y_te_bin, ph)),
            "ap": float(average_precision_score(y_te_bin, ph)),
            "amount_ratio": float(sc.sum() / y_te_amt.sum()) if y_te_amt.sum() > 0 else np.nan,
            "cap10_share": float(y_te_amt[top10].sum() / y_te_amt.sum()),
            "type_a_missed10_krw": float(y_te_amt[is_a].sum() - y_te_amt[top10][is_a[top10]].sum()),
            "changed_customers_vs_bce": len(entrants),
            "replacement_delta_krw": repl_delta,
        })
    out_df = pd.DataFrame(metric_rows)
    out_df.to_csv(out_dir / "synthetic_audit_summary.csv", index=False)
    print(out_df.to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Synthetic reproducibility demo for SSMD.")
    parser.add_argument("--out", default="results/jtaer_r2/synthetic_demo", help="Output directory")
    parser.add_argument("--n-customers", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_demo(Path(args.out), n_customers=args.n_customers, seed=args.seed)


if __name__ == "__main__":
    main()
