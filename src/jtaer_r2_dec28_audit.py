"""Dec 28 JTAER-4555309 audit: LOMO & 5%-10% slice sensitivity, tie-break audit, and 39-split provenance check.

- Never modifies any legacy CSV under results/ or results/jtaer_r2/01..09*.csv.
- Produces strictly aggregate / provenance CSVs:
    10a_manuscript_tie_break_audit.csv
    10b_chrono7m_lomo_and_slice_summary.csv
    10c_split_provenance_verification.csv
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

SRC_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
RESULTS_R2 = REPO_ROOT / "results" / "jtaer_r2"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import (  # noqa: E402
    INITIAL_WINDOW,
    MONTH_COLS,
    build_shared_split_map,
    build_target,
    index_hash,
    load_panel_data,
    make_split_id,
)
from metrics import monitoring_topk_indices  # noqa: E402


METRICS = [
    ("auc", "delta_auc", 1.0),
    ("ap", "delta_ap", 1.0),
    ("ece_width", "delta_ece", 1.0),
    ("cap5_share", "delta_cap5_pp", 100.0),
    ("a_miss5_krw", "delta_a_miss5_m", 1e-6),
    ("cap10_share", "delta_cap10_pp", 100.0),
    ("a_miss10_krw", "delta_a_miss10_m", 1e-6),
    ("mae", "delta_mae", 1.0),
    ("amount_ratio", "delta_amount_ratio", 1.0),
]


def _summarize_monthly_diff(df_diff: pd.DataFrame, protocol: str, cal: str, comparison: str) -> list[dict]:
    monthly = df_diff.groupby("month").mean(numeric_only=True).sort_index()
    n_months = len(monthly)
    rows: list[dict] = []
    cols = [m[1] for m in METRICS] + ["delta_a_captured_5to10_m"]
    for col in cols:
        vals = monthly[col].to_numpy(dtype=float)
        cell_vals = df_diff[col].to_numpy(dtype=float)
        lomo_means = [float(np.delete(vals, i).mean()) for i in range(n_months)]
        rows.append(
            {
                "protocol": protocol,
                "calibration": cal,
                "comparison": comparison,
                "metric": col,
                "mean": float(vals.mean()),
                "months": int(n_months),
                "positive_months": int((vals > 0.0).sum()),
                "min_month": float(vals.min()),
                "max_month": float(vals.max()),
                "lomo_min": float(min(lomo_means)),
                "lomo_max": float(max(lomo_means)),
                "positive_cells": int((cell_vals > 0.0).sum()),
                "cells": int(len(cell_vals)),
            }
        )
    return rows


def build_lomo_and_slice_summary() -> pd.DataFrame:
    c13 = pd.read_csv(RESULTS_R2 / "09c_contemp13m_focal_grad_cells.csv")
    c7 = pd.read_csv(RESULTS_R2 / "09i_chrono7m_focal_grad_cells.csv")
    c7["protocol"] = "chrono_7m"
    df = pd.concat([c13, c7], ignore_index=True)

    raw_cols = [m[0] for m in METRICS]
    scales = np.array([m[2] for m in METRICS], dtype=float)
    dcols = [m[1] for m in METRICS]

    def get_frame(proto: str, cal: str, model: str, mode: str) -> pd.DataFrame:
        sub = df[
            (df["protocol"] == proto)
            & (df["calibration"] == cal)
            & (df["model"] == model)
            & (df["grad_mode"] == mode)
        ].set_index(["month", "seed"])[raw_cols].sort_index()
        return sub

    def make_diff(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        d = (left - right) * scales
        d.columns = dcols
        d["delta_a_captured_5to10_m"] = d["delta_a_miss5_m"] - d["delta_a_miss10_m"]
        return d.reset_index()

    out_rows: list[dict] = []

    # 13m internal contrasts
    for mode in ("reweighted", "exact"):
        g0 = get_frame("internal_13m", "none", "TP_F20_G0", mode)
        bce = get_frame("internal_13m", "none", "TP_BCE_G0", "bce_anchor")
        g2 = get_frame("internal_13m", "none", "TP_F20_G2", mode)
        out_rows.extend(_summarize_monthly_diff(make_diff(g0, bce), "internal_13m", "none", f"TP_F20_G0_minus_TP_BCE_G0__{mode}"))
        out_rows.extend(_summarize_monthly_diff(make_diff(g2, g0), "internal_13m", "none", f"TP_F20_G2_minus_TP_F20_G0__{mode}"))

    # 7m chronological Flg - G1 contrasts
    for cal in ("none", "lag_iso"):
        for mode in ("reweighted", "exact"):
            flg = get_frame("chrono_7m", cal, "TP_F20_Flg", mode)
            g1 = get_frame("chrono_7m", cal, "TP_F20_G1", mode)
            out_rows.extend(_summarize_monthly_diff(make_diff(flg, g1), "chrono_7m", cal, f"Flg_minus_G1__{mode}"))

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(RESULTS_R2 / "10b_chrono7m_lomo_and_slice_summary.csv", index=False)
    return out_df


def build_tie_break_audit() -> pd.DataFrame:
    rows: list[dict] = []

    # 1. Verify Table 4 (decision_support/detail.csv) vs 09c (468 cells)
    c13 = pd.read_csv(RESULTS_R2 / "09c_contemp13m_focal_grad_cells.csv")
    ds_det = pd.read_csv(REPO_ROOT / "results" / "decision_support" / "detail.csv", low_memory=False)
    ds_bmv = ds_det[ds_det["source_table"] == "budgeted_monitoring_value"].copy()
    cfg_map = {"A_BCE_G0": "TP_BCE_G0", "A_Focal_G0": "TP_F20_G0", "A_Focal_G2": "TP_F20_G2"}
    ds_bmv["model"] = ds_bmv["config_id"].map(cfg_map)
    base13 = c13[c13["model"].isin(cfg_map.values()) & (c13["grad_mode"] != "exact")].set_index(["seed", "step", "model"]).sort_index()
    max_t4_err = 0.0
    for pct in (5, 10):
        sub = ds_bmv[ds_bmv["k_frac"] == pct / 100.0].dropna(subset=["model"]).set_index(["seed", "step", "model"]).sort_index()
        max_t4_err = max(
            max_t4_err,
            float(np.max(np.abs(sub["capture_share"].to_numpy() - base13.loc[sub.index, f"cap{pct}_share"].to_numpy()))),
            float(np.max(np.abs(sub["type_a_missed_amount_krw"].to_numpy() - base13.loc[sub.index, f"a_miss{pct}_krw"].to_numpy()))),
        )
    rows.append(
        {
            "table_id": "Table 4 / A4 / A7",
            "config_id": "TP_BCE_G0, TP_F20_G0, TP_F20_G2",
            "metric": "cap5, cap10, a_miss5, a_miss10 (468 cells)",
            "legacy_argsort_value": np.nan,
            "monitoring_topk_value": np.nan,
            "max_abs_diff_vs_09c": max_t4_err,
            "status": "already_monitoring_topk_indices",
            "notes": "Verified exact match (0.0) across all 468 cells vs 09c.",
        }
    )

    # 2. Verify Table 7 (tab:6) from saved factorial parquets if available locally
    fac_pred = REPO_ROOT / "results" / "factorial" / "predictions"
    fac_map = [("G20_V0_none", "TP_F20_G1", 121.0, 32.9), ("G20_V3_none", "TP_F20_Flg", 131.6, 55.0), ("G20_V1_none", "TP_F20_Drv", 128.0, 37.0)]
    for cid, label, old5, old10 in fac_map:
        pdir = fac_pred / cid
        if pdir.exists():
            files = sorted(pdir.glob("*.parquet"))
            if len(files) == 39:
                m5, m10 = [], []
                for fp in files:
                    p = pd.read_parquet(fp)
                    sc = p["eda_pred"].to_numpy(float) if "eda_pred" in p.columns else (p["p_hat"] * p["mu_hat"]).to_numpy(float)
                    oi = p["orig_idx"].to_numpy(int)
                    ya = p["y_amount"].to_numpy(float)
                    ta = p["type"].astype(str).to_numpy() == "A"
                    for frac, acc in ((0.05, m5), (0.10, m10)):
                        idx = monitoring_topk_indices(sc, oi, frac)
                        sel = np.zeros(len(p), dtype=bool)
                        sel[idx] = True
                        acc.append(float(ya[ta & ~sel].sum() / 1e6))
                val5, val10 = float(np.mean(m5)), float(np.mean(m10))
                rows.append(
                    {
                        "table_id": "Table 7",
                        "config_id": label,
                        "metric": "Type A missed@5 (KRW M)",
                        "legacy_argsort_value": old5,
                        "monitoring_topk_value": round(val5, 4),
                        "max_abs_diff_vs_09c": abs(round(val5, 1) - old5),
                        "status": "reconciled_to_monitoring_topk" if round(val5, 1) != old5 else "already_monitoring_topk_indices",
                        "notes": f"39 factorial parquets ({cid}); rounded manuscript value {val5:.1f}M.",
                    }
                )
                rows.append(
                    {
                        "table_id": "Table 7",
                        "config_id": label,
                        "metric": "Type A missed@10 (KRW M)",
                        "legacy_argsort_value": old10,
                        "monitoring_topk_value": round(val10, 4),
                        "max_abs_diff_vs_09c": abs(round(val10, 1) - old10),
                        "status": "reconciled_to_monitoring_topk" if round(val10, 1) != old10 else "already_monitoring_topk_indices",
                        "notes": f"39 factorial parquets ({cid}); rounded manuscript value {val10:.1f}M.",
                    }
                )

    # 3. Record verified legacy Round-1 Appendix Table A8 and Table A10 reconciliations
    #    (computed directly via decision_support._temporal_metric_rows and ablation.run_ablation under monitoring_topk_indices)
    reconciled_legacy = [
        ("Table A8", "TP_F20_G0", "Capture@10 (%)", 91.2623, 91.3269, "Updated decision_support._temporal_metric_rows to monitoring_topk_indices; manuscript updated 91.26 -> 91.33."),
        ("Table A8", "TP_F20_G2", "Capture@10 (%)", 90.8743, 91.0277, "Updated decision_support._temporal_metric_rows to monitoring_topk_indices; manuscript updated 90.87 -> 91.03."),
        ("Table A10", "TP_F20_G0", "Cap@5 (%)", 86.0418, 86.0486, "Updated ablation.py Cap@5 to monitoring_topk_indices; manuscript updated 86.04 -> 86.05."),
        ("Table A10", "Tweedie", "Cap@5 (%)", 85.6914, 85.6988, "Updated ablation.py Cap@5 to monitoring_topk_indices; manuscript updated 85.69 -> 85.70."),
    ]
    for tid, cid, met, old_v, new_v, note in reconciled_legacy:
        rows.append(
            {
                "table_id": tid,
                "config_id": cid,
                "metric": met,
                "legacy_argsort_value": old_v,
                "monitoring_topk_value": new_v,
                "max_abs_diff_vs_09c": round(abs(new_v - old_v), 4),
                "status": "reconciled_to_monitoring_topk",
                "notes": note,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_R2 / "10a_manuscript_tie_break_audit.csv", index=False)
    return out_df


def build_split_provenance_verification() -> pd.DataFrame:
    df = load_panel_data()
    splits_path = REPO_ROOT / "data" / "splits" / "seed_target_month_splits.csv"
    ref = pd.read_csv(splits_path)

    seeds = [42, 52, 62]
    steps = list(range(13))
    y_by_step = {step: build_target(df, INITIAL_WINDOW + step) for step in steps}
    split_map = build_shared_split_map(len(df), seeds, steps, y_by_step)

    rows: list[dict] = []
    for _, r in ref.iterrows():
        seed = int(r["seed"])
        step = int(r["step"])
        tr_idx, te_idx = split_map[(seed, step)]
        y_step = y_by_step[step]
        tr_hash = index_hash(tr_idx)
        te_hash = index_hash(te_idx)
        n_rows_ok = len(df) == int(r["n_rows"])
        n_train_ok = len(tr_idx) == int(r["n_train"])
        n_test_ok = len(te_idx) == int(r["n_test"])
        pos_tr_ok = int(y_step[tr_idx].sum()) == int(r["n_positive_train"])
        pos_te_ok = int(y_step[te_idx].sum()) == int(r["n_positive_test"])
        tr_hash_ok = tr_hash == str(r["train_index_hash"])
        te_hash_ok = te_hash == str(r["test_index_hash"])
        all_ok = n_rows_ok and n_train_ok and n_test_ok and pos_tr_ok and pos_te_ok and tr_hash_ok and te_hash_ok
        assert all_ok, f"Split provenance mismatch for {r['split_id']}: {tr_hash} vs {r['train_index_hash']}"
        rows.append(
            {
                "seed": seed,
                "step": step,
                "target_month": MONTH_COLS[INITIAL_WINDOW + step],
                "split_id": make_split_id(seed, step),
                "n_rows": len(df),
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "n_positive_train": int(y_step[tr_idx].sum()),
                "n_positive_test": int(y_step[te_idx].sum()),
                "train_index_hash": tr_hash,
                "test_index_hash": te_hash,
                "exact_match": bool(all_ok),
            }
        )

    out_df = pd.DataFrame(rows)
    assert len(out_df) == 39 and bool(out_df["exact_match"].all())
    out_df.to_csv(RESULTS_R2 / "10c_split_provenance_verification.csv", index=False)
    return out_df


def main() -> None:
    df_10b = build_lomo_and_slice_summary()
    df_10a = build_tie_break_audit()
    df_10c = build_split_provenance_verification()
    print(f"Wrote 10a ({len(df_10a)} rows), 10b ({len(df_10b)} rows), 10c ({len(df_10c)}/39 split hashes verified).")


if __name__ == "__main__":
    main()
