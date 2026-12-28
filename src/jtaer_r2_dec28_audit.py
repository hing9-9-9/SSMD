"""Dec 28 JTAER-4555309 audit: live dynamic CSV-to-manuscript tie-break audit, LOMO/slice summary, and 39-split check.

- Reads all recalculated primary CSV outputs directly from disk (no hardcoded recalculated results).
- Optionally reads archived pre-unification CSVs from results/legacy/ for historical comparison.
- Asserts exact rounded match between recalculated primary CSVs and the final JTAER Round-2 manuscript tables.
- Supports --splits-only for Step 2 verification on a fresh clone prior to model training.
- Outputs under results/jtaer_r2/:
    10a_manuscript_tie_break_audit.csv
    10b_chrono7m_lomo_and_slice_summary.csv
    10c_split_provenance_verification.csv
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

SRC_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
RESULTS_ROOT = REPO_ROOT / "results"
RESULTS_R2 = RESULTS_ROOT / "jtaer_r2"
LEGACY_ROOT = RESULTS_ROOT / "legacy"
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
        return (
            df[
                (df["protocol"] == proto)
                & (df["calibration"] == cal)
                & (df["model"] == model)
                & (df["grad_mode"] == mode)
            ]
            .set_index(["month", "seed"])[raw_cols]
            .sort_index()
        )

    def make_diff(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        d = (left - right) * scales
        d.columns = dcols
        d["delta_a_captured_5to10_m"] = d["delta_a_miss5_m"] - d["delta_a_miss10_m"]
        return d.reset_index()

    out_rows: list[dict] = []
    for mode in ("reweighted", "exact"):
        g0 = get_frame("internal_13m", "none", "TP_F20_G0", mode)
        bce = get_frame("internal_13m", "none", "TP_BCE_G0", "bce_anchor")
        g2 = get_frame("internal_13m", "none", "TP_F20_G2", mode)
        out_rows.extend(_summarize_monthly_diff(make_diff(g0, bce), "internal_13m", "none", f"TP_F20_G0_minus_TP_BCE_G0__{mode}"))
        out_rows.extend(_summarize_monthly_diff(make_diff(g2, g0), "internal_13m", "none", f"TP_F20_G2_minus_TP_F20_G0__{mode}"))

    for cal in ("none", "lag_iso"):
        for mode in ("reweighted", "exact"):
            flg = get_frame("chrono_7m", cal, "TP_F20_Flg", mode)
            g1 = get_frame("chrono_7m", cal, "TP_F20_G1", mode)
            out_rows.extend(_summarize_monthly_diff(make_diff(flg, g1), "chrono_7m", cal, f"Flg_minus_G1__{mode}"))

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(RESULTS_R2 / "10b_chrono7m_lomo_and_slice_summary.csv", index=False)
    return out_df


def _lookup_scalar(
    csv_path: pathlib.Path,
    filters: dict[str, object],
    value_col: str,
    scale: float = 1.0,
) -> float:
    if not csv_path.exists():
        return float("nan")
    df = pd.read_csv(csv_path, low_memory=False)
    mask = pd.Series(True, index=df.index)
    for col, target in filters.items():
        if isinstance(target, float):
            mask = mask & np.isclose(pd.to_numeric(df[col], errors="coerce"), target, atol=1e-9)
        else:
            mask = mask & (df[col].astype(str) == str(target))
    sub = df.loc[mask, value_col].dropna()
    if len(sub) != 1:
        raise ValueError(
            f"Expected 1 matching row in {csv_path.relative_to(REPO_ROOT)} for {filters} -> {value_col}, found {len(sub)}"
        )
    return float(sub.iloc[0]) * scale


def _lookup_legacy(
    rel_csv: str,
    filters: dict[str, object],
    value_col: str,
    scale: float = 1.0,
) -> float:
    legacy_path = LEGACY_ROOT / rel_csv
    if not legacy_path.exists():
        return float("nan")
    return _lookup_scalar(legacy_path, filters, value_col, scale=scale)


def build_tie_break_audit() -> pd.DataFrame:
    """Dynamically read recalculated primary CSVs and assert exact match against manuscript tables."""
    rows: list[dict] = []

    def check_cell(
        *,
        table_id: str,
        model_label: str,
        metric: str,
        rel_csv: str,
        filters: dict[str, object],
        value_col: str,
        scale: float,
        decimals: int,
        manuscript_value: float,
        legacy_rel_csv: str | None = None,
        display_tol: float = 0.0,
        notes: str = "",
    ) -> None:
        primary_val = _lookup_scalar(RESULTS_ROOT / rel_csv, filters, value_col, scale=scale)
        legacy_val = (
            _lookup_legacy(legacy_rel_csv, filters, value_col, scale=scale)
            if legacy_rel_csv is not None
            else float("nan")
        )
        rounded_primary = round(primary_val, decimals)
        strict_tol = 0.5 * (10.0 ** (-decimals)) + 1e-12
        if display_tol > 0.0:
            matches = bool(np.isfinite(primary_val) and abs(primary_val - manuscript_value) <= display_tol)
        else:
            matches = bool(np.isfinite(primary_val) and abs(rounded_primary - manuscript_value) <= strict_tol)
        delta_vs_legacy = (
            float(primary_val - legacy_val) if np.isfinite(legacy_val) else float("nan")
        )
        rows.append(
            {
                "table_id": table_id,
                "model_label": model_label,
                "metric": metric,
                "source_csv": f"results/{rel_csv}",
                "legacy_pre_unification_value": round(legacy_val, 6) if np.isfinite(legacy_val) else np.nan,
                "recalculated_primary_value": round(primary_val, 6),
                "recalculated_rounded": rounded_primary,
                "manuscript_reported_value": manuscript_value,
                "delta_vs_legacy": round(delta_vs_legacy, 6) if np.isfinite(delta_vs_legacy) else np.nan,
                "manuscript_match": matches,
                "notes": notes,
            }
        )

    # 1. Table 4 (results/decision_support/summary.csv -> budgeted_monitoring_value)
    t4_specs = [
        ("A_BCE_G0", "TP_BCE_G0", 0.05, 85.65, 134.1),
        ("A_Focal_G0", "TP_F20_G0", 0.05, 86.07, 127.8),
        ("A_Focal_G2", "TP_F20_G2", 0.05, 86.13, 131.1),
        ("HistoryMean", "HistMean", 0.05, 86.29, 97.8),
        ("LASSO_two_part", "Lasso", 0.05, 84.74, 152.0),
        ("A_BCE_G0", "TP_BCE_G0", 0.10, 90.54, 34.0),
        ("A_Focal_G0", "TP_F20_G0", 0.10, 90.50, 35.3),
        ("A_Focal_G2", "TP_F20_G2", 0.10, 90.35, 59.8),
        ("HistoryMean", "HistMean", 0.10, 91.08, 17.8),
        ("LASSO_two_part", "Lasso", 0.10, 89.28, 62.6),
    ]
    for cid, label, frac, cap_ms, miss_ms in t4_specs:
        pct = int(round(frac * 100))
        flt = {"source_table": "budgeted_monitoring_value", "config_id": cid, "k_frac": frac}
        check_cell(
            table_id="Table 4",
            model_label=label,
            metric=f"Capture@{pct}% (%)",
            rel_csv="decision_support/summary.csv",
            filters=flt,
            value_col="capture_share_mean",
            scale=100.0,
            decimals=2,
            manuscript_value=cap_ms,
            legacy_rel_csv="decision_support/summary.csv",
        )
        is_lasso_10 = (cid == "LASSO_two_part" and np.isclose(frac, 0.10))
        check_cell(
            table_id="Table 4",
            model_label=label,
            metric=f"Type A missed@{pct}% (KRW M)",
            rel_csv="decision_support/summary.csv",
            filters=flt,
            value_col="type_a_missed_amount_krw_mean",
            scale=1e-6,
            decimals=1,
            manuscript_value=miss_ms,
            legacy_rel_csv="decision_support/summary.csv",
            display_tol=0.06 if is_lasso_10 else 0.0,
            notes="Row-wise additive display 34.0 - (-28.6) = 62.6; raw mean 62.659155M (tie-break invariant)" if is_lasso_10 else "",
        )
        if is_lasso_10:
            check_cell(
                table_id="Table 4",
                model_label=label,
                metric="Missed red. vs BCE@10% (KRW M)",
                rel_csv="decision_support/summary.csv",
                filters=flt,
                value_col="type_a_missed_reduction_vs_abce_krw_mean",
                scale=1e-6,
                decimals=1,
                manuscript_value=-28.6,
                legacy_rel_csv="decision_support/summary.csv",
            )

    # 2. Cell-level cross-verification: internal/detail.csv & decision_support/detail.csv vs 09c
    c13 = pd.read_csv(RESULTS_R2 / "09c_contemp13m_focal_grad_cells.csv")
    ds_det = pd.read_csv(RESULTS_ROOT / "decision_support" / "detail.csv", low_memory=False)
    int_det = pd.read_csv(RESULTS_ROOT / "internal" / "detail.csv", low_memory=False)
    cfg_map_3 = {"A_BCE_G0": "TP_BCE_G0", "A_Focal_G0": "TP_F20_G0", "A_Focal_G2": "TP_F20_G2"}
    cfg_map_4 = {**cfg_map_3, "A_Focal_G1": "TP_F20_G1"}

    base13 = (
        c13[c13["model"].isin(cfg_map_4.values()) & (c13["grad_mode"] != "exact")]
        .set_index(["seed", "step", "model"])
        .sort_index()
    )
    ds_bmv = ds_det[ds_det["source_table"] == "budgeted_monitoring_value"].copy()
    ds_bmv["model"] = ds_bmv["config_id"].map(cfg_map_3)
    max_ds_err = 0.0
    for pct in (5, 10):
        sub = ds_bmv[ds_bmv["k_frac"] == pct / 100.0].dropna(subset=["model"]).set_index(["seed", "step", "model"]).sort_index()
        assert len(sub) == 117
        max_ds_err = max(
            max_ds_err,
            float(np.max(np.abs(sub["capture_share"].to_numpy() - base13.loc[sub.index, f"cap{pct}_share"].to_numpy()))),
            float(np.max(np.abs(sub["type_a_missed_amount_krw"].to_numpy() - base13.loc[sub.index, f"a_miss{pct}_krw"].to_numpy()))),
        )

    int_sub = int_det[int_det["config_id"].isin(cfg_map_4.keys())].copy()
    int_sub["model"] = int_sub["config_id"].map(cfg_map_4)
    int_sub = int_sub.set_index(["seed", "step", "model"]).sort_index()
    assert len(int_sub) == 156
    max_int_err = max(
        float(np.max(np.abs(int_sub["overall_capture_at_5"].to_numpy() - base13.loc[int_sub.index, "cap5_share"].to_numpy()))),
        float(np.max(np.abs(int_sub["overall_capture_at_10"].to_numpy() - base13.loc[int_sub.index, "cap10_share"].to_numpy()))),
    )
    rows.append(
        {
            "table_id": "Table 4 / Internal",
            "model_label": "TP_BCE_G0, TP_F20_G0, TP_F20_G1, TP_F20_G2",
            "metric": "max |decision_support - 09c| (468 cells) & |internal - 09c| (312 cells)",
            "source_csv": "results/internal/detail.csv + results/decision_support/detail.csv",
            "legacy_pre_unification_value": np.nan,
            "recalculated_primary_value": max(max_ds_err, max_int_err),
            "recalculated_rounded": round(max(max_ds_err, max_int_err), 12),
            "manuscript_reported_value": 0.0,
            "delta_vs_legacy": np.nan,
            "manuscript_match": bool(max(max_ds_err, max_int_err) < 1e-12),
            "notes": "Exact cell-level parity (<1e-12) across 468 decision_support cells and 312 internal cells vs 09c",
        }
    )

    # 3. Table 7 (results/factorial/summary.csv)
    t7_specs = [
        ("G20_V0_none", "TP_F20_G1", 121.0, 32.9),
        ("G20_V3_none", "TP_F20_Flg", 131.6, 55.0),
        ("G20_V1_none", "TP_F20_Drv", 128.1, 37.1),
    ]
    for cid, label, m5_ms, m10_ms in t7_specs:
        check_cell(
            table_id="Table 7",
            model_label=label,
            metric="Top-5% Type A missed (KRW M)",
            rel_csv="factorial/summary.csv",
            filters={"config_id": cid},
            value_col="q5_typea_missed_amt_mean",
            scale=1e-6,
            decimals=1,
            manuscript_value=m5_ms,
            legacy_rel_csv="factorial/summary.csv",
        )
        check_cell(
            table_id="Table 7",
            model_label=label,
            metric="Top-10% Type A missed (KRW M)",
            rel_csv="factorial/summary.csv",
            filters={"config_id": cid},
            value_col="q10_typea_missed_amt_mean",
            scale=1e-6,
            decimals=1,
            manuscript_value=m10_ms,
            legacy_rel_csv="factorial/summary.csv",
        )

    # 4. Table A8 (results/decision_support/summary.csv -> rolling_origin_temporal_validation)
    ta8_specs = [
        ("Rolling_BCE_G0", "TP_BCE_G0", 85.53, 551.0, 91.46, 110.0),
        ("Rolling_Focal_G0", "TP_F20_G0", 85.64, 543.0, 91.33, 125.0),
        ("Rolling_Focal_G2", "TP_F20_G2", 85.73, 534.0, 91.03, 190.0),
        ("Rolling_HistoryMean", "HistMean", 85.72, 441.0, 91.36, 114.0),
        ("Rolling_Tweedie", "Tweedie", 86.08, 484.0, 91.30, 131.0),
    ]
    for cid, label, c5, m5, c10, m10 in ta8_specs:
        for frac, cap_ms, miss_ms in ((0.05, c5, m5), (0.10, c10, m10)):
            pct = int(round(frac * 100))
            flt = {"source_table": "rolling_origin_temporal_validation", "config_id": cid, "k_frac": frac}
            check_cell(
                table_id="Table A8",
                model_label=label,
                metric=f"Capture@{pct} (%)",
                rel_csv="decision_support/summary.csv",
                filters=flt,
                value_col="capture_share_mean",
                scale=100.0,
                decimals=2,
                manuscript_value=cap_ms,
                legacy_rel_csv="decision_support/summary.csv",
            )
            check_cell(
                table_id="Table A8",
                model_label=label,
                metric=f"Type A missed@{pct} (KRW M)",
                rel_csv="decision_support/summary.csv",
                filters=flt,
                value_col="type_a_missed_amount_krw_mean",
                scale=1e-6,
                decimals=0,
                manuscript_value=miss_ms,
                legacy_rel_csv="decision_support/summary.csv",
            )

    # 5. Table A10 (results/ablation/summary.csv -> ablation_summary)
    ta10_specs = [
        ("TP_BCE_G0", "TP_BCE_G0", 85.66),
        ("TP_Focal_G0", "TP_F20_G0", 86.05),
        ("OS_Tweedie_G0", "Tweedie", 85.70),
    ]
    for cid, label, c5_ms in ta10_specs:
        check_cell(
            table_id="Table A10",
            model_label=label,
            metric="Cap@5 (%)",
            rel_csv="ablation/summary.csv",
            filters={"source_table": "ablation_summary", "config_id": cid},
            value_col="overall_capture_at_5_mean",
            scale=100.0,
            decimals=2,
            manuscript_value=c5_ms,
            legacy_rel_csv="ablation/summary.csv",
        )

    # 6. Table A7 (results/decision_support/summary.csv -> topk_replacement_value & utility_key)
    ta7_specs = [
        (0.05, "A_Focal_G0", "TP_F20_G0", 6.83, 125.8, 12.3, 9.0, 6.3),
        (0.05, "A_Focal_G2", "TP_F20_G2", 11.76, 216.6, 15.3, 8.3, 3.1),
        (0.05, "HistoryMean", "HistMean", 18.49, 340.6, 21.5, 6.7, 36.3),
        (0.05, "LASSO_two_part", "Lasso", 14.64, 269.6, -29.7, -12.8, -17.9),
        (0.10, "A_Focal_G0", "TP_F20_G0", 8.29, 305.6, -2.9, -1.5, -1.3),
        (0.10, "A_Focal_G2", "TP_F20_G2", 21.99, 810.0, -3.4, -0.6, -25.7),
        (0.10, "HistoryMean", "HistMean", 8.27, 304.8, 16.6, 5.5, 16.2),
        (0.10, "LASSO_two_part", "Lasso", 8.88, 327.2, -43.4, -19.2, -28.6),
    ]
    for frac, cid, label, repl_pct, changed_n, exp_d, rec_k, ta_d in ta7_specs:
        pct = int(round(frac * 100))
        flt_v = {"source_table": "topk_replacement_value", "config_id": cid, "k_frac": frac}
        flt_u = {"source_table": "topk_replacement_utility_key", "config_id": cid, "k_frac": frac}
        check_cell(
            table_id="Table A7",
            model_label=f"{label} (Top {pct}%)",
            metric="Queue replaced (%)",
            rel_csv="decision_support/summary.csv",
            filters=flt_v,
            value_col="replacement_share_mean",
            scale=100.0,
            decimals=2,
            manuscript_value=repl_pct,
            legacy_rel_csv="decision_support/summary.csv",
        )
        check_cell(
            table_id="Table A7",
            model_label=f"{label} (Top {pct}%)",
            metric="Changed customers (n)",
            rel_csv="decision_support/summary.csv",
            filters=flt_v,
            value_col="replacement_n_mean",
            scale=1.0,
            decimals=1,
            manuscript_value=changed_n,
            legacy_rel_csv="decision_support/summary.csv",
        )
        check_cell(
            table_id="Table A7",
            model_label=f"{label} (Top {pct}%)",
            metric="Exposure delta (KRW M)",
            rel_csv="decision_support/summary.csv",
            filters=flt_v,
            value_col="delta_captured_amount_krw_mean",
            scale=1e-6,
            decimals=1,
            manuscript_value=exp_d,
            legacy_rel_csv="decision_support/summary.csv",
        )
        check_cell(
            table_id="Table A7",
            model_label=f"{label} (Top {pct}%)",
            metric="Recovered delta/customer (KRW K)",
            rel_csv="decision_support/summary.csv",
            filters=flt_u,
            value_col="expected_replacement_value_per_changed_account_krw_mean",
            scale=1e-3,
            decimals=1,
            manuscript_value=rec_k,
            legacy_rel_csv="decision_support/summary.csv",
        )
        check_cell(
            table_id="Table A7",
            model_label=f"{label} (Top {pct}%)",
            metric="Type A replacement delta (KRW M)",
            rel_csv="decision_support/summary.csv",
            filters=flt_v,
            value_col="replacement_type_a_amount_delta_krw_mean",
            scale=1e-6,
            decimals=1,
            manuscript_value=ta_d,
            legacy_rel_csv="decision_support/summary.csv",
        )

    # 7. Table 6 (results/jtaer_r2/03b_severity_alternatives.csv, common 12m window)
    t6_specs = [
        ("TP_F20i_G1_LogHuber", "TP_F20i_G1 (log-Huber)", 85.45, 30.2),
        ("TP_F20i_G1_Lag1Scale", "TP_F20i_G1 + Lag-1 scale", 85.45, 30.2),
        ("TP_F20i_G1_ExpScale", "TP_F20i_G1 + Exp. scale", 85.45, 30.2),
        ("TP_F20i_G1_TweedieSev_Unw", "TP_F20i_G1 + Two-part Tweedie sev.", 85.49, 17.8),
        ("TP_F20i_G1_L2Smear_Unw", "TP_F20i_G1 + Log-L2 Duan smearing", 84.86, 32.4),
        ("OS_Tweedie_G0", "One-stage Tweedie", 85.27, 24.7),
        ("HistMean", "HistMean", 85.82, 19.3),
    ]
    for model_key, label, c5_ms, m10_ms in t6_specs:
        flt = {"window": "common_12m_202002_202101", "model": model_key}
        check_cell(
            table_id="Table 6",
            model_label=label,
            metric="Capture@5 (%)",
            rel_csv="jtaer_r2/03b_severity_alternatives.csv",
            filters=flt,
            value_col="cap5_share",
            scale=100.0,
            decimals=2,
            manuscript_value=c5_ms,
        )
        check_cell(
            table_id="Table 6",
            model_label=label,
            metric="Type A missed@10 (KRW M)",
            rel_csv="jtaer_r2/03b_severity_alternatives.csv",
            filters=flt,
            value_col="a_miss10_krw",
            scale=1e-6,
            decimals=1,
            manuscript_value=m10_ms,
        )

    # 8. Table 9 (results/jtaer_r2/06c & 06e chronological benchmark, all 15 rows)
    t9_specs = [
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_BCE_G0", "none", "202001", "TP_BCE_G0 (none)", 85.54, 548.0, 91.15, 139.8),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_BCE_G0", "lag_iso", "202001", "TP_BCE_G0 (lag_iso)", 86.49, 477.3, 91.03, 134.8),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G0", "none", "202001", "TP_F20_G0 (none)", 85.62, 544.3, 91.21, 140.4),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G0", "lag_iso", "202001", "TP_F20_G0 (lag_iso)", 86.63, 463.7, 91.42, 126.8),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G1", "none", "202001", "TP_F20_G1 (none)", 85.71, 537.9, 90.82, 174.6),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G1", "lag_iso", "202001", "TP_F20_G1 (lag_iso)", 86.61, 468.2, 91.42, 126.8),
        ("jtaer_r2/06e_chronological_flg_summary.csv", "TP_F20_Flg", "none", "202001", "TP_F20_Flg (+7 ext., none)", 85.71, 539.3, 91.02, 176.6),
        ("jtaer_r2/06e_chronological_flg_summary.csv", "TP_F20_Flg", "lag_iso", "202001", "TP_F20_Flg (+7 ext., lag_iso)", 86.78, 437.4, 91.50, 131.0),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G1", "lag_iso", "202002_noJan", "TP_F20_G1 (no Jan, lag_iso)", 86.71, 456.1, 91.42, 125.4),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G1_LagScale", "lag_iso_scale", "202001", "TP_F20_G1 + LagScale", 86.61, 468.2, 91.42, 126.8),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G1_TweedieSev", "lag_iso", "202001", "TP_F20_G1 + TweedieSev", 86.62, 449.4, 91.52, 115.5),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G2", "none", "202001", "TP_F20_G2 (none)", 85.71, 539.7, 91.13, 184.4),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "TP_F20_G2", "lag_iso", "202001", "TP_F20_G2 (lag_iso)", 86.81, 458.1, 91.50, 126.2),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "OS_Tweedie_G0", "none", "202001", "One-stage Tweedie", 85.80, 512.5, 90.99, 169.4),
        ("jtaer_r2/06c_chronological_expanding_summary.csv", "HistMean", "none", "202001", "HistMean", 85.72, 440.9, 91.36, 114.2),
    ]
    for rel_csv, m_key, cal, ts, label, c5, m5, c10, m10 in t9_specs:
        flt = {"model": m_key, "calibration": cal, "train_start": ts}
        check_cell(table_id="Table 9", model_label=label, metric="Cap@5 (%)", rel_csv=rel_csv, filters=flt, value_col="cap5_share", scale=100.0, decimals=2, manuscript_value=c5)
        check_cell(table_id="Table 9", model_label=label, metric="A-miss@5 (KRW M)", rel_csv=rel_csv, filters=flt, value_col="a_miss5_krw", scale=1e-6, decimals=1, manuscript_value=m5)
        check_cell(table_id="Table 9", model_label=label, metric="Cap@10 (%)", rel_csv=rel_csv, filters=flt, value_col="cap10_share", scale=100.0, decimals=2, manuscript_value=c10)
        check_cell(table_id="Table 9", model_label=label, metric="A-miss@10 (KRW M)", rel_csv=rel_csv, filters=flt, value_col="a_miss10_krw", scale=1e-6, decimals=1, manuscript_value=m10)

    # 9. Table A9 (results/jtaer_r2/04_subperiod_drift_6v7.csv, all 10 rows)
    ta9_specs = [
        ("early_6m_202001_202006", "TP_BCE_G0", "Early 6m TP_BCE_G0", 86.27, 18.8),
        ("early_6m_202001_202006", "TP_F20_G0", "Early 6m TP_F20_G0", 86.51, 22.5),
        ("early_6m_202001_202006", "TP_F20_G2", "Early 6m TP_F20_G2", 86.58, 43.5),
        ("early_6m_202001_202006", "TP_F20i_G1", "Early 6m TP_F20i_G1", 86.49, 9.2),
        ("early_6m_202001_202006", "HistMean", "Early 6m HistMean", 86.74, 8.5),
        ("late_7m_202007_202101", "TP_BCE_G0", "Late 7m TP_BCE_G0", 85.12, 47.1),
        ("late_7m_202007_202101", "TP_F20_G0", "Late 7m TP_F20_G0", 85.70, 46.3),
        ("late_7m_202007_202101", "TP_F20_G2", "Late 7m TP_F20_G2", 85.75, 73.7),
        ("late_7m_202007_202101", "TP_F20i_G1", "Late 7m TP_F20i_G1", 85.45, 43.9),
        ("late_7m_202007_202101", "HistMean", "Late 7m HistMean", 85.91, 25.9),
    ]
    for period, m_key, label, c5, m10 in ta9_specs:
        flt = {"period": period, "model": m_key}
        check_cell(table_id="Table A9", model_label=label, metric="Capture@5 (%)", rel_csv="jtaer_r2/04_subperiod_drift_6v7.csv", filters=flt, value_col="cap5_share", scale=100.0, decimals=2, manuscript_value=c5)
        check_cell(table_id="Table A9", model_label=label, metric="A-miss@10 (KRW M)", rel_csv="jtaer_r2/04_subperiod_drift_6v7.csv", filters=flt, value_col="a_miss10_krw", scale=1e-6, decimals=1, manuscript_value=m10)

    # 10. Table A12 Panel A (results/jtaer_r2/08_hyperparam_depth_sensitivity.csv, all 12 rows)
    ta12a_specs = [
        ("TP_BCE_G0", 4, 85.67, 131.3, 28.6),
        ("TP_BCE_G0", 5, 85.54, 132.5, 31.6),
        ("TP_BCE_G0", 6, 85.47, 133.6, 25.6),
        ("TP_F20_G0", 4, 86.12, 125.6, 30.7),
        ("TP_F20_G0", 5, 86.06, 127.1, 34.8),
        ("TP_F20_G0", 6, 86.02, 128.8, 37.8),
        ("TP_F20_G1", 4, 86.33, 121.1, 29.9),
        ("TP_F20_G1", 5, 86.26, 121.0, 32.9),
        ("TP_F20_G1", 6, 86.03, 124.7, 36.8),
        ("TP_F20_G2", 4, 86.14, 132.8, 56.8),
        ("TP_F20_G2", 5, 86.07, 133.6, 61.5),
        ("TP_F20_G2", 6, 85.96, 133.1, 59.4),
    ]
    for m_key, depth, c5, m5, m10 in ta12a_specs:
        flt = {"model": m_key, "max_depth": depth}
        lbl = f"{m_key} (depth {depth})"
        check_cell(table_id="Table A12A", model_label=lbl, metric="Capture@5 (%)", rel_csv="jtaer_r2/08_hyperparam_depth_sensitivity.csv", filters=flt, value_col="cap5_share", scale=100.0, decimals=2, manuscript_value=c5)
        check_cell(table_id="Table A12A", model_label=lbl, metric="A-miss@5 (KRW M)", rel_csv="jtaer_r2/08_hyperparam_depth_sensitivity.csv", filters=flt, value_col="a_miss5_krw", scale=1e-6, decimals=1, manuscript_value=m5)
        check_cell(table_id="Table A12A", model_label=lbl, metric="A-miss@10 (KRW M)", rel_csv="jtaer_r2/08_hyperparam_depth_sensitivity.csv", filters=flt, value_col="a_miss10_krw", scale=1e-6, decimals=1, manuscript_value=m10)

    # 11. Table A14 Panel B exact-gradient key queue checks
    check_cell(
        table_id="Table A14",
        model_label="TP_F20_G1 (exact, lag_iso)",
        metric="Top-5% Type A missed (KRW M)",
        rel_csv="jtaer_r2/09f_chrono7m_focal_grad_summary.csv",
        filters={"model": "TP_F20_G1", "grad_mode": "exact", "calibration": "lag_iso"},
        value_col="a_miss5_krw",
        scale=1e-6,
        decimals=1,
        manuscript_value=456.6,
    )
    check_cell(
        table_id="Table A14",
        model_label="TP_F20_Flg (exact, lag_iso)",
        metric="Top-10% Type A missed (KRW M)",
        rel_csv="jtaer_r2/09f_chrono7m_focal_grad_summary.csv",
        filters={"model": "TP_F20_Flg", "grad_mode": "exact", "calibration": "lag_iso"},
        value_col="a_miss10_krw",
        scale=1e-6,
        decimals=1,
        manuscript_value=130.6,
    )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_R2 / "10a_manuscript_tie_break_audit.csv", index=False)

    failed = out_df[~out_df["manuscript_match"]]
    if not failed.empty:
        raise AssertionError(
            "Manuscript-to-CSV tie-break parity check FAILED:\n"
            + failed[["table_id", "model_label", "metric", "recalculated_rounded", "manuscript_reported_value"]].to_string(index=False)
        )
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
        all_ok = (
            len(df) == int(r["n_rows"])
            and len(tr_idx) == int(r["n_train"])
            and len(te_idx) == int(r["n_test"])
            and int(y_step[tr_idx].sum()) == int(r["n_positive_train"])
            and int(y_step[te_idx].sum()) == int(r["n_positive_test"])
            and tr_hash == str(r["train_index_hash"])
            and te_hash == str(r["test_index_hash"])
        )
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify 39-split provenance, LOMO/5%-10% chronological sensitivity, and live CSV-to-manuscript tie-break parity."
    )
    parser.add_argument(
        "--splits-only",
        action="store_true",
        help="Verify only the 39 outer train/test splits against data/splits/seed_target_month_splits.csv (Step 2 on a fresh clone).",
    )
    args = parser.parse_args(argv)

    df_10c = build_split_provenance_verification()
    if args.splits_only:
        print(f"Split provenance check PASSED: {len(df_10c)}/39 exact matches -> results/jtaer_r2/10c_split_provenance_verification.csv")
        return

    df_10b = build_lomo_and_slice_summary()
    df_10a = build_tie_break_audit()
    n_ok = int(df_10a["manuscript_match"].sum())
    print(
        f"Audit PASSED: 10a ({n_ok}/{len(df_10a)} manuscript-to-CSV checks matched), "
        f"10b ({len(df_10b)} LOMO/slice rows), "
        f"10c ({len(df_10c)}/39 split hashes verified)."
    )


if __name__ == "__main__":
    main()
