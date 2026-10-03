# Reanalysis for the 2026-06-12 DSS review round (deferred items).
# All computations use saved prediction artifacts and the raw panel only; no model refits.
#
# A. Budgeted top-k values incl. HistMean recomputed from saved predictions;
#    month-clustered inference (collapse seeds within month -> 13 month deltas;
#    exact sign-flip permutation p; month-level block bootstrap CI; Holm).
# B. Early (202001-202006) vs late (202007-202101) ordering stability.
# C. Equal-mass (quantile) 10-bin ECE for key factorial cells vs equal-width ECE.
# D. BCE_V0_none vs BCE_V0_iso per-cell AUC delta + unique-prediction counts
#    (verifies the isotonic tie-handling explanation).
# E. Decision-rule (r, c) grid extract from the released factorial summary.

from __future__ import annotations

import argparse
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from metrics import monitoring_topk_indices

from paths import (  # type: ignore
    DECISION_SUPPORT_DIR,
    FACTORIAL_PREDICTIONS_DIR,
    PREDICTIONS_DIR,
    REPO_ROOT,
    RESULTS_ROOT,
)

PRED_DIR = PREDICTIONS_DIR
FACT_PRED_DIR = FACTORIAL_PREDICTIONS_DIR
DS_SUMMARY = DECISION_SUPPORT_DIR / "summary.csv"
OUT_DIR = RESULTS_ROOT / "reanalysis_0612"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CSV = REPO_ROOT / "data" / "card_transaction_SSMD.csv"

SEEDS = [42, 52, 62]
STEPS = list(range(13))
K_FRACS = (0.05, 0.10)
MONTH_COLS = [
    f"delinq_{y * 100 + m}"
    for y in (2019, 2020, 2021)
    for m in range(1, 13)
    if 201901 <= y * 100 + m <= 202101
]
INITIAL_WINDOW = 12
RNG = np.random.default_rng(20260612)


# ---------------------------------------------------------------------------
# A. Top-k values incl. HistMean
# ---------------------------------------------------------------------------

def topk_metrics(
    score: np.ndarray, y: np.ndarray, is_a: np.ndarray, frac: float, orig_idx: np.ndarray,
) -> dict:
    top = monitoring_topk_indices(score, orig_idx, frac)
    y_pos = np.maximum(y, 0.0)
    total = float(y_pos.sum())
    a_total = float(y_pos[is_a].sum())
    captured = float(y_pos[top].sum())
    a_captured = float(y_pos[top][is_a[top]].sum())
    return {
        "captured": captured,
        "capture_share": captured / total if total > 0 else np.nan,
        "type_a_missed": a_total - a_captured,
    }


def build_cell_values() -> pd.DataFrame:
    panel = pd.read_csv(DATA_CSV, usecols=MONTH_COLS)
    monthly = panel[MONTH_COLS].fillna(0.0).to_numpy(dtype=float)

    rows = []
    for seed, step in itertools.product(SEEDS, STEPS):
        preds = {}
        for cfg in ("A_BCE_G0", "A_Focal_G0", "A_Focal_G2"):
            preds[cfg] = pd.read_parquet(PRED_DIR / f"seed_{seed}_step_{step:02d}_{cfg}.parquet")
        base = preds["A_BCE_G0"]
        idx = base["orig_idx"].to_numpy(dtype=int)
        y = base["y_amount"].to_numpy(dtype=float)
        is_a = base["type"].astype(str).to_numpy() == "A"
        month = str(base["month"].iloc[0])

        # HistMean on the identical held-out rows (experiments.py history_mean formula).
        t_target = INITIAL_WINDOW + step
        hist = monthly[idx][:, :t_target]
        pos = hist > 0
        p_hat = pos.mean(axis=1)
        pos_count = pos.sum(axis=1)
        mu_hat = np.divide(hist.sum(axis=1), pos_count,
                           out=np.zeros(len(idx)), where=pos_count > 0)
        scores = {"HistMean": p_hat * np.maximum(mu_hat, 0.0)}

        for cfg, pq in preds.items():
            # row alignment differs across config files; align on orig_idx
            pq = pq.set_index("orig_idx").loc[idx]
            assert np.allclose(pq["y_amount"].to_numpy(dtype=float), y)
            scores[cfg] = pq["eda_pred"].to_numpy(dtype=float)

        for cfg, sc in scores.items():
            for frac in K_FRACS:
                m = topk_metrics(sc, y, is_a, frac, idx)
                rows.append({"config": cfg, "seed": seed, "step": step,
                             "month": month, "k_frac": frac, **m})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Month-clustered inference
# ---------------------------------------------------------------------------

def signflip_p(deltas: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation test on the mean (2^n enumeration)."""
    n = len(deltas)
    obs = abs(deltas.mean())
    count = 0
    total = 2 ** n
    for mask in range(total):
        signs = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)])
        if abs((deltas * signs).mean()) >= obs - 1e-15:
            count += 1
    return count / total


def month_block_ci(deltas: np.ndarray, n_boot: int = 20000) -> tuple[float, float]:
    n = len(deltas)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = deltas[RNG.integers(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


COMPARISONS = [
    ("A_Focal_G0", "A_BCE_G0"),
    ("A_Focal_G2", "A_BCE_G0"),
    ("HistMean", "A_BCE_G0"),
    ("HistMean", "A_Focal_G0"),
    ("HistMean", "A_Focal_G2"),
]


def clustered_tests(cells: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cfg, anchor), frac, metric in itertools.product(
            COMPARISONS, K_FRACS, ("captured", "type_a_missed")):
        a = cells[(cells.config == cfg) & (cells.k_frac == frac)]
        b = cells[(cells.config == anchor) & (cells.k_frac == frac)]
        merged = a.merge(b, on=["seed", "step", "month"], suffixes=("_a", "_b"))
        if metric == "captured":
            merged["delta"] = merged["captured_a"] - merged["captured_b"]
            label = "captured_amount"
        else:  # benefit = reduction in missed Type A exposure
            merged["delta"] = merged["type_a_missed_b"] - merged["type_a_missed_a"]
            label = "type_a_missed_reduction"
        cell_mean = merged["delta"].mean()
        month_deltas = merged.groupby("month")["delta"].mean().to_numpy()
        lo, hi = month_block_ci(month_deltas)
        out.append({
            "config": cfg, "anchor": anchor, "k_frac": frac, "metric": label,
            "n_cells": len(merged), "n_months": len(month_deltas),
            "cell_mean_delta_krw": cell_mean,
            "month_mean_delta_krw": month_deltas.mean(),
            "month_ci_lo": lo, "month_ci_hi": hi,
            "p_signflip": signflip_p(month_deltas),
        })
    df = pd.DataFrame(out)
    df["p_signflip_holm"] = holm(df["p_signflip"].tolist())
    return df


# ---------------------------------------------------------------------------
# B. Early vs late window ordering
# ---------------------------------------------------------------------------

def early_late(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.copy()
    cells["window"] = np.where(cells.step <= 5, "202001-202006", "202007-202101")
    g = (cells.groupby(["window", "k_frac", "config"], as_index=False)
         .agg(captured_mean=("captured", "mean"),
              capture_share_mean=("capture_share", "mean"),
              type_a_missed_mean=("type_a_missed", "mean")))
    return g


# ---------------------------------------------------------------------------
# C/D. Factorial calibration cells: quantile ECE + AUC tie check
# ---------------------------------------------------------------------------

FACT_CONFIGS = ["BCE_V0_none", "BCE_V0_iso", "G20_V0_none", "G20_V0_iso",
                "G05_V0_none", "G05_V0_iso"]


def ece_equal_width(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece


def ece_equal_mass(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    qs = np.quantile(p, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    idx = np.clip(np.digitize(p, qs[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece


def factorial_calibration_checks() -> pd.DataFrame:
    rows = []
    for cfg in FACT_CONFIGS:
        for seed, step in itertools.product(SEEDS, STEPS):
            pq = pd.read_parquet(FACT_PRED_DIR / cfg / f"seed_{seed}_step_{step:02d}.parquet")
            p = pq["p_hat"].to_numpy(dtype=float)
            yb = pq["y_binary"].to_numpy(dtype=float)
            rows.append({
                "config": cfg, "seed": seed, "step": step,
                "auc": roc_auc_score(yb, p),
                "ece_width": ece_equal_width(p, yb),
                "ece_mass": ece_equal_mass(p, yb),
                "mean_p": p.mean(), "base_rate": yb.mean(),
                "n_unique_p": len(np.unique(p)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E. Decision-rule (r, c) grid extract
# ---------------------------------------------------------------------------

def rule_grid_extract() -> pd.DataFrame:
    s = pd.read_csv(DS_SUMMARY, low_memory=False)
    fr = s[s.source_table == "factorial_decision_rule"].dropna(axis=1, how="all")
    keep = ["G20_V0_none", "G20_V0_iso", "BCE_V0_none", "BCE_V0_iso",
            "G05_V0_none", "G05_V0_iso"]
    fr = fr[fr.config_id.isin(keep)]
    return fr[["config_id", "recovery_rate", "review_cost",
               "queue_frac_mean", "net_utility_mean"]].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Saved-prediction reanalysis; no model refits.")
    parser.add_argument(
        "--topk-only", action="store_true",
        help="Refresh Table A2 and dependent top-k summaries only.",
    )
    args = parser.parse_args(argv)
    print("== A. cell values (incl. HistMean recomputed) ==")
    cells = build_cell_values()
    cells.to_csv(OUT_DIR / "topk_cell_values.csv", index=False)
    chk = (cells.groupby(["config", "k_frac"], as_index=False)
           .agg(captured_B=("captured", lambda x: x.mean() / 1e9),
                share=("capture_share", "mean"),
                a_missed_B=("type_a_missed", lambda x: x.mean() / 1e9)))
    print(chk.to_string(index=False))

    print("\n== A2. month-clustered paired tests ==")
    tests = clustered_tests(cells)
    tests.to_csv(OUT_DIR / "month_clustered_tests.csv", index=False)
    print(tests.to_string(index=False))

    print("\n== B. early vs late window ==")
    el = early_late(cells)
    el.to_csv(OUT_DIR / "early_late_window.csv", index=False)
    print(el.to_string(index=False))

    if args.topk_only:
        return

    print("\n== C/D. factorial calibration checks ==")
    fc = factorial_calibration_checks()
    fc.to_csv(OUT_DIR / "factorial_calibration_checks.csv", index=False)
    agg = (fc.groupby("config", as_index=False)
           .agg(auc=("auc", "mean"), ece_width=("ece_width", "mean"),
                ece_mass=("ece_mass", "mean"), mean_p=("mean_p", "mean"),
                base_rate=("base_rate", "mean"), n_unique_p=("n_unique_p", "mean")))
    print(agg.to_string(index=False))
    none_iso = fc.pivot_table(index=["seed", "step"], columns="config", values="auc")
    d = (none_iso["BCE_V0_iso"] - none_iso["BCE_V0_none"])
    print(f"BCE iso-none AUC delta: mean={d.mean():.4f} sd={d.std():.4f} "
          f"min={d.min():.4f} max={d.max():.4f}")

    print("\n== E. decision-rule (r,c) grid ==")
    rg = rule_grid_extract()
    rg.to_csv(OUT_DIR / "rule_grid_extract.csv", index=False)
    print(rg.to_string(index=False))


if __name__ == "__main__":
    main()
