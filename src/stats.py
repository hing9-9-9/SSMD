# Description: Provides bootstrap, sign-flip, and multiplicity-adjustment utilities.
# Input: Paired numeric arrays and tabular p-value outputs.
# Output: Statistical test dictionaries and adjusted p-value columns.
from __future__ import annotations

import numpy as np
import pandas as pd

from data import RANDOM_STATE


def paired_bootstrap_test(
    a: np.ndarray,
    b: np.ndarray,
    n_bootstrap: int = 10_000,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if len(a) < 2:
        return {
            "delta": np.nan,
            "p_value": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n": int(len(a)),
        }

    rng = np.random.RandomState(random_state)
    n = len(a)
    idx = np.arange(n)
    boot = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        sample = rng.choice(idx, size=n, replace=True)
        boot[i] = float(np.mean(b[sample] - a[sample]))

    delta = float(np.mean(b - a))
    ci_lower = float(np.percentile(boot, 2.5))
    ci_upper = float(np.percentile(boot, 97.5))
    p_lo = float(np.mean(boot <= 0.0))
    p_hi = float(np.mean(boot >= 0.0))
    p_val = float(2.0 * min(p_lo, p_hi))
    return {
        "delta": delta,
        "p_value": min(1.0, p_val),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n": int(n),
    }


def paired_signflip_test(
    a: np.ndarray,
    b: np.ndarray,
    random_state: int = RANDOM_STATE,
    n_mc: int = 200_000,
) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = (b - a)[mask]
    n = len(d)
    if n == 0:
        return np.nan

    obs = float(np.mean(d))
    abs_d = np.abs(d)

    if n <= 16:
        total = 1 << n
        count = 0
        for bits in range(total):
            signs = np.ones(n, dtype=float)
            for i in range(n):
                if (bits >> i) & 1:
                    signs[i] = -1.0
            stat = float(np.mean(signs * abs_d))
            if abs(stat) >= abs(obs):
                count += 1
        return float((count + 1) / (total + 1))

    rng = np.random.RandomState(random_state)
    count = 0
    for _ in range(n_mc):
        signs = rng.choice([-1.0, 1.0], size=n)
        stat = float(np.mean(signs * abs_d))
        if abs(stat) >= abs(obs):
            count += 1
    return float((count + 1) / (n_mc + 1))


def format_pvalue_report(p: float) -> str:
    if not np.isfinite(p):
        return "nan"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def adjust_pvalues_holm(pvals: np.ndarray | pd.Series) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return out

    pv = p[mask]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]

    factors = np.arange(m, 0, -1, dtype=float)
    raw = ranked * factors
    adj_ranked = np.maximum.accumulate(raw)
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)

    adj = np.empty_like(adj_ranked)
    adj[order] = adj_ranked
    out[mask] = adj
    return out


def adjust_pvalues_bh(pvals: np.ndarray | pd.Series) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return out

    pv = p[mask]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]

    ranks = np.arange(1, m + 1, dtype=float)
    raw = ranked * (m / ranks)
    adj_ranked = np.minimum.accumulate(raw[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)

    adj = np.empty_like(adj_ranked)
    adj[order] = adj_ranked
    out[mask] = adj
    return out


def add_multiplicity_columns(df: pd.DataFrame, raw_p_col: str, prefix: str) -> pd.DataFrame:
    out = df.copy()
    if raw_p_col not in out.columns:
        out[f"{prefix}_holm"] = np.nan
        out[f"{prefix}_bh"] = np.nan
        out[f"{prefix}_holm_report"] = "nan"
        out[f"{prefix}_bh_report"] = "nan"
        return out

    raw = pd.to_numeric(out[raw_p_col], errors="coerce").to_numpy(dtype=float)
    out[f"{prefix}_holm"] = adjust_pvalues_holm(raw)
    out[f"{prefix}_bh"] = adjust_pvalues_bh(raw)
    out[f"{prefix}_holm_report"] = out[f"{prefix}_holm"].apply(format_pvalue_report)
    out[f"{prefix}_bh_report"] = out[f"{prefix}_bh"].apply(format_pvalue_report)
    return out


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.RandomState(seed)
    idx = np.arange(len(arr))
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(idx, size=len(arr), replace=True)
        boot[i] = float(np.mean(arr[sample]))
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def bootstrap_rmse_ci(sq_err: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    arr = np.asarray(sq_err, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        val = float(np.sqrt(arr[0]))
        return val, val
    rng = np.random.RandomState(seed)
    idx = np.arange(len(arr))
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(idx, size=len(arr), replace=True)
        boot[i] = float(np.sqrt(np.mean(arr[sample])))
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def bootstrap_delta(low_vals: np.ndarray, high_vals: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    low = np.asarray(low_vals, dtype=float)
    high = np.asarray(high_vals, dtype=float)
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    if len(low) == 0 or len(high) == 0:
        return {
            "delta": np.nan,
            "p_value": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n_low": int(len(low)),
            "n_high": int(len(high)),
        }

    rng = np.random.RandomState(seed)
    idx_low = np.arange(len(low))
    idx_high = np.arange(len(high))
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        s_low = rng.choice(idx_low, size=len(low), replace=True)
        s_high = rng.choice(idx_high, size=len(high), replace=True)
        boot[i] = float(np.mean(high[s_high]) - np.mean(low[s_low]))
    p_lo = float(np.mean(boot <= 0.0))
    p_hi = float(np.mean(boot >= 0.0))
    return {
        "delta": float(np.mean(high) - np.mean(low)),
        "p_value": min(1.0, 2.0 * min(p_lo, p_hi)),
        "ci_lower": float(np.percentile(boot, 2.5)),
        "ci_upper": float(np.percentile(boot, 97.5)),
        "n_low": int(len(low)),
        "n_high": int(len(high)),
    }
