# Description: Loads the analysis-ready panel and builds shared features, targets, and splits.
# Input: data/card_transaction_SSMD.csv or an equivalent analysis-ready panel.
# Output: Normalized data frames, target arrays, type labels, and deterministic split IDs.
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from paths import resolve_panel_path

ID_COLS = ["account_id", "member_id"]
DEMO_COLS = ["age_band", "sex_code"]

MONTH_COLS = [
    str(y * 100 + m)
    for y in [2019, 2020, 2021]
    for m in range(1, 13)
    if 201901 <= y * 100 + m <= 202101
]

EXTERNAL_COLS = [f"cb_flag_{i}" for i in range(1, 8)]
PUBLIC_MONTH_COLS = [f"delinq_{month}" for month in MONTH_COLS]

ZONE_1 = MONTH_COLS[:12]
ZONE_2 = MONTH_COLS[12:]
INITIAL_WINDOW = 12
EXTERNAL_SNAPSHOT_IDX = 12
RANDOM_STATE = 42
TYPE_ORDER = ["A", "B", "C", "D"]
TYPE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}
TYPE_TO_INT = TYPE_MAP.copy()


def normalize_panel_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename: dict[str, str] = {}
    for month, public_month in zip(MONTH_COLS, PUBLIC_MONTH_COLS):
        if public_month in df.columns and month not in df.columns:
            rename[public_month] = month

    out = df.rename(columns=rename)
    missing = [col for col in [*MONTH_COLS, *EXTERNAL_COLS] if col not in out.columns]
    if missing:
        raise ValueError(
            "Panel data is missing required analysis-ready columns: "
            + ", ".join(missing[:10])
            + ("..." if len(missing) > 10 else "")
        )
    return out


def load_panel_data(data_path: str | Path | None = None) -> pd.DataFrame:
    return normalize_panel_columns(pd.read_csv(resolve_panel_path(data_path)))


def classify_types(df: pd.DataFrame, window_cols: list[str] | None = None) -> pd.Series:
    if window_cols is None:
        window_cols = ZONE_1

    monthly = df[window_cols].fillna(0).to_numpy()
    has_history = (monthly > 0).any(axis=1)

    external = df[EXTERNAL_COLS].fillna(0).to_numpy()
    has_external = (external > 0).any(axis=1)

    types = pd.Series("D", index=df.index, dtype=str)
    types[has_history & ~has_external] = "A"
    types[~has_history & has_external] = "B"
    types[has_history & has_external] = "C"
    return types


def build_raw_features(df: pd.DataFrame, t_end: int) -> pd.DataFrame:
    cols = MONTH_COLS[:t_end]
    out = df[cols].fillna(0).copy()
    out.columns = [f"m_{c}" for c in cols]
    return out


def build_features_with_decay(
    df: pd.DataFrame,
    t_end: int,
    decay_type: str = "exponential",
    decay_lambda: float = 0.1,
) -> pd.DataFrame:
    cols = MONTH_COLS[:t_end]
    out = df[cols].fillna(0).copy()
    distances = np.arange(t_end - 1, -1, -1, dtype=float)
    if decay_type == "exponential":
        weights = np.exp(-decay_lambda * distances)
    elif decay_type == "linear":
        weights = np.maximum(0.0, 1.0 - decay_lambda * distances)
    else:
        raise ValueError(f"Unsupported decay_type={decay_type!r}")
    out = out * weights
    out.columns = [f"m_{c}" for c in cols]
    return out


def _longest_run(condition_row: np.ndarray) -> int:
    best = 0
    cur = 0
    for v in condition_row:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def build_derived_features(monthly: np.ndarray, t_target: int) -> tuple[np.ndarray, list[str]]:
    """Sixteen derived time-series summaries of the raw monthly window.

    Used only by the factorial sensitivity bundle; deterministic transforms of the
    in-window history with no look-ahead.
    """
    if monthly.ndim != 2 or monthly.shape[1] != t_target:
        raise ValueError(f"monthly shape {monthly.shape} does not match t_target={t_target}")
    n, w = monthly.shape

    nonzero_mask = monthly > 0
    nonzero_count = nonzero_mask.sum(axis=1).astype(np.float32)
    active_density = (nonzero_count / max(w, 1)).astype(np.float32)
    pos_max = monthly.max(axis=1).astype(np.float32)
    pos_sum = monthly.sum(axis=1)
    pos_mean_nonzero = np.divide(
        pos_sum, np.maximum(nonzero_count, 1.0),
        out=np.zeros(n, dtype=np.float32), where=nonzero_count > 0,
    ).astype(np.float32)

    pos_std = np.zeros(n, dtype=np.float32)
    for i in range(n):
        vals = monthly[i, nonzero_mask[i]]
        if vals.size >= 2:
            pos_std[i] = float(vals.std())

    idx_col = np.arange(w)[None, :]
    last_nz = np.where(nonzero_mask, idx_col, -1).max(axis=1)
    first_nz = np.where(nonzero_mask, idx_col, w).min(axis=1)
    last_nz_recency = np.where(last_nz >= 0, (w - 1 - last_nz) / max(w, 1), 1.0).astype(np.float32)
    first_nz_position = np.where(first_nz < w, first_nz / max(w, 1), 1.0).astype(np.float32)

    longest_zero = np.zeros(n, dtype=np.float32)
    longest_nonzero = np.zeros(n, dtype=np.float32)
    for i in range(n):
        row = nonzero_mask[i]
        longest_zero[i] = float(_longest_run(~row))
        longest_nonzero[i] = float(_longest_run(row))

    log1p_total = np.log1p(pos_sum.astype(float)).astype(np.float32)
    log1p_max = np.log1p(pos_max.astype(float)).astype(np.float32)

    recent_w = max(1, min(3, w))
    distant_w = max(0, w - recent_w)
    recent_mean = monthly[:, w - recent_w:].mean(axis=1)
    distant_mean = monthly[:, :distant_w].mean(axis=1) if distant_w > 0 else np.zeros(n)
    log_recent = np.log1p(recent_mean).astype(np.float32)
    log_distant = np.log1p(distant_mean).astype(np.float32)
    recent_vs_distant = (log_recent - log_distant).astype(np.float32)

    log_monthly = np.log1p(monthly.astype(float))
    t = np.arange(w, dtype=float)
    t_centered = t - t.mean()
    denom = float((t_centered ** 2).sum())
    trend_slope = (
        (log_monthly @ t_centered / denom).astype(np.float32)
        if denom > 0 else np.zeros(n, dtype=np.float32)
    )

    half = w // 2
    if half > 0 and w - half > 0:
        momentum = (
            log_monthly[:, half:].mean(axis=1) - log_monthly[:, :half].mean(axis=1)
        ).astype(np.float32)
    else:
        momentum = np.zeros(n, dtype=np.float32)

    columns = [
        "f_nonzero_count", "f_active_density", "f_log1p_max", "f_log1p_mean_nonzero",
        "f_log1p_std_nonzero", "f_last_nz_recency", "f_first_nz_position",
        "f_longest_zero_run", "f_longest_nonzero_run", "f_log1p_total", "f_log1p_pos_max",
        "f_recent3_log1p_mean", "f_distant_log1p_mean", "f_recent_vs_distant",
        "f_trend_slope", "f_momentum",
    ]
    matrix = np.column_stack([
        nonzero_count, active_density,
        np.log1p(pos_max.astype(float)).astype(np.float32),
        np.log1p(pos_mean_nonzero.astype(float)).astype(np.float32),
        np.log1p(pos_std.astype(float)).astype(np.float32),
        last_nz_recency, first_nz_position, longest_zero, longest_nonzero,
        log1p_total, log1p_max, log_recent, log_distant, recent_vs_distant,
        trend_slope, momentum,
    ]).astype(np.float32)
    return matrix, columns


def build_cb_flag_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Static external adverse-signal flags as predictors (factorial policy stress test)."""
    flags = df[EXTERNAL_COLS].fillna(0).to_numpy(dtype=np.float32, copy=False)
    cb6 = flags[:, :6]
    cb7_log = np.log1p(np.maximum(flags[:, 6], 0.0)).astype(np.float32)
    cb6_count = cb6.sum(axis=1).astype(np.float32)
    cb_any = (flags.sum(axis=1) > 0).astype(np.float32)
    matrix = np.column_stack([
        cb6, cb7_log.reshape(-1, 1), cb6_count.reshape(-1, 1), cb_any.reshape(-1, 1),
    ]).astype(np.float32)
    columns = (
        [f"cb_flag_{i}" for i in range(1, 7)]
        + ["f_cb_flag_7_log1p", "f_cb_flag_count6", "f_cb_any"]
    )
    return matrix, columns


FACTORIAL_FEATURE_SETS = ("V0", "V3", "V1", "V2")


def build_factorial_features(
    df: pd.DataFrame, t_target: int, feature_set: str
) -> tuple[np.ndarray, list[str]]:
    """Factorial enrichment levels: V0 raw | V3 raw+flags | V1 raw+derived | V2 both."""
    if feature_set not in FACTORIAL_FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}")
    raw_cols = MONTH_COLS[:t_target]
    monthly = df[raw_cols].fillna(0).to_numpy(dtype=np.float32, copy=False)
    names = [f"m_{c}" for c in raw_cols]
    blocks = [monthly]
    if feature_set in ("V1", "V2"):
        derived, derived_names = build_derived_features(monthly, t_target)
        blocks.append(derived)
        names = names + derived_names
    if feature_set in ("V3", "V2"):
        flag_mat, flag_names = build_cb_flag_features(df)
        blocks.append(flag_mat)
        names = names + flag_names
    matrix = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
    return matrix.astype(np.float32, copy=False), names


def build_target(df: pd.DataFrame, t_target: int) -> np.ndarray:
    return (df[MONTH_COLS[t_target]].fillna(0) > 0).astype(int).to_numpy()


def build_regression_target(df: pd.DataFrame, t_target: int) -> np.ndarray:
    return df[MONTH_COLS[t_target]].fillna(0).astype(float).to_numpy()


def rolling_split(
    n: int,
    rng: np.random.RandomState,
    train_ratio: float = 0.8,
    stratify_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    if n <= 1:
        return idx, np.array([], dtype=int)

    if stratify_labels is None:
        rng.shuffle(idx)
        n_train = int(train_ratio * n)
        n_train = max(1, min(n_train, n - 1))
        return idx[:n_train], idx[n_train:]

    y = np.asarray(stratify_labels)
    if len(y) != n:
        raise ValueError("stratify_labels length must match n")

    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        if len(cls_idx) == 0:
            continue
        rng.shuffle(cls_idx)
        if len(cls_idx) == 1:
            n_train_cls = 1
        else:
            n_train_cls = int(train_ratio * len(cls_idx))
            n_train_cls = max(1, min(n_train_cls, len(cls_idx) - 1))
        train_parts.append(cls_idx[:n_train_cls])
        test_parts.append(cls_idx[n_train_cls:])

    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=int)
    test_idx = np.concatenate(test_parts) if test_parts else np.array([], dtype=int)

    if len(test_idx) == 0 and len(train_idx) > 1:
        rng.shuffle(train_idx)
        test_idx = train_idx[-1:]
        train_idx = train_idx[:-1]
    if len(train_idx) == 0 and len(test_idx) > 1:
        rng.shuffle(test_idx)
        train_idx = test_idx[:1]
        test_idx = test_idx[1:]

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def make_split_id(seed: int, step: int) -> str:
    return f"seed_{int(seed)}_step_{int(step):02d}"


def index_hash(indices: np.ndarray) -> str:
    arr = np.sort(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def build_shared_split_map(
    n_rows: int,
    seeds: list[int],
    step_indices: list[int],
    y_by_step: dict[int, np.ndarray],
    train_ratio: float = 0.8,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    split_map: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for seed in seeds:
        rng = np.random.RandomState(int(seed))
        for step in step_indices:
            split_map[(int(seed), int(step))] = rolling_split(
                n_rows,
                rng,
                train_ratio=train_ratio,
                stratify_labels=y_by_step[int(step)],
            )
    return split_map


def compute_group_weights(types_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    n = len(types_train)
    w = np.ones(n, dtype=float)
    for t in TYPE_ORDER:
        mask = types_train == t
        nt = int(mask.sum())
        if nt > 0:
            w[mask] *= n / (len(TYPE_ORDER) * nt)
    pos_rate = max(float(np.mean(y_train)), 1e-8)
    w = np.where(y_train == 1, w / pos_rate, w / (1.0 - pos_rate))
    w /= w.mean()
    return w
