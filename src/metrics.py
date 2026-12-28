# Description: Computes classification, amount, and grouped evaluation metrics.
# Input: True labels, predicted probabilities, predicted amounts, and type labels.
# Output: Metric dictionaries used by experiment result tables.
from __future__ import annotations

import numpy as np

from data import TYPE_ORDER


def monitoring_topk_indices(
    score: np.ndarray, orig_idx: np.ndarray, frac: float,
) -> np.ndarray:
    """Table 4/A2/A4 queue: score descending, unique customer index ascending.

    Customer IDs, not input row order or outcomes, resolve boundary ties.
    This selector is specific to the fixed-capacity monitoring comparisons.
    """
    score = np.asarray(score, dtype=float)
    orig_idx = np.asarray(orig_idx)
    if score.ndim != 1 or orig_idx.ndim != 1 or len(score) != len(orig_idx):
        raise ValueError("score and orig_idx must be aligned one-dimensional arrays")
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    if not np.isfinite(score).all() or not np.isfinite(orig_idx).all():
        raise ValueError("score and orig_idx must be finite")
    if len(np.unique(orig_idx)) != len(orig_idx):
        raise ValueError("orig_idx must be unique within an evaluation")
    k = min(len(score), max(1, int(np.ceil(frac * len(score)))))
    return np.lexsort((orig_idx, -score))[:k]


def compute_all_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    top_k_frac: float = 0.05,
) -> dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        matthews_corrcoef,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    nan_dict = {k: np.nan for k in (
        "auc_roc", "pr_auc", "f1_opt", "mcc_opt", "brier", "ks_stat", "prec_k", "recall_k"
    )}
    if len(np.unique(y_true)) < 2 or y_true.sum() == 0:
        return nan_dict

    auc_roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks_stat = float(np.max(tpr - fpr))

    # Descriptive optimum on the evaluated labels, not a validation-selected
    # operating threshold. Table A7's globalval/thresh columns are separate.
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_arr = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = int(np.argmax(f1_arr))
    f1_opt = float(f1_arr[best_idx])
    best_thresh = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    y_pred_opt = (y_prob >= best_thresh).astype(int)
    mcc_opt = float(matthews_corrcoef(y_true, y_pred_opt))

    n = len(y_prob)
    k = max(1, int(top_k_frac * n))
    top_idx = np.argsort(y_prob)[::-1][:k]
    prec_k = float(y_true[top_idx].sum() / k)
    recall_k = float(y_true[top_idx].sum() / max(y_true.sum(), 1))

    return {
        "auc_roc": float(auc_roc),
        "pr_auc": float(pr_auc),
        "f1_opt": f1_opt,
        "mcc_opt": mcc_opt,
        "brier": float(brier),
        "ks_stat": ks_stat,
        "prec_k": prec_k,
        "recall_k": recall_k,
    }


def compute_tweedie_deviance(y_true: np.ndarray, y_pred: np.ndarray, p: float = 1.5) -> float:
    y_true = np.asarray(y_true, dtype=float)
    mu = np.maximum(np.asarray(y_pred, dtype=float), 1e-6)
    a = np.power(np.maximum(y_true, 0.0), 2 - p) / ((1 - p) * (2 - p))
    b = y_true * np.power(mu, 1 - p) / (1 - p)
    c = np.power(mu, 2 - p) / (2 - p)
    dev = 2 * (a - b + c)
    return float(np.mean(dev))


def compute_crps_discrete(p_hat: np.ndarray, mu_hat: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(p_hat, dtype=float)
    mu = np.asarray(mu_hat, dtype=float)
    y = np.asarray(y_true, dtype=float)
    valid = np.isfinite(p) & np.isfinite(mu) & np.isfinite(y)
    if valid.sum() == 0:
        return float("nan")
    p = np.clip(p[valid], 1e-7, 1 - 1e-7)
    mu = np.maximum(mu[valid], 0.0)
    y = y[valid]
    crps = (1.0 - p) * np.abs(y) + p * np.abs(mu - y) - p * (1.0 - p) * mu
    return float(np.mean(crps))


def compute_aw_auc(y_true_binary: np.ndarray, y_score: np.ndarray, amounts: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_true_binary, dtype=int)
    score = np.asarray(y_score, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    valid = np.isfinite(score) & np.isfinite(amounts)
    y = y[valid]
    score = score[valid]
    amounts = amounts[valid]

    if len(np.unique(y)) < 2:
        return float("nan")

    weights = np.where(y == 1, np.maximum(amounts, 0.0), 1.0)
    if weights[y == 1].sum() <= 0:
        return float("nan")

    try:
        return float(roc_auc_score(y, score, sample_weight=weights))
    except ValueError:
        return float("nan")


def compute_aw_auc_log(y_true_binary: np.ndarray, y_score: np.ndarray, amounts: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_true_binary, dtype=int)
    score = np.asarray(y_score, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    valid = np.isfinite(score) & np.isfinite(amounts)
    y = y[valid]
    score = score[valid]
    amounts = amounts[valid]

    if len(np.unique(y)) < 2:
        return float("nan")

    weights = np.where(y == 1, np.log1p(np.maximum(amounts, 0.0)), 1.0)
    if weights[y == 1].sum() <= 0:
        return float("nan")

    try:
        return float(roc_auc_score(y, score, sample_weight=weights))
    except ValueError:
        return float("nan")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def compute_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        errs.append(abs(acc - conf))
    if not errs:
        return float("nan")
    return float(np.max(errs))


def _compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def _compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.maximum(np.asarray(y_true, dtype=float), 0.0)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    diff = np.log1p(yp) - np.log1p(yt)
    return float(np.sqrt(np.mean(diff ** 2)))


def _compute_pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    loss = np.where(err >= 0, q * err, (q - 1.0) * err)
    return float(np.mean(loss))


def _compute_bias_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.mean(y_true))
    if denom <= 0:
        return float("nan")
    return float(np.mean(y_pred) / denom)


def _compute_mbe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_pred - y_true))


def _compute_capture_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_frac: float,
    orig_idx: np.ndarray | None = None,
) -> float:
    yt = np.asarray(y_true, dtype=float)
    score = np.asarray(y_score, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(score)
    yt = yt[valid]
    score = score[valid]
    if len(yt) == 0:
        return float("nan")
    total = float(np.sum(np.maximum(yt, 0.0)))
    if total <= 0:
        return float("nan")
    if orig_idx is not None:
        oi = np.asarray(orig_idx)[valid]
        top_idx = monitoring_topk_indices(score, oi, k_frac)
    else:
        k = max(1, int(np.ceil(k_frac * len(yt))))
        top_idx = np.argsort(score)[::-1][:k]
    captured = float(np.sum(np.maximum(yt[top_idx], 0.0)))
    return float(captured / total)


def compute_all_eda_metrics(
    p_hat: np.ndarray,
    mu_hat: np.ndarray,
    y_true_binary: np.ndarray,
    y_true_amount: np.ndarray,
    types: np.ndarray,
    orig_idx: np.ndarray | None = None,
) -> dict[str, float]:
    result: dict[str, float] = {}
    eda_pred = p_hat * mu_hat
    oi_arr = np.asarray(orig_idx) if orig_idx is not None else None

    cls_metrics = compute_all_classification_metrics(y_true_binary, p_hat)
    for key, value in cls_metrics.items():
        result[f"overall_{key}"] = value

    result["overall_tweedie_dev"] = compute_tweedie_deviance(y_true_amount, eda_pred, p=1.5)
    result["overall_rmse"] = float(np.sqrt(np.mean((y_true_amount - eda_pred) ** 2)))
    result["overall_mae"] = float(np.mean(np.abs(y_true_amount - eda_pred)))
    result["overall_wape"] = _compute_wape(y_true_amount, eda_pred)
    result["overall_rmsle"] = _compute_rmsle(y_true_amount, eda_pred)
    result["overall_pinball_q50"] = _compute_pinball(y_true_amount, eda_pred, 0.5)
    result["overall_pinball_q90"] = _compute_pinball(y_true_amount, eda_pred, 0.9)
    result["overall_bias_ratio"] = _compute_bias_ratio(y_true_amount, eda_pred)
    result["overall_mbe"] = _compute_mbe(y_true_amount, eda_pred)
    result["overall_capture_at_5"] = _compute_capture_at_k(y_true_amount, eda_pred, 0.05, orig_idx=oi_arr)
    result["overall_capture_at_10"] = _compute_capture_at_k(y_true_amount, eda_pred, 0.10, orig_idx=oi_arr)
    result["overall_crps"] = compute_crps_discrete(p_hat, mu_hat, y_true_amount)
    result["overall_aw_auc"] = compute_aw_auc(y_true_binary, p_hat, y_true_amount)
    result["overall_aw_auc_log"] = compute_aw_auc_log(y_true_binary, p_hat, y_true_amount)

    for t in TYPE_ORDER:
        mask = types == t
        n_t = int(mask.sum())
        if n_t < 5:
            for metric in (
                "auc_roc", "pr_auc", "f1_opt", "brier", "tweedie_dev", "rmse", "mae",
                "wape", "rmsle", "pinball_q50", "pinball_q90", "bias_ratio", "mbe",
                "capture_at_5", "capture_at_10", "crps", "aw_auc", "aw_auc_log"
            ):
                result[f"{t}_{metric}"] = np.nan
            continue

        y_bin_t = y_true_binary[mask]
        y_amt_t = y_true_amount[mask]
        p_t = p_hat[mask]
        mu_t = mu_hat[mask]
        eda_t = eda_pred[mask]

        if y_bin_t.sum() > 0 and y_bin_t.sum() < n_t:
            cls_t = compute_all_classification_metrics(y_bin_t, p_t)
            result[f"{t}_auc_roc"] = cls_t["auc_roc"]
            result[f"{t}_pr_auc"] = cls_t["pr_auc"]
            result[f"{t}_f1_opt"] = cls_t["f1_opt"]
            result[f"{t}_brier"] = cls_t["brier"]
        else:
            for key in ("auc_roc", "pr_auc", "f1_opt", "brier"):
                result[f"{t}_{key}"] = np.nan

        result[f"{t}_tweedie_dev"] = compute_tweedie_deviance(y_amt_t, eda_t, p=1.5)
        result[f"{t}_rmse"] = float(np.sqrt(np.mean((y_amt_t - eda_t) ** 2)))
        result[f"{t}_mae"] = float(np.mean(np.abs(y_amt_t - eda_t)))
        result[f"{t}_wape"] = _compute_wape(y_amt_t, eda_t)
        result[f"{t}_rmsle"] = _compute_rmsle(y_amt_t, eda_t)
        result[f"{t}_pinball_q50"] = _compute_pinball(y_amt_t, eda_t, 0.5)
        result[f"{t}_pinball_q90"] = _compute_pinball(y_amt_t, eda_t, 0.9)
        result[f"{t}_bias_ratio"] = _compute_bias_ratio(y_amt_t, eda_t)
        result[f"{t}_mbe"] = _compute_mbe(y_amt_t, eda_t)
        oi_t = oi_arr[mask] if oi_arr is not None else None
        result[f"{t}_capture_at_5"] = _compute_capture_at_k(y_amt_t, eda_t, 0.05, orig_idx=oi_t)
        result[f"{t}_capture_at_10"] = _compute_capture_at_k(y_amt_t, eda_t, 0.10, orig_idx=oi_t)
        result[f"{t}_crps"] = compute_crps_discrete(p_t, mu_t, y_amt_t)
        result[f"{t}_aw_auc"] = compute_aw_auc(y_bin_t, p_t, y_amt_t)
        result[f"{t}_aw_auc_log"] = compute_aw_auc_log(y_bin_t, p_t, y_amt_t)

    return result


def compute_one_stage_amount_metrics(
    amount_pred: np.ndarray,
    y_true_binary: np.ndarray,
    y_true_amount: np.ndarray,
    types: np.ndarray,
    orig_idx: np.ndarray | None = None,
) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    result: dict[str, float] = {}
    score = np.maximum(np.asarray(amount_pred, dtype=float), 0.0)
    oi_arr = np.asarray(orig_idx) if orig_idx is not None else None
    y_bin = np.asarray(y_true_binary, dtype=int)
    if len(np.unique(y_bin)) < 2 or y_bin.sum() == 0:
        result["overall_auc_roc"] = np.nan
        result["overall_pr_auc"] = np.nan
    else:
        result["overall_auc_roc"] = float(roc_auc_score(y_bin, score))
        result["overall_pr_auc"] = float(average_precision_score(y_bin, score))

    result["overall_tweedie_dev"] = compute_tweedie_deviance(y_true_amount, score, p=1.5)
    result["overall_rmse"] = float(np.sqrt(np.mean((y_true_amount - score) ** 2)))
    result["overall_mae"] = float(np.mean(np.abs(y_true_amount - score)))
    result["overall_wape"] = _compute_wape(y_true_amount, score)
    result["overall_capture_at_5"] = _compute_capture_at_k(y_true_amount, score, 0.05, orig_idx=oi_arr)
    result["overall_capture_at_10"] = _compute_capture_at_k(y_true_amount, score, 0.10, orig_idx=oi_arr)
    result["overall_aw_auc"] = compute_aw_auc(y_true_binary, score, y_true_amount)
    result["overall_aw_auc_log"] = compute_aw_auc_log(y_true_binary, score, y_true_amount)

    for t in TYPE_ORDER:
        mask = types == t
        n_t = int(mask.sum())
        if n_t < 5:
            for metric in (
                "auc_roc",
                "pr_auc",
                "f1_opt",
                "brier",
                "tweedie_dev",
                "rmse",
                "mae",
                "wape",
                "capture_at_5",
                "capture_at_10",
                "aw_auc",
                "aw_auc_log",
            ):
                result[f"{t}_{metric}"] = np.nan
            continue

        y_bin_t = y_true_binary[mask]
        y_amt_t = y_true_amount[mask]
        score_t = score[mask]

        if y_bin_t.sum() > 0 and y_bin_t.sum() < n_t:
            result[f"{t}_auc_roc"] = float(roc_auc_score(y_bin_t, score_t))
            result[f"{t}_pr_auc"] = float(average_precision_score(y_bin_t, score_t))
            result[f"{t}_f1_opt"] = np.nan
            result[f"{t}_brier"] = np.nan
        else:
            for key in ("auc_roc", "pr_auc", "f1_opt", "brier"):
                result[f"{t}_{key}"] = np.nan

        result[f"{t}_tweedie_dev"] = compute_tweedie_deviance(y_amt_t, score_t, p=1.5)
        result[f"{t}_rmse"] = float(np.sqrt(np.mean((y_amt_t - score_t) ** 2)))
        result[f"{t}_mae"] = float(np.mean(np.abs(y_amt_t - score_t)))
        result[f"{t}_wape"] = _compute_wape(y_amt_t, score_t)
        oi_t = oi_arr[mask] if oi_arr is not None else None
        result[f"{t}_capture_at_5"] = _compute_capture_at_k(y_amt_t, score_t, 0.05, orig_idx=oi_t)
        result[f"{t}_capture_at_10"] = _compute_capture_at_k(y_amt_t, score_t, 0.10, orig_idx=oi_t)
        result[f"{t}_aw_auc"] = compute_aw_auc(y_bin_t, score_t, y_amt_t)
        result[f"{t}_aw_auc_log"] = compute_aw_auc_log(y_bin_t, score_t, y_amt_t)

    return result


QUEUE_RECOVERY_RATE = 0.10
QUEUE_REVIEW_COST = 10_000.0
QUEUE_FRACTIONS = (0.05, 0.10)


def compute_queue_metrics(
    p_hat: np.ndarray,
    mu_hat: np.ndarray,
    y_true_amount: np.ndarray,
    types: np.ndarray,
    fractions: tuple[float, ...] = QUEUE_FRACTIONS,
    recovery_rate: float = QUEUE_RECOVERY_RATE,
    review_cost: float = QUEUE_REVIEW_COST,
    orig_idx: np.ndarray | None = None,
) -> dict[str, float]:
    """Top-k queue metrics plus the closed-form decision-rule queue on p*mu.

    The fixed top-k metrics match the manuscript's capacity-constrained scenario
    (descending score, ascending orig_idx tie-break via monitoring_topk_indices
    when orig_idx is supplied).
    The decision-rule queue includes accounts with r*p*mu >= c; its realized value
    depends on the score level, not only its ranking, so it is sensitive to
    occurrence-probability calibration.
    """
    score = np.asarray(p_hat, dtype=float) * np.asarray(mu_hat, dtype=float)
    y = np.asarray(y_true_amount, dtype=float)
    is_a = np.asarray(types) == "A"
    total_amt = float(y.sum())
    total_a_amt = float(y[is_a].sum())
    order = None if orig_idx is not None else np.argsort(-score, kind="stable")

    out: dict[str, float] = {}
    for frac in fractions:
        tag = f"{int(frac * 100)}"
        if orig_idx is not None:
            top = monitoring_topk_indices(score, np.asarray(orig_idx), frac)
            k = int(len(top))
        else:
            k = max(1, int(round(frac * len(y))))
            top = order[:k]
        in_top = np.zeros(len(y), dtype=bool)
        in_top[top] = True
        captured = float(y[in_top].sum())
        a_captured = float(y[in_top & is_a].sum())
        out[f"q{tag}_captured_amt"] = captured
        out[f"q{tag}_capture_share"] = captured / total_amt if total_amt > 0 else np.nan
        out[f"q{tag}_typea_captured_amt"] = a_captured
        out[f"q{tag}_typea_missed_amt"] = total_a_amt - a_captured
        out[f"q{tag}_net_utility"] = recovery_rate * captured - review_cost * k
        out[f"q{tag}_breakeven_cost"] = recovery_rate * captured / k if k > 0 else np.nan

    sel = score >= review_cost / recovery_rate
    k_rule = int(sel.sum())
    rule_captured = float(y[sel].sum())
    out["rule_queue_frac"] = k_rule / len(y) if len(y) else np.nan
    out["rule_net_utility"] = recovery_rate * rule_captured - review_cost * k_rule
    out["rule_typea_missed_amt"] = total_a_amt - float(y[sel & is_a].sum())
    return out
