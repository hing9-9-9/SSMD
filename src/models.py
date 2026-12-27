# Description: Trains and scores tabular model architectures and baseline learners.
# Input: Feature matrices, binary targets, amount targets, and type labels.
# Output: Predicted probabilities, predicted amounts, and threshold metrics.
from __future__ import annotations

import warnings
from copy import deepcopy

import lightgbm as lgb
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from data import RANDOM_STATE, TYPE_MAP, TYPE_ORDER, compute_group_weights, rolling_split


FOCAL_GAMMA = 2.0

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "verbosity": -1,
    "num_leaves": 31,
    "max_depth": 5,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced",
}

LGBM_REG_PARAMS = {
    "objective": "huber",
    "metric": "mae",
    "verbosity": -1,
    "num_leaves": 31,
    "max_depth": 5,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "alpha": 0.9,
}

LGBM_REG_COMMON_PARAMS = {
    "verbosity": -1,
    "num_leaves": 31,
    "max_depth": 5,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _labels_and_raw_pred(first, second) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(second, "get_label"):
        return np.asarray(second.get_label(), dtype=float), np.asarray(first, dtype=float)
    return np.asarray(first, dtype=float), np.asarray(second, dtype=float)


def _as_float32(x) -> np.ndarray:
    if hasattr(x, "to_numpy"):
        return x.to_numpy(dtype=np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def focal_objective(gamma: float = FOCAL_GAMMA, exact_gradient: bool = False):
    """Custom LightGBM occurrence objective for focal-style training.

    When ``exact_gradient=False`` (default), uses focal-style gradient reweighting
    ``g_current = (p - y) * (1 - q)^gamma`` with ``h_proxy = max(p * (1 - p), 1e-6)``.
    When ``exact_gradient=True``, uses the exact first derivative of the focal loss
    ``g_exact = (p - y) * (1 - q)^(gamma - 1) * [(1 - q) - gamma * q * log(q)]``
    with the same positive Hessian approximation ``h_proxy``.
    Both modes keep custom occurrence gradients unweighted (no sample-weight scaling).
    """
    def _obj(first, second):
        y, raw_pred = _labels_and_raw_pred(first, second)
        p = np.clip(_sigmoid(raw_pred), 1e-7, 1.0 - 1e-7)
        if exact_gradient:
            q = y * p + (1.0 - y) * (1.0 - p)
            grad = (p - y) * ((1.0 - q) ** (gamma - 1.0)) * ((1.0 - q) - gamma * q * np.log(q))
        else:
            grad = (p - y) * ((1.0 - p) ** gamma * y + p**gamma * (1.0 - y))
        hess = np.maximum(p * (1.0 - p), 1e-6)
        return grad, hess

    return _obj


def focal_eval(gamma: float = FOCAL_GAMMA):
    def _eval(first, second):
        y, raw_pred = _labels_and_raw_pred(first, second)
        p = np.clip(_sigmoid(raw_pred), 1e-7, 1.0 - 1e-7)
        loss = -(
            y * ((1.0 - p) ** gamma) * np.log(p)
            + (1.0 - y) * (p**gamma) * np.log(1.0 - p)
        )
        return "focal_loss", float(np.mean(loss)), False

    return _eval


def add_type_feature(X: np.ndarray, types: np.ndarray) -> np.ndarray:
    type_col = np.array([TYPE_MAP[t] for t in types], dtype=np.float32).reshape(-1, 1)
    return np.hstack([X, type_col])


def get_sample_weights(group_level: int, types_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    if group_level == 0:
        pos_rate = max(float(np.mean(y_tr)), 1e-8)
        w = np.where(y_tr == 1, 1.0 / pos_rate, 1.0 / (1.0 - pos_rate))
        w /= w.mean()
        return w
    return compute_group_weights(types_tr, y_tr)


def predict_lgbm_probability(booster, X: np.ndarray, use_focal: bool) -> np.ndarray:
    pred = booster.predict(X)
    prob = _sigmoid(pred) if use_focal else np.asarray(pred, dtype=float)
    return np.clip(prob, 1e-7, 1 - 1e-7)


def fit_probability_calibrators(z_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Fit isotonic (on sigmoid probabilities) and Platt (on the raw margin) calibrators.

    The supplied validation outcomes retain their observed distribution: neither
    class nor Type weights are passed to these fits. Class weighting and the
    focal objective can distort occurrence probabilities before calibration.
    In the main factorial evaluation, this is the target-month inner fold also
    used for early stopping. The caller determines the outcome time window.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    out: dict = {"iso": None, "platt": None}
    if len(y_val) < 100 or y_val.sum() < 10 or y_val.sum() == len(y_val):
        return out

    p_val = np.clip(_sigmoid(np.asarray(z_val, dtype=float)), 1e-7, 1.0 - 1e-7)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_val, y_val)
    out["iso"] = iso

    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(np.asarray(z_val, dtype=float).reshape(-1, 1), y_val)
    out["platt"] = platt
    return out


def apply_probability_calibration(z_te: np.ndarray, method: str, calibrators: dict) -> np.ndarray:
    """Apply a fitted calibrator to raw focal margins; monotone, so ranking is preserved."""
    z_te = np.asarray(z_te, dtype=float)
    p_raw = np.clip(_sigmoid(z_te), 1e-7, 1.0 - 1e-7)
    if method == "none":
        return p_raw
    if method == "iso":
        model = calibrators.get("iso")
        if model is None:
            return p_raw
        return np.clip(np.asarray(model.predict(p_raw), dtype=float), 1e-7, 1.0 - 1e-7)
    if method == "platt":
        model = calibrators.get("platt")
        if model is None:
            return p_raw
        return np.clip(model.predict_proba(z_te.reshape(-1, 1))[:, 1], 1e-7, 1.0 - 1e-7)
    raise ValueError(f"Unknown calibration method {method!r}")


def train_lgbm_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weight: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    use_focal: bool = True,
    seed: int = RANDOM_STATE,
    focal_gamma: float = FOCAL_GAMMA,
    exact_focal_gradient: bool = False,
):
    params = deepcopy(LGBM_PARAMS)
    if use_focal:
        params = {k: v for k, v in params.items() if k not in ("objective", "metric", "n_estimators", "class_weight")}
        params["objective"] = focal_objective(focal_gamma, exact_gradient=exact_focal_gradient)
        feval = focal_eval(focal_gamma)
    else:
        params = {k: v for k, v in params.items() if k not in ("n_estimators", "class_weight")}
        params["objective"] = "binary"
        params["metric"] = "binary_logloss"
        feval = None

    params["verbose"] = -1
    params["seed"] = int(seed)
    params["random_state"] = int(seed)
    num_round = int(LGBM_PARAMS.get("n_estimators", 200))

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=sample_weight)
    train_kwargs = {
        "params": params,
        "train_set": dtrain,
        "num_boost_round": num_round,
        "callbacks": [lgb.log_evaluation(-1)],
    }
    if feval is not None:
        train_kwargs["feval"] = feval

    has_val = (
        X_val is not None
        and y_val is not None
        and len(y_val) > 0
        and y_val.sum() > 0
        and y_val.sum() < len(y_val)
    )
    if has_val:
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        train_kwargs["valid_sets"] = [dval]
        train_kwargs["callbacks"] = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)]
    return lgb.train(**train_kwargs)


def train_lgbm_regressor(
    X_pos: np.ndarray,
    y_amt_pos: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seed: int = RANDOM_STATE,
):
    params = deepcopy(LGBM_REG_PARAMS)
    params.pop("class_weight", None)
    params["random_state"] = int(seed)
    model = lgb.LGBMRegressor(**params)
    model.fit(X_pos, y_amt_pos, sample_weight=sample_weight)
    return model


def train_lgbm_amount_model(
    X_tr: np.ndarray,
    y_amt: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seed: int = RANDOM_STATE,
    objective: str = "huber",
    target_transform: str = "identity",
    tweedie_variance_power: float = 1.5,
):
    params = deepcopy(LGBM_REG_COMMON_PARAMS)
    params["random_state"] = int(seed)
    params["seed"] = int(seed)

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
        raise ValueError(f"Unsupported regression objective={objective!r}")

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


def predict_lgbm_amount_model(fitted, X_te: np.ndarray) -> np.ndarray:
    """Back-transform the fitted amount score using the original clipping rule.

    Huber fitting on log1p amounts followed by expm1 does not generally recover
    the conditional arithmetic mean. No retransformation correction is applied;
    its product with occurrence probability is a prioritization score.
    """
    pred = np.asarray(fitted["model"].predict(X_te), dtype=float)
    target_transform = fitted.get("target_transform", "identity")
    if target_transform == "log1p":
        log_upper = float(fitted.get("log_upper", np.nan))
        if np.isfinite(log_upper):
            pred = np.clip(pred, 0.0, log_upper)
        pred = np.expm1(pred)
    return np.maximum(pred, 0.0)


def predict_history_positive_mean(history_features: np.ndarray) -> np.ndarray:
    hist = np.maximum(np.asarray(history_features, dtype=float), 0.0)
    if hist.ndim != 2:
        raise ValueError("history_features must be a 2D matrix.")
    if hist.shape[1] == 0:
        return np.zeros(hist.shape[0], dtype=float)
    positive = hist > 0
    pos_sum = hist.sum(axis=1)
    pos_count = positive.sum(axis=1)
    return np.divide(pos_sum, pos_count, out=np.zeros(hist.shape[0], dtype=float), where=pos_count > 0)


def _fit_predict_severity_head(
    X_fit: np.ndarray,
    y_fit_amt: np.ndarray,
    X_apply: np.ndarray,
    sample_weight: np.ndarray | None,
    seed: int,
    severity_head: str,
) -> np.ndarray:
    if severity_head == "raw_huber":
        reg = train_lgbm_regressor(X_fit, y_fit_amt, sample_weight, seed=seed)
        return np.maximum(reg.predict(X_apply), 0.0)
    if severity_head == "log_huber":
        reg = train_lgbm_amount_model(
            X_fit,
            y_fit_amt,
            sample_weight=sample_weight,
            seed=seed,
            objective="huber",
            target_transform="log1p",
        )
        return predict_lgbm_amount_model(reg, X_apply)
    if severity_head == "tweedie":
        reg = train_lgbm_amount_model(
            X_fit,
            y_fit_amt,
            sample_weight=sample_weight,
            seed=seed,
            objective="tweedie",
            target_transform="identity",
            tweedie_variance_power=1.5,
        )
        return predict_lgbm_amount_model(reg, X_apply)
    raise ValueError(f"Unsupported severity_head={severity_head!r}")


def find_optimal_threshold_global(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-10)
    best = int(np.argmax(f1))
    return float(thr[best]) if best < len(thr) else 0.5


def find_optimal_threshold_per_type(y_true: np.ndarray, y_prob: np.ndarray, types: np.ndarray) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for t in TYPE_ORDER:
        mask = types == t
        if mask.sum() < 5 or y_true[mask].sum() == 0:
            thresholds[t] = 0.5
            continue
        thresholds[t] = find_optimal_threshold_global(y_true[mask], y_prob[mask])
    return thresholds


def evaluate_global_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    types: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = (np.asarray(y_prob, dtype=float) >= float(threshold)).astype(int)

    result: dict[str, float] = {
        "overall_f1_globalval": float(f1_score(y_true, y_pred, zero_division=0))
    }
    if y_pred.sum() in (0, len(y_pred)):
        result["overall_mcc_globalval"] = np.nan
    else:
        result["overall_mcc_globalval"] = float(matthews_corrcoef(y_true, y_pred))

    for t in TYPE_ORDER:
        mask = types == t
        if mask.sum() < 5:
            result[f"{t}_f1_globalval"] = np.nan
            result[f"{t}_mcc_globalval"] = np.nan
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        result[f"{t}_f1_globalval"] = float(f1_score(yt, yp, zero_division=0))
        if yp.sum() in (0, len(yp)):
            result[f"{t}_mcc_globalval"] = np.nan
        else:
            result[f"{t}_mcc_globalval"] = float(matthews_corrcoef(yt, yp))
    return result


def evaluate_per_type_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    types: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, float]:
    y_pred = np.zeros_like(y_true, dtype=int)
    for t in TYPE_ORDER:
        mask = types == t
        thr = float(thresholds.get(t, 0.5))
        y_pred[mask] = (y_prob[mask] >= thr).astype(int)

    result: dict[str, float] = {
        "overall_f1_thresh": float(f1_score(y_true, y_pred, zero_division=0))
    }
    if y_pred.sum() in (0, len(y_pred)):
        result["overall_mcc_thresh"] = np.nan
    else:
        result["overall_mcc_thresh"] = float(matthews_corrcoef(y_true, y_pred))

    for t in TYPE_ORDER:
        mask = types == t
        if mask.sum() < 5:
            result[f"{t}_f1_thresh"] = np.nan
            result[f"{t}_mcc_thresh"] = np.nan
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        result[f"{t}_f1_thresh"] = float(f1_score(yt, yp, zero_division=0))
        if yp.sum() in (0, len(yp)):
            result[f"{t}_mcc_thresh"] = np.nan
        else:
            result[f"{t}_mcc_thresh"] = float(matthews_corrcoef(yt, yp))
    return result


def platt_scale_per_type(
    y_true: np.ndarray,
    y_prob_fit: np.ndarray,
    types_fit: np.ndarray,
    types_apply: np.ndarray,
    y_prob_apply: np.ndarray,
) -> np.ndarray:
    calibrated = np.asarray(y_prob_apply, dtype=float).copy()
    for t in TYPE_ORDER:
        fit_mask = types_fit == t
        apply_mask = types_apply == t
        if fit_mask.sum() < 10 or y_true[fit_mask].sum() < 2:
            continue
        lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        lr.fit(np.asarray(y_prob_fit[fit_mask]).reshape(-1, 1), y_true[fit_mask])
        calibrated[apply_mask] = lr.predict_proba(np.asarray(y_prob_apply[apply_mask]).reshape(-1, 1))[:, 1]
    return np.clip(calibrated, 1e-7, 1 - 1e-7)


def predict_arch_a(
    X_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    y_tr_amt: np.ndarray,
    X_te: np.ndarray,
    types_tr: np.ndarray,
    use_focal: bool,
    group_level: int,
    seed: int,
    rng: np.random.RandomState,
    severity_head: str = "raw_huber",
    history_X_te: np.ndarray | None = None,
    exact_focal_gradient: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    sw = get_sample_weights(group_level, types_tr, y_tr_bin)
    fit_idx, val_idx = rolling_split(len(y_tr_bin), rng, train_ratio=0.8, stratify_labels=y_tr_bin)
    booster = train_lgbm_classifier(
        X_tr[fit_idx],
        y_tr_bin[fit_idx],
        sw[fit_idx],
        X_tr[val_idx],
        y_tr_bin[val_idx],
        use_focal=use_focal,
        seed=seed,
        exact_focal_gradient=exact_focal_gradient,
    )
    p_hat = predict_lgbm_probability(booster, X_te, use_focal)

    if severity_head == "history_positive_mean":
        if history_X_te is None:
            raise ValueError("history_X_te is required for history_positive_mean severity.")
        mu_hat = predict_history_positive_mean(history_X_te)
        return p_hat, mu_hat

    pos_mask = y_tr_bin > 0
    if pos_mask.sum() < 5:
        mu_hat = np.zeros(len(X_te), dtype=float)
    else:
        sw_reg = sw[pos_mask] if group_level > 0 else None
        mu_hat = _fit_predict_severity_head(
            X_tr[pos_mask],
            y_tr_amt[pos_mask],
            X_te,
            sw_reg,
            seed=seed,
            severity_head=severity_head,
        )
    return p_hat, mu_hat


def _build_meta_features(
    base_prob: np.ndarray,
    base_amt: np.ndarray,
    df_subset,
    t_end: int,
    types: np.ndarray,
) -> np.ndarray:
    from data import MONTH_COLS

    cols = MONTH_COLS[:t_end]
    monthly = df_subset[cols].fillna(0).to_numpy()
    n = len(df_subset)
    meta = np.zeros((n, 10), dtype=np.float32)
    meta[:, 0] = base_prob
    meta[:, 1] = np.log1p(base_amt)
    meta[:, 2] = t_end / 12.0
    meta[:, 3] = (monthly > 0).sum(axis=1) / max(t_end, 1)
    last_nz = np.where(monthly > 0, np.arange(monthly.shape[1])[None, :], -1).max(axis=1)
    meta[:, 4] = np.where(last_nz >= 0, (t_end - 1 - last_nz) / max(t_end, 1), 1.0).astype(np.float32)
    recent_start = max(0, t_end - 3)
    meta[:, 5] = np.log1p(monthly[:, recent_start:].mean(axis=1))
    for j, t in enumerate(TYPE_ORDER):
        meta[:, 6 + j] = (types == t).astype(float)
    return meta


def _oof_base_predictions(
    X_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    y_tr_amt: np.ndarray,
    sample_weight: np.ndarray,
    use_focal: bool,
    seed: int,
    severity_head: str = "log_huber",
) -> tuple[np.ndarray, np.ndarray]:
    oof_prob = np.zeros(len(y_tr_bin), dtype=float)
    oof_amt = np.zeros(len(y_tr_bin), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_idx, val_idx in skf.split(X_tr, y_tr_bin):
        booster = train_lgbm_classifier(
            X_tr[tr_idx],
            y_tr_bin[tr_idx],
            sample_weight[tr_idx],
            X_tr[val_idx],
            y_tr_bin[val_idx],
            use_focal=use_focal,
            seed=seed,
        )
        oof_prob[val_idx] = predict_lgbm_probability(booster, X_tr[val_idx], use_focal)
        pos_mask = y_tr_bin[tr_idx] > 0
        if pos_mask.sum() >= 5:
            oof_amt[val_idx] = _fit_predict_severity_head(
                X_tr[tr_idx][pos_mask],
                y_tr_amt[tr_idx][pos_mask],
                X_tr[val_idx],
                sample_weight[tr_idx][pos_mask],
                seed=seed,
                severity_head=severity_head,
            )
    return oof_prob, oof_amt


def _test_base_predictions(
    X_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    y_tr_amt: np.ndarray,
    X_te: np.ndarray,
    sample_weight: np.ndarray,
    use_focal: bool,
    seed: int,
    rng: np.random.RandomState,
    severity_head: str = "log_huber",
) -> tuple[np.ndarray, np.ndarray]:
    fit_idx, val_idx = rolling_split(len(y_tr_bin), rng, train_ratio=0.8, stratify_labels=y_tr_bin)
    booster = train_lgbm_classifier(
        X_tr[fit_idx],
        y_tr_bin[fit_idx],
        sample_weight[fit_idx],
        X_tr[val_idx],
        y_tr_bin[val_idx],
        use_focal=use_focal,
        seed=seed,
    )
    test_prob = predict_lgbm_probability(booster, X_te, use_focal)
    pos_mask = y_tr_bin > 0
    if pos_mask.sum() >= 5:
        test_amt = _fit_predict_severity_head(
            X_tr[pos_mask],
            y_tr_amt[pos_mask],
            X_te,
            sample_weight[pos_mask],
            seed=seed,
            severity_head=severity_head,
        )
    else:
        test_amt = np.zeros(len(X_te), dtype=float)
    return test_prob, test_amt


def predict_arch_c(
    X_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    y_tr_amt: np.ndarray,
    X_te: np.ndarray,
    df_train,
    df_test,
    types_tr: np.ndarray,
    types_te: np.ndarray,
    t_target: int,
    use_focal: bool,
    group_level: int,
    use_platt: bool,
    seed: int,
    rng: np.random.RandomState,
    severity_head: str = "log_huber",
) -> tuple[np.ndarray, np.ndarray]:
    sample_weight = get_sample_weights(group_level, types_tr, y_tr_bin)
    oof_prob, oof_amt = _oof_base_predictions(
        X_tr, y_tr_bin, y_tr_amt, sample_weight, use_focal, seed, severity_head=severity_head
    )
    test_prob, test_amt = _test_base_predictions(
        X_tr, y_tr_bin, y_tr_amt, X_te, sample_weight, use_focal, seed, rng, severity_head=severity_head
    )

    if len(y_tr_bin) < 50 or y_tr_bin.sum() < 10 or len(np.unique(y_tr_bin)) < 2:
        return test_prob, test_amt

    meta_tr = _build_meta_features(oof_prob, oof_amt, df_train, t_target, types_tr)
    meta_te = _build_meta_features(test_prob, test_amt, df_test, t_target, types_te)

    scaler = StandardScaler()
    meta_tr_scaled = scaler.fit_transform(meta_tr)
    meta_te_scaled = scaler.transform(meta_te)

    cls = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
        verbose=False,
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            cls.fit(meta_tr_scaled, y_tr_bin)
        train_prob = cls.predict_proba(meta_tr_scaled)[:, 1]
        p_hat = cls.predict_proba(meta_te_scaled)[:, 1]
    except Exception:
        train_prob = test_prob
        p_hat = test_prob.copy()
    if use_platt:
        p_hat = platt_scale_per_type(y_tr_bin, train_prob, types_tr, types_te, p_hat)

    pos_mask = y_tr_bin > 0
    if pos_mask.sum() >= 10:
        reg = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
            verbose=False,
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                reg.fit(meta_tr_scaled[pos_mask], np.log1p(y_tr_amt[pos_mask]))
            mu_hat = np.maximum(np.expm1(reg.predict(meta_te_scaled)), 0.0)
        except Exception:
            mu_hat = test_amt.copy()
    else:
        mu_hat = test_amt.copy()
    return p_hat, mu_hat


def encode_features_fold(X_tr_df, X_te_df) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cols = list(X_tr_df.columns)
    tr_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []
    out_names: list[str] = []

    for col in cols:
        s_tr = X_tr_df[col]
        s_te = X_te_df[col]
        if getattr(s_tr, "dtype", None) is not None and np.issubdtype(s_tr.dtype, np.number):
            med = float(s_tr.median()) if not s_tr.dropna().empty else 0.0
            tr_parts.append(s_tr.fillna(med).astype(float).to_numpy())
            te_parts.append(s_te.fillna(med).astype(float).to_numpy())
            out_names.append(col)
            continue

        tr_cat = s_tr.fillna("__MISSING__").astype(str)
        te_cat = s_te.fillna("__MISSING__").astype(str)
        cats = np.unique(tr_cat)
        mapper = {value: idx for idx, value in enumerate(cats)}
        tr_code = tr_cat.map(mapper).fillna(-1).astype(float).to_numpy()
        te_code = te_cat.map(mapper).fillna(-1).astype(float).to_numpy()
        tr_parts.append(tr_code)
        te_parts.append(te_code)
        out_names.append(col)

    X_tr = np.column_stack(tr_parts) if tr_parts else np.zeros((len(X_tr_df), 0), dtype=float)
    X_te = np.column_stack(te_parts) if te_parts else np.zeros((len(X_te_df), 0), dtype=float)
    return X_tr, X_te, out_names
