"""Operational heuristic and tabular ML baselines (LogReg, LightGBM, XGBoost)."""

from __future__ import annotations

import time
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def predict_heuristic_firms(
    X_firms_eval: np.ndarray,
    firms_feature_names: list[str],
) -> np.ndarray:
    """Zero-ML operational baseline: active own cells ranked by FRP, then neighbors by FRP."""
    idx_own_act = firms_feature_names.index("firms_active_t")
    idx_own_frp = firms_feature_names.index("firms_frp_sum_log1p_t")
    idx_nei_act = firms_feature_names.index("firms_neighbor_active_cells_t")
    idx_nei_frp = firms_feature_names.index("firms_neighbor_frp_sum_log1p_t")

    own_act = X_firms_eval[:, :, idx_own_act] > 0
    own_frp = X_firms_eval[:, :, idx_own_frp]
    nei_act = (~own_act) & (X_firms_eval[:, :, idx_nei_act] > 0)
    nei_frp = X_firms_eval[:, :, idx_nei_frp]

    scores = np.zeros(X_firms_eval.shape[:2], dtype=np.float32)
    scores[own_act] = 0.5 + 0.45 * (own_frp[own_act] / (1.0 + own_frp[own_act]))
    scores[nei_act] = 0.05 + 0.35 * (nei_frp[nei_act] / (1.0 + nei_frp[nei_act]))
    return scores


def _flatten_days(X: np.ndarray, y: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_sub = np.ascontiguousarray(X[days].reshape(-1, X.shape[-1]), dtype=np.float32)
    y_sub = np.ascontiguousarray(y[days].reshape(-1), dtype=np.uint8)
    return X_sub, y_sub


def run_logreg_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    eval_days: np.ndarray,
    scale_idx: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    hp: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train L2 Logistic Regression strictly on train_days, tune C on val_days, predict eval."""
    t0 = time.perf_counter()
    X_tr, y_tr = _flatten_days(X, y, train_days)
    X_va, y_va = _flatten_days(X, y, val_days)
    X_ev, _ = _flatten_days(X, y, eval_days)

    X_tr = X_tr.copy()
    X_va = X_va.copy()
    X_ev = X_ev.copy()
    X_tr[:, scale_idx] = (X_tr[:, scale_idx] - mean) / std
    X_va[:, scale_idx] = (X_va[:, scale_idx] - mean) / std
    X_ev[:, scale_idx] = (X_ev[:, scale_idx] - mean) / std

    c_grid = [float(c) for c in hp.get("c_grid", [hp.get("C", 1.0)])]
    best_c = c_grid[0]
    best_loss = float("inf")
    best_clf = None

    for c_val in c_grid:
        clf = LogisticRegression(
            C=c_val,
            max_iter=int(hp.get("max_iter", 300)),
            solver="lbfgs",
            random_state=int(seed),
        )
        clf.fit(X_tr, y_tr)
        p_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-7, 1.0 - 1e-7)
        val_ll = float(log_loss(y_va, p_va))
        if val_ll < best_loss:
            best_loss = val_ll
            best_c = c_val
            best_clf = clf

    assert best_clf is not None
    probs = best_clf.predict_proba(X_ev)[:, 1].astype(np.float32)
    elapsed = time.perf_counter() - t0
    return probs.reshape(len(eval_days), X.shape[1]), {
        "train_eval_sec": float(elapsed),
        "best_C": float(best_c),
        "best_val_logloss": float(best_loss),
    }


def run_lightgbm_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    eval_days: np.ndarray,
    hp: dict[str, Any],
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train unweighted LightGBM with smooth binary_logloss early stopping on val_days."""
    t0 = time.perf_counter()
    X_tr, y_tr = _flatten_days(X, y, train_days)
    X_va, y_va = _flatten_days(X, y, val_days)
    X_ev, _ = _flatten_days(X, y, eval_days)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": float(hp["learning_rate"]),
        "num_leaves": int(hp["num_leaves"]),
        "max_depth": int(hp["max_depth"]),
        "min_child_samples": int(hp["min_child_samples"]),
        "subsample": float(hp["subsample"]),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "colsample_bytree": float(hp["colsample_bytree"]),
        "reg_alpha": float(hp["reg_alpha"]),
        "reg_lambda": float(hp["reg_lambda"]),
        "max_bin": int(hp["max_bin"]),
        "n_estimators": int(hp["n_estimators"]),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "verbose": -1,
        "force_col_wise": True,
    }
    model = lgb.LGBMClassifier(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(int(hp["early_stopping_rounds"]), verbose=False)],
        )
        probs = model.predict_proba(X_ev)[:, 1].astype(np.float32)

    gain = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    gain_norm = gain / max(float(gain.sum()), 1e-12)
    elapsed = time.perf_counter() - t0
    return probs.reshape(len(eval_days), X.shape[1]), {
        "best_iteration": float(model.best_iteration_ or params["n_estimators"]),
        "train_eval_sec": float(elapsed),
        "gain_importance": gain_norm,
    }


def run_xgboost_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    eval_days: np.ndarray,
    hp: dict[str, Any],
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train unweighted XGBoost histogram classifier with smooth logloss early stopping."""
    t0 = time.perf_counter()
    X_tr, y_tr = _flatten_days(X, y, train_days)
    X_va, y_va = _flatten_days(X, y, val_days)
    X_ev, _ = _flatten_days(X, y, eval_days)

    use_cuda = False
    try:
        import torch

        use_cuda = bool(torch.cuda.is_available())
    except Exception:
        use_cuda = False

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cuda" if use_cuda else "cpu",
        learning_rate=float(hp["learning_rate"]),
        max_depth=int(hp["max_depth"]),
        min_child_weight=float(hp["min_child_weight"]),
        subsample=float(hp["subsample"]),
        colsample_bytree=float(hp["colsample_bytree"]),
        reg_alpha=float(hp["reg_alpha"]),
        reg_lambda=float(hp["reg_lambda"]),
        max_bin=int(hp["max_bin"]),
        n_estimators=int(hp["n_estimators"]),
        early_stopping_rounds=int(hp["early_stopping_rounds"]),
        random_state=int(seed),
        n_jobs=int(n_jobs),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        probs = model.predict_proba(X_ev)[:, 1].astype(np.float32)

    gain_dict = model.get_booster().get_score(importance_type="gain")
    gain = np.array([float(gain_dict.get(f"f{i}", 0.0)) for i in range(X.shape[-1])], dtype=np.float64)
    gain_norm = gain / max(float(gain.sum()), 1e-12)
    elapsed = time.perf_counter() - t0
    best_iter = getattr(model, "best_iteration", None)
    return probs.reshape(len(eval_days), X.shape[1]), {
        "best_iteration": float(best_iter if best_iter is not None else hp["n_estimators"]),
        "train_eval_sec": float(elapsed),
        "gain_importance": gain_norm,
    }
