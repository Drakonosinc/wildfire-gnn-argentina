"""Evaluation metrics, post-hoc calibration, block-bootstrap, and subgroup decomposition."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over numpy arrays."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -35.0, 35.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def prior_shift_calibrate(logits: np.ndarray, pos_weight: float) -> np.ndarray:
    """Analytical prior-shift correction for weighted BCE logits: sigmoid(z - log(w))."""
    if pos_weight <= 0.0:
        raise ValueError("pos_weight must be positive.")
    return sigmoid_np(np.asarray(logits, dtype=np.float64) - np.log(float(pos_weight)))


def fit_platt_scaler(val_logits: np.ndarray, val_y: np.ndarray) -> tuple[float, float]:
    """Fit monotone Platt scaling sigmoid(a * logit + b) with a >= 1e-4 on inner validation."""
    z = np.clip(np.asarray(val_logits, dtype=np.float64).ravel(), -30.0, 30.0)
    y = np.asarray(val_y, dtype=np.float64).ravel()

    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        s = np.clip(a * z + b, -30.0, 30.0)
        # Stable BCE from logits: log(1 + exp(s)) - y * s
        loss = np.logaddexp(0.0, s) - y * s
        return float(loss.mean()) + 1e-6 * ((a - 1.0) ** 2 + b ** 2)

    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b_init = float(np.log(p0 / (1.0 - p0)))
    res = minimize(
        nll,
        x0=np.array([1.0, b_init], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(1e-4, 20.0), (-20.0, 20.0)],
    )
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    return a_opt, b_opt


def apply_platt_scaler(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply fitted Platt parameters (a, b) to raw logits."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return sigmoid_np(a * z + b)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi < 1.0:
            mask = (y_p >= lo) & (y_p < hi)
        else:
            mask = (y_p >= lo) & (y_p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def daily_topk_ranks(
    y_prob_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    seed_offset: int = 82642,
    seed_mod: int = 2_147_483_647,
) -> np.ndarray:
    """Return sorted node indices descending by score per day with deterministic tie-breaking."""
    n_days, n_nodes = y_prob_2d.shape
    ranked = np.empty((n_days, n_nodes), dtype=np.int64)
    for i, d in enumerate(target_dates):
        day_code = int(np.datetime64(d, "D").astype(np.int64))
        tie = np.random.default_rng(seed_offset + int(day_code % seed_mod)).random(n_nodes)
        ranked[i] = np.lexsort((tie, -y_prob_2d[i].astype(np.float64)))
    return ranked


def compute_fold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_dates: pd.DatetimeIndex,
    n_nodes: int = 625,
    top_k: Iterable[int] = (5, 10, 25),
) -> dict[str, float]:
    """Compute discrimination, calibration, and daily Top-K operational alert metrics."""
    n_days = len(target_dates)
    y_1d = np.asarray(y_true, dtype=np.uint8).reshape(-1)
    p_1d = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(y_1d) != n_days * n_nodes or len(p_1d) != n_days * n_nodes:
        raise ValueError("y_true/y_prob length must equal n_days * n_nodes.")

    y_2d = y_1d.reshape(n_days, n_nodes)
    p_2d = p_1d.reshape(n_days, n_nodes)
    ranked = daily_topk_ranks(p_2d, target_dates)

    pos_total = int(y_1d.sum())
    p_clipped = np.clip(p_1d, 0.0, 1.0)
    out: dict[str, float] = {
        "n_days": float(n_days),
        "n_rows": float(len(y_1d)),
        "positives": float(pos_total),
        "prevalence": float(pos_total / len(y_1d)),
        "ap": float(average_precision_score(y_1d, p_1d)) if pos_total > 0 else float("nan"),
        "roc_auc": float(roc_auc_score(y_1d, p_1d)) if 0 < pos_total < len(y_1d) else float("nan"),
        "brier": float(brier_score_loss(y_1d, p_clipped)),
        "ece_15": expected_calibration_error(y_1d, p_clipped, n_bins=15),
    }

    pos_per_day = y_2d.sum(axis=1)
    active_days = pos_per_day > 0
    for k in top_k:
        k_int = int(k)
        top_idx = ranked[:, :k_int]
        hits_per_day = np.take_along_axis(y_2d, top_idx, axis=1).sum(axis=1)
        hits_total = int(hits_per_day.sum())
        out[f"hits_at_{k_int}"] = float(hits_total)
        out[f"precision_at_{k_int}"] = float(hits_total / (n_days * k_int))
        out[f"recall_at_{k_int}_pooled"] = float(hits_total / pos_total) if pos_total > 0 else float("nan")
        out[f"recall_at_{k_int}_active"] = (
            float((hits_per_day[active_days] / pos_per_day[active_days]).mean())
            if active_days.any()
            else float("nan")
        )
    return out


def _build_day_ap_histograms(
    y_2d: np.ndarray, p_2d: np.ndarray, n_bins: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Bin daily scores using combined global + positive-tail quantiles for fast exact-order AP."""
    p_flat = p_2d.ravel()
    y_flat = y_2d.ravel()
    q_grid = np.linspace(0.0, 1.0, n_bins + 1)
    q_all = np.quantile(p_flat, q_grid)
    if np.any(y_flat > 0):
        q_pos = np.quantile(p_flat[y_flat > 0], q_grid)
        edges = np.unique(np.concatenate([q_all, q_pos]))
    else:
        edges = np.unique(q_all)

    if len(edges) < 2:
        edges = np.array([float(p_flat.min()) - 1e-6, float(p_flat.max()) + 1e-6])

    n_days, n_nodes = y_2d.shape
    m = len(edges) - 1
    b_idx = (m - 1) - np.clip(np.searchsorted(edges[1:-1], p_2d, side="right"), 0, m - 1)
    pos_hist = np.zeros((n_days, m), dtype=np.int32)
    tot_hist = np.zeros((n_days, m), dtype=np.int32)
    day_grid = np.repeat(np.arange(n_days)[:, None], n_nodes, axis=1)
    np.add.at(tot_hist, (day_grid, b_idx), 1)
    np.add.at(pos_hist, (day_grid, b_idx), y_2d)
    return pos_hist, tot_hist


def _ap_from_hist(pos_hist_sum: np.ndarray, tot_hist_sum: np.ndarray) -> float:
    total_pos = int(pos_hist_sum.sum())
    if total_pos <= 0:
        return float("nan")
    tp = np.cumsum(pos_hist_sum, dtype=np.float64)
    tot = np.cumsum(tot_hist_sum, dtype=np.float64)
    mask = pos_hist_sum > 0
    return float(np.sum((tp[mask] / tot[mask]) * (pos_hist_sum[mask] / total_pos)))


def paired_block_bootstrap(
    y_true_2d: np.ndarray,
    p_a_2d: np.ndarray,
    p_b_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    k: int = 10,
    n_boot: int = 1000,
    block_days: int = 7,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block bootstrap over days comparing Model A minus Model B."""
    n_days, _ = y_true_2d.shape
    ranked_a = daily_topk_ranks(p_a_2d, target_dates)
    ranked_b = daily_topk_ranks(p_b_2d, target_dates)
    hits_a_day = np.take_along_axis(y_true_2d, ranked_a[:, :k], axis=1).sum(axis=1).astype(np.float64)
    hits_b_day = np.take_along_axis(y_true_2d, ranked_b[:, :k], axis=1).sum(axis=1).astype(np.float64)

    obs_ap_a = float(average_precision_score(y_true_2d.ravel(), p_a_2d.ravel()))
    obs_ap_b = float(average_precision_score(y_true_2d.ravel(), p_b_2d.ravel()))
    obs_p_k_a = float(hits_a_day.sum() / (n_days * k))
    obs_p_k_b = float(hits_b_day.sum() / (n_days * k))

    pos_a, tot_a = _build_day_ap_histograms(y_true_2d, p_a_2d, n_bins=512)
    pos_b, tot_b = _build_day_ap_histograms(y_true_2d, p_b_2d, n_bins=512)

    n_blocks = int(np.ceil(n_days / block_days))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_days)

    ap_a_boot = np.empty(n_boot, dtype=np.float64)
    ap_b_boot = np.empty(n_boot, dtype=np.float64)
    pk_a_boot = np.empty(n_boot, dtype=np.float64)
    pk_b_boot = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        starts = rng.integers(0, n_days, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n_days] % n_days
        ap_a_boot[b] = _ap_from_hist(pos_a[idx].sum(axis=0), tot_a[idx].sum(axis=0))
        ap_b_boot[b] = _ap_from_hist(pos_b[idx].sum(axis=0), tot_b[idx].sum(axis=0))
        pk_a_boot[b] = hits_a_day[idx].sum() / (n_days * k)
        pk_b_boot[b] = hits_b_day[idx].sum() / (n_days * k)

    valid = np.isfinite(ap_a_boot) & np.isfinite(ap_b_boot)
    d_ap = ap_a_boot[valid] - ap_b_boot[valid]
    d_pk = pk_a_boot - pk_b_boot

    p_ap = 2.0 * min(float(np.mean(d_ap <= 0.0)), float(np.mean(d_ap >= 0.0)))
    p_pk = 2.0 * min(float(np.mean(d_pk <= 0.0)), float(np.mean(d_pk >= 0.0)))

    return {
        "ap_a": obs_ap_a,
        "ap_a_ci_low": float(np.nanpercentile(ap_a_boot, 2.5)),
        "ap_a_ci_high": float(np.nanpercentile(ap_a_boot, 97.5)),
        "ap_b": obs_ap_b,
        "ap_b_ci_low": float(np.nanpercentile(ap_b_boot, 2.5)),
        "ap_b_ci_high": float(np.nanpercentile(ap_b_boot, 97.5)),
        "delta_ap": obs_ap_a - obs_ap_b,
        "delta_ap_ci_low": float(np.percentile(d_ap, 2.5)),
        "delta_ap_ci_high": float(np.percentile(d_ap, 97.5)),
        "p_value_ap": min(1.0, p_ap),
        f"p_at_{k}_a": obs_p_k_a,
        f"p_at_{k}_b": obs_p_k_b,
        f"delta_p_at_{k}": obs_p_k_a - obs_p_k_b,
        f"delta_p_at_{k}_ci_low": float(np.percentile(d_pk, 2.5)),
        f"delta_p_at_{k}_ci_high": float(np.percentile(d_pk, 97.5)),
        f"p_value_p_at_{k}": min(1.0, p_pk),
        "n_boot": float(n_boot),
        "block_days": float(block_days),
    }


def paired_calendar_stratum_bootstrap(
    y_true_2d: np.ndarray,
    p_a_2d: np.ndarray,
    p_b_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    stratum_mask: np.ndarray,
    k: int = 10,
    n_boot: int = 10000,
    block_days: int = 7,
    seed: int = 42,
    batch_size: int = 500,
) -> dict[str, float]:
    """Full-calendar circular moving-block bootstrap with stratum filtering inside each block.

    Prevents calendar compression when evaluating sparse strata (e.g., high_ge30 days):
    blocks of contiguous length ``block_days`` are resampled from the full calendar
    (``n_days = y_true_2d.shape[0]``), and ``stratum_mask`` is applied inside each
    resampled calendar replicate before computing AP and P@k.
    """
    mask = np.asarray(stratum_mask, dtype=bool).ravel()
    n_days = int(y_true_2d.shape[0])
    if len(mask) != n_days:
        raise ValueError("stratum_mask length must match y_true_2d.shape[0].")

    y_s = y_true_2d[mask]
    pa_s = p_a_2d[mask]
    pb_s = p_b_2d[mask]
    dates_s = target_dates[mask]
    n_stratum_days = int(mask.sum())
    stratum_pos = int(y_s.sum())
    if n_stratum_days == 0 or stratum_pos == 0:
        return {
            "ap_a": float("nan"),
            "ap_b": float("nan"),
            "delta_ap": float("nan"),
            "delta_ap_ci_low": float("nan"),
            "delta_ap_ci_high": float("nan"),
            "p_value_ap": 1.0,
            f"p_at_{k}_a": float("nan"),
            f"p_at_{k}_b": float("nan"),
            f"delta_p_at_{k}": float("nan"),
            f"p_value_p_at_{k}": 1.0,
            "n_valid_boot": 0.0,
            "n_stratum_days": float(n_stratum_days),
            "stratum_positives": float(stratum_pos),
        }

    ranked_a = daily_topk_ranks(pa_s, dates_s)
    ranked_b = daily_topk_ranks(pb_s, dates_s)
    hits_a_s = np.take_along_axis(y_s, ranked_a[:, :k], axis=1).sum(axis=1).astype(np.float64)
    hits_b_s = np.take_along_axis(y_s, ranked_b[:, :k], axis=1).sum(axis=1).astype(np.float64)

    obs_ap_a = float(average_precision_score(y_s.ravel(), pa_s.ravel()))
    obs_ap_b = float(average_precision_score(y_s.ravel(), pb_s.ravel()))
    obs_pk_a = float(hits_a_s.sum() / (n_stratum_days * k))
    obs_pk_b = float(hits_b_s.sum() / (n_stratum_days * k))

    pos_a, tot_a = _build_day_ap_histograms(y_s, pa_s, n_bins=512)
    pos_b, tot_b = _build_day_ap_histograms(y_s, pb_s, n_bins=512)
    pos_a_f = pos_a.astype(np.float64)
    tot_a_f = tot_a.astype(np.float64)
    pos_b_f = pos_b.astype(np.float64)
    tot_b_f = tot_b.astype(np.float64)

    n_blocks = int(np.ceil(n_days / block_days))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_days)
    mask_idx = np.flatnonzero(mask)

    ap_a_boot = np.empty(n_boot, dtype=np.float64)
    ap_b_boot = np.empty(n_boot, dtype=np.float64)
    pk_a_boot = np.full(n_boot, np.nan, dtype=np.float64)
    pk_b_boot = np.full(n_boot, np.nan, dtype=np.float64)

    def _batch_ap(p_sum: np.ndarray, t_sum: np.ndarray) -> np.ndarray:
        total_pos = p_sum.sum(axis=1)
        tp = np.cumsum(p_sum, axis=1)
        tot = np.cumsum(t_sum, axis=1)
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0.0)
        return np.where(
            total_pos > 0.0,
            np.sum(prec * p_sum, axis=1) / np.maximum(total_pos, 1.0),
            np.nan,
        )

    for start_b in range(0, n_boot, batch_size):
        end_b = min(start_b + batch_size, n_boot)
        cur_b = end_b - start_b
        starts = rng.integers(0, n_days, size=(cur_b, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(cur_b, -1)[:, :n_days] % n_days
        W = np.zeros((cur_b, n_days), dtype=np.float64)
        rows = np.arange(cur_b)[:, None]
        np.add.at(W, (rows, idx), 1.0)
        W_s = W[:, mask_idx]

        ap_a_boot[start_b:end_b] = _batch_ap(W_s @ pos_a_f, W_s @ tot_a_f)
        ap_b_boot[start_b:end_b] = _batch_ap(W_s @ pos_b_f, W_s @ tot_b_f)
        denom_d = W_s.sum(axis=1) * float(k)
        has_d = denom_d > 0.0
        pk_a_sub = np.full(cur_b, np.nan, dtype=np.float64)
        pk_b_sub = np.full(cur_b, np.nan, dtype=np.float64)
        pk_a_sub[has_d] = (W_s[has_d] @ hits_a_s) / denom_d[has_d]
        pk_b_sub[has_d] = (W_s[has_d] @ hits_b_s) / denom_d[has_d]
        pk_a_boot[start_b:end_b] = pk_a_sub
        pk_b_boot[start_b:end_b] = pk_b_sub

    valid_ap = np.isfinite(ap_a_boot) & np.isfinite(ap_b_boot)
    d_ap = ap_a_boot[valid_ap] - ap_b_boot[valid_ap]
    valid_pk = np.isfinite(pk_a_boot) & np.isfinite(pk_b_boot)
    d_pk = pk_a_boot[valid_pk] - pk_b_boot[valid_pk]

    if len(d_ap) == 0:
        p_ap = 1.0
        ci_lo, ci_hi = float("nan"), float("nan")
    else:
        c_ap = min(int(np.sum(d_ap <= 0.0)), int(np.sum(d_ap >= 0.0)))
        p_ap = min(1.0, (2 * c_ap + 1) / (len(d_ap) + 1))
        ci_lo = float(np.percentile(d_ap, 2.5))
        ci_hi = float(np.percentile(d_ap, 97.5))

    if len(d_pk) == 0:
        p_pk = 1.0
    else:
        c_pk = min(int(np.sum(d_pk <= 0.0)), int(np.sum(d_pk >= 0.0)))
        p_pk = min(1.0, (2 * c_pk + 1) / (len(d_pk) + 1))

    return {
        "ap_a": obs_ap_a,
        "ap_b": obs_ap_b,
        "delta_ap": obs_ap_a - obs_ap_b,
        "delta_ap_ci_low": ci_lo,
        "delta_ap_ci_high": ci_hi,
        "p_value_ap": float(p_ap),
        f"p_at_{k}_a": obs_pk_a,
        f"p_at_{k}_b": obs_pk_b,
        f"delta_p_at_{k}": obs_pk_a - obs_pk_b,
        f"p_value_p_at_{k}": float(p_pk),
        "n_valid_boot": float(len(d_ap)),
        "n_stratum_days": float(n_stratum_days),
        "stratum_positives": float(stratum_pos),
    }


def paired_spatial_block_bootstrap(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    n_bins: int = 512,
    batch_size: int = 1000,
) -> dict[str, float]:
    """Cluster-paired bootstrap over spatial macro-blocks preserving neighbor & episode correlation."""
    y_i = np.asarray(y, dtype=np.uint8).ravel()
    pa_f = np.asarray(pa, dtype=np.float64).ravel()
    pb_f = np.asarray(pb, dtype=np.float64).ravel()
    blk_raw = np.asarray(block_ids).ravel()
    if not (len(y_i) == len(pa_f) == len(pb_f) == len(blk_raw)):
        raise ValueError("y, pa, pb, and block_ids must have equal length.")

    pos_total = int(y_i.sum())
    ap_a = float(average_precision_score(y_i, pa_f)) if pos_total > 0 else float("nan")
    ap_b = float(average_precision_score(y_i, pb_f)) if pos_total > 0 else float("nan")
    obs = ap_a - ap_b

    uniq_blocks, blk_idx = np.unique(blk_raw, return_inverse=True)
    n_blocks = len(uniq_blocks)
    if n_blocks < 2 or pos_total == 0 or pos_total == len(y_i):
        return {
            "ap_a": ap_a,
            "ap_b": ap_b,
            "delta_ap": obs,
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_ap": 1.0,
            "n_blocks": float(n_blocks),
            "n_valid_boot": 0.0,
        }

    def _build_cluster_hists(p_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_grid = np.linspace(0.0, 1.0, n_bins + 1)
        q_all = np.quantile(p_arr, q_grid)
        q_pos = np.quantile(p_arr[y_i > 0], q_grid)
        edges = np.unique(np.concatenate([q_all, q_pos]))
        if len(edges) < 2:
            edges = np.array([float(p_arr.min()) - 1e-6, float(p_arr.max()) + 1e-6])
        m = len(edges) - 1
        b_idx = (m - 1) - np.clip(np.searchsorted(edges[1:-1], p_arr, side="right"), 0, m - 1)
        ph = np.zeros((n_blocks, m), dtype=np.float64)
        th = np.zeros((n_blocks, m), dtype=np.float64)
        np.add.at(th, (blk_idx, b_idx), 1.0)
        np.add.at(ph, (blk_idx, b_idx), y_i.astype(np.float64))
        return ph, th

    pos_a, tot_a = _build_cluster_hists(pa_f)
    pos_b, tot_b = _build_cluster_hists(pb_f)

    def _batch_ap(p_sum: np.ndarray, t_sum: np.ndarray) -> np.ndarray:
        t_pos = p_sum.sum(axis=1)
        t_all = t_sum.sum(axis=1)
        tp = np.cumsum(p_sum, axis=1)
        tot = np.cumsum(t_sum, axis=1)
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0.0)
        ok = (t_pos > 0.0) & (t_pos < t_all)
        return np.where(ok, np.sum(prec * p_sum, axis=1) / np.maximum(t_pos, 1.0), np.nan)

    rng = np.random.default_rng(seed)
    ap_a_boot = np.empty(n_boot, dtype=np.float64)
    ap_b_boot = np.empty(n_boot, dtype=np.float64)
    for start_b in range(0, n_boot, batch_size):
        end_b = min(start_b + batch_size, n_boot)
        cur_b = end_b - start_b
        draws = rng.integers(0, n_blocks, size=(cur_b, n_blocks))
        W = np.zeros((cur_b, n_blocks), dtype=np.float64)
        rows = np.arange(cur_b)[:, None]
        np.add.at(W, (rows, draws), 1.0)
        ap_a_boot[start_b:end_b] = _batch_ap(W @ pos_a, W @ tot_a)
        ap_b_boot[start_b:end_b] = _batch_ap(W @ pos_b, W @ tot_b)

    valid = np.isfinite(ap_a_boot) & np.isfinite(ap_b_boot)
    d = ap_a_boot[valid] - ap_b_boot[valid]
    if len(d) == 0:
        return {
            "ap_a": ap_a,
            "ap_b": ap_b,
            "delta_ap": obs,
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_ap": 1.0,
            "n_blocks": float(n_blocks),
            "n_valid_boot": 0.0,
        }
    lo, hi = np.percentile(d, [2.5, 97.5])
    c_min = min(int(np.sum(d <= 0.0)), int(np.sum(d >= 0.0)))
    p_two = float(min(1.0, (2 * c_min + 1) / (len(d) + 1)))
    return {
        "ap_a": ap_a,
        "ap_b": ap_b,
        "delta_ap": obs,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_ap": p_two,
        "n_blocks": float(n_blocks),
        "n_valid_boot": float(len(d)),
    }


def subgroup_decomposition(
    y_true_2d: np.ndarray,
    y_prob_2d: np.ndarray,
    own_active_2d: np.ndarray,
    neighbor_active_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    k: int = 10,
) -> pd.DataFrame:
    """Decompose performance and Top-K hits into Group A (own FIRMS), B (neighbor-only), C (cold)."""
    n_days, n_nodes = y_true_2d.shape
    own = own_active_2d > 0
    neigh_only = (~own) & (neighbor_active_2d > 0)
    cold = (~own) & (~neigh_only)

    ranked = daily_topk_ranks(y_prob_2d, target_dates)[:, :k]
    top_mask = np.zeros((n_days, n_nodes), dtype=bool)
    rows_idx = np.arange(n_days)[:, None]
    top_mask[rows_idx, ranked] = True

    groups = [
        ("A_own_active", own),
        ("B_neighbor_only", neigh_only),
        ("C_no_nearby_signal", cold),
    ]
    records = []
    for name, gmask in groups:
        y_g = y_true_2d[gmask]
        p_g = y_prob_2d[gmask]
        alerts_g = int((top_mask & gmask).sum())
        hits_g = int((top_mask & gmask & (y_true_2d == 1)).sum())
        pos_g = int(y_g.sum())
        records.append(
            {
                "subgroup": name,
                "cell_days": int(gmask.sum()),
                "positives": pos_g,
                "prevalence": float(pos_g / max(1, len(y_g))),
                "conditional_ap": float(average_precision_score(y_g, p_g)) if 0 < pos_g < len(y_g) else float("nan"),
                f"top{k}_alerts": alerts_g,
                f"top{k}_hits": hits_g,
                f"top{k}_within_group_precision": float(hits_g / alerts_g) if alerts_g > 0 else float("nan"),
            }
        )
    return pd.DataFrame(records)
