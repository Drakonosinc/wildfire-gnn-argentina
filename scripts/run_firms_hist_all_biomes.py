"""Exploratory operational 7-day FIRMS history benchmark (full_35_hist) across all 5 biomes.

Evaluates whether strictly causal exponentially decayed 7-day FIRMS history
(own-cell & 1-hop neighbor active flags and log1p FRP, lag=1..7, decay=0.7) closes
the gap between real-time ML models and the retrospective 7-day burn-scar persistence
baseline (``persistence_7d``) across:
- Region 1 (Cordoba-San Luis): Walk-Forward (2022-2024, 5 seeds) + Frozen OOT (full_540d & firms_511d)
- Region 2 (Corrientes), Region 3 (Gran Chaco Seco), Region 4 (Delta del Parana),
  and Region 5 (Chaco Oriental): Walk-Forward (2022-2024) reusing each biome's
  cached per-fold tuned hyperparameters from ``*_q1_tuning_log.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_biome_q1_suite import (  # noqa: E402
    _prepare_fold_gpu_cache,
    _seed_paired_stats,
    _train_neural_from_cache,
)
from run_reviewer_hardening import holm_bonferroni  # noqa: E402
from wildfire_gnn.baselines import (  # noqa: E402
    predict_heuristic_firms,
    run_lightgbm_fold,
    run_xgboost_fold,
)
from wildfire_gnn.data import (  # noqa: E402
    get_frozen_oot_splits,
    get_walkforward_splits,
    load_config,
    load_gnn_base,
    select_regime_features,
)
from wildfire_gnn.fwi import (  # noqa: E402
    add_firms_history_features,
    predict_burn_persistence,
    predict_firms_history_heuristic,
)
from wildfire_gnn.metrics import (  # noqa: E402
    _build_day_ap_histograms,
    compute_fold_metrics,
    daily_topk_ranks,
)
from wildfire_gnn.region2_ingest import build_open_region_dataset  # noqa: E402


DISPLAY_NAMES_HIST = {
    "persistence_7d": "Burn Persistence 7d (Zero-ML)",
    "heuristic_firms": "FIRMS Heuristic day-t (Zero-ML)",
    "firms_hist7d_heuristic": "FIRMS History 7d Heuristic (Zero-ML)",
    "lightgbm_full_35": "LightGBM (Full 35)",
    "lightgbm_tuned": "LightGBM (Full 35, Tuned)",
    "lightgbm_full_35_hist": "LightGBM (Full 35 + Hist7d)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "xgboost_tuned": "XGBoost (Full 35, Tuned)",
    "xgboost_full_35_hist": "XGBoost (Full 35 + Hist7d)",
    "cnn_3x3_full_35": "CNN 3x3 (Full 35)",
    "cnn_3x3_tuned": "CNN 3x3 (Full 35, Tuned)",
    "cnn_3x3_hist": "CNN 3x3 (Full 35 + Hist7d)",
    "gatv2_full_35": "GATv2 Full (Full 35)",
    "gatv2_full_tuned": "GATv2 Full (Full 35, Tuned)",
    "gatv2_full_hist": "GATv2 Full (Full 35 + Hist7d)",
}

BIOME_SLUGS = {
    "region1_cordoba": "cordoba",
    "region2_corrientes": "corrientes",
    "region3_chaco_seco": "chaco_seco",
    "region4_delta_parana": "delta_parana",
    "region5_chaco_oriental": "chaco_oriental",
}

R1_CONTRASTS = [
    ("lightgbm_full_35_hist", "lightgbm_full_35"),
    ("xgboost_full_35_hist", "xgboost_full_35"),
    ("cnn_3x3_hist", "cnn_3x3_full_35"),
    ("gatv2_full_hist", "gatv2_full_35"),
    ("persistence_7d", "lightgbm_full_35_hist"),
    ("persistence_7d", "xgboost_full_35_hist"),
    ("persistence_7d", "cnn_3x3_hist"),
    ("persistence_7d", "gatv2_full_hist"),
    ("gatv2_full_hist", "lightgbm_full_35_hist"),
    ("gatv2_full_hist", "cnn_3x3_hist"),
    ("firms_hist7d_heuristic", "heuristic_firms"),
    ("persistence_7d", "firms_hist7d_heuristic"),
]

OPEN_CONTRASTS = [
    ("lightgbm_full_35_hist", "lightgbm_tuned"),
    ("xgboost_full_35_hist", "xgboost_tuned"),
    ("cnn_3x3_hist", "cnn_3x3_tuned"),
    ("gatv2_full_hist", "gatv2_full_tuned"),
    ("persistence_7d", "lightgbm_full_35_hist"),
    ("persistence_7d", "xgboost_full_35_hist"),
    ("persistence_7d", "cnn_3x3_hist"),
    ("persistence_7d", "gatv2_full_hist"),
    ("gatv2_full_hist", "lightgbm_full_35_hist"),
    ("gatv2_full_hist", "cnn_3x3_hist"),
    ("firms_hist7d_heuristic", "heuristic_firms"),
    ("persistence_7d", "firms_hist7d_heuristic"),
]


def _paired_block_bootstrap_fast(
    y_true_2d: np.ndarray,
    p_a_2d: np.ndarray,
    p_b_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    k: int = 10,
    n_boot: int = 10000,
    block_days: int = 7,
    seed: int = 42,
    batch_size: int = 500,
) -> dict[str, float]:
    """Exact BLAS-vectorized circular moving-block bootstrap matching paired_block_bootstrap_mc."""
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
    pos_a_f = pos_a.astype(np.float64)
    tot_a_f = tot_a.astype(np.float64)
    pos_b_f = pos_b.astype(np.float64)
    tot_b_f = tot_b.astype(np.float64)

    n_blocks = int(np.ceil(n_days / block_days))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_days)

    ap_a_boot = np.empty(n_boot, dtype=np.float64)
    ap_b_boot = np.empty(n_boot, dtype=np.float64)
    pk_a_boot = np.empty(n_boot, dtype=np.float64)
    pk_b_boot = np.empty(n_boot, dtype=np.float64)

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

        ap_a_boot[start_b:end_b] = _batch_ap(W @ pos_a_f, W @ tot_a_f)
        ap_b_boot[start_b:end_b] = _batch_ap(W @ pos_b_f, W @ tot_b_f)
        pk_a_boot[start_b:end_b] = (W @ hits_a_day) / (n_days * k)
        pk_b_boot[start_b:end_b] = (W @ hits_b_day) / (n_days * k)

    valid = np.isfinite(ap_a_boot) & np.isfinite(ap_b_boot)
    d_ap = ap_a_boot[valid] - ap_b_boot[valid]
    d_pk = pk_a_boot - pk_b_boot

    c_ap = min(int(np.sum(d_ap <= 0.0)), int(np.sum(d_ap >= 0.0)))
    c_pk = min(int(np.sum(d_pk <= 0.0)), int(np.sum(d_pk >= 0.0)))
    p_ap = min(1.0, (2 * c_ap + 1) / (len(d_ap) + 1))
    p_pk = min(1.0, (2 * c_pk + 1) / (len(d_pk) + 1))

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
        "delta_ap_ci90_low": float(np.percentile(d_ap, 5.0)),
        "delta_ap_ci90_high": float(np.percentile(d_ap, 95.0)),
        "p_value_ap": float(p_ap),
        f"p_at_{k}_a": obs_p_k_a,
        f"p_at_{k}_b": obs_p_k_b,
        f"delta_p_at_{k}": obs_p_k_a - obs_p_k_b,
        f"delta_p_at_{k}_ci_low": float(np.percentile(d_pk, 2.5)),
        f"delta_p_at_{k}_ci_high": float(np.percentile(d_pk, 97.5)),
        f"delta_p_at_{k}_ci90_low": float(np.percentile(d_pk, 5.0)),
        f"delta_p_at_{k}_ci90_high": float(np.percentile(d_pk, 95.0)),
        f"p_value_p_at_{k}": float(p_pk),
        "n_boot": float(n_boot),
        "block_days": float(block_days),
    }


def _compute_hist_contrast_table(
    y_sub: np.ndarray,
    d_sub: pd.DatetimeIndex,
    ens_preds: dict[str, np.ndarray],
    seed_preds: dict[str, list[np.ndarray]],
    seeds_used: dict[str, list[int]],
    mask: np.ndarray,
    contrasts: list[tuple[str, str]],
    n_boot: int = 10000,
) -> pd.DataFrame:
    """Paired 7d/14d moving-block bootstrap + Holm-Bonferroni + shared-seed paired tests."""
    rows: list[dict[str, Any]] = []
    for ma, mb in contrasts:
        b7 = _paired_block_bootstrap_fast(
            y_sub, ens_preds[ma][mask], ens_preds[mb][mask], d_sub, k=10, n_boot=n_boot, block_days=7, seed=42
        )
        b14 = _paired_block_bootstrap_fast(
            y_sub, ens_preds[ma][mask], ens_preds[mb][mask], d_sub, k=10, n_boot=n_boot, block_days=14, seed=42
        )

        map_a = {int(s): p for s, p in zip(seeds_used[ma], seed_preds[ma])}
        map_b = {int(s): p for s, p in zip(seeds_used[mb], seed_preds[mb])}
        shared_seeds = sorted(set(map_a).intersection(map_b))
        aps_a = [float(average_precision_score(y_sub.ravel(), map_a[s][mask].ravel())) for s in shared_seeds]
        aps_b = [float(average_precision_score(y_sub.ravel(), map_b[s][mask].ravel())) for s in shared_seeds]
        s_stats = _seed_paired_stats(aps_a, aps_b)

        rows.append(
            {
                "model_a": ma,
                "model_b": mb,
                "n_shared_seeds": len(shared_seeds),
                "delta_ap": b7["delta_ap"],
                "ap_a": b7["ap_a"],
                "ap_b": b7["ap_b"],
                "ci95_low_7d": b7["delta_ap_ci_low"],
                "ci95_high_7d": b7["delta_ap_ci_high"],
                "p_ap_7d": b7["p_value_ap"],
                "ci95_low_14d": b14["delta_ap_ci_low"],
                "ci95_high_14d": b14["delta_ap_ci_high"],
                "p_ap_14d": b14["p_value_ap"],
                "delta_p10": b7["delta_p_at_10"],
                "p_p10_7d": b7["p_value_p_at_10"],
                "p_p10_14d": b14["p_value_p_at_10"],
                **s_stats,
            }
        )
    df = pd.DataFrame(rows)
    df["p_holm_ap_7d"] = holm_bonferroni(df["p_ap_7d"].to_numpy())
    df["p_holm_ap_14d"] = holm_bonferroni(df["p_ap_14d"].to_numpy())
    df["p_holm_p10_7d"] = holm_bonferroni(df["p_p10_7d"].to_numpy())
    df["p_holm_p10_14d"] = holm_bonferroni(df["p_p10_14d"].to_numpy())
    return df


def _attach_hits(df_boot: pd.DataFrame, df_sum: pd.DataFrame) -> pd.DataFrame:
    p10_map = dict(zip(df_sum["model"], df_sum["p_at_10"]))
    hits_map = dict(zip(df_sum["model"], df_sum["hits_at_10"]))
    df_boot = df_boot.copy()
    df_boot["p_at_10_a"] = df_boot["model_a"].map(p10_map)
    df_boot["p_at_10_b"] = df_boot["model_b"].map(p10_map)
    df_boot["hits_at_10_a"] = df_boot["model_a"].map(hits_map)
    df_boot["hits_at_10_b"] = df_boot["model_b"].map(hits_map)
    return df_boot


def _summarize_stratum(
    biome: str,
    slug: str,
    stratum: str,
    model_names: list[str],
    y_full: np.ndarray,
    d_full: pd.DatetimeIndex,
    mask: np.ndarray,
    ens_preds: dict[str, np.ndarray],
    seed_preds: dict[str, list[np.ndarray]],
    seeds_used: dict[str, list[int]],
    runtimes_used: dict[str, list[float]],
    n_nodes: int,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_s = y_full[mask]
    d_s = d_full[mask]
    n_days = int(len(y_s))
    positives = int(y_s.sum())
    prevalence = float(y_s.mean())
    ref_b = ens_preds["heuristic_firms"][mask]

    sum_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    for mname in model_names:
        sp_list = seed_preds[mname]
        ms = seeds_used[mname]
        rt = runtimes_used[mname]
        s_aps: list[float] = []
        for i, s in enumerate(ms):
            sm = compute_fold_metrics(y_s, sp_list[i][mask], d_s, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            if stratum == "global":
                seed_rows.append(
                    {
                        "biome": biome,
                        "slug": slug,
                        "stratum": stratum,
                        "model": mname,
                        "seed": int(s),
                        "ap": float(sm["ap"]),
                        "roc_auc": float(sm["roc_auc"]),
                        "p_at_10": float(sm["precision_at_10"]),
                        "hits_at_10": int(sm["hits_at_10"]),
                        "brier": float(sm["brier"]),
                        "ece_15": float(sm["ece_15"]),
                        "runtime_sec": float(rt[i]),
                    }
                )
        p_ens = ens_preds[mname][mask]
        em = compute_fold_metrics(y_s, p_ens, d_s, n_nodes=n_nodes, top_k=(5, 10, 25))
        bci = _paired_block_bootstrap_fast(y_s, p_ens, ref_b, d_s, k=10, n_boot=n_boot, block_days=7, seed=42)
        sum_rows.append(
            {
                "biome": biome,
                "slug": slug,
                "stratum": stratum,
                "n_days": n_days,
                "positives": positives,
                "prevalence": prevalence,
                "model": mname,
                "display_name": DISPLAY_NAMES_HIST[mname],
                "n_seeds": len(ms),
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": float(bci["ap_a_ci_low"]),
                "ap_ci95_high": float(bci["ap_a_ci_high"]),
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
                "mean_runtime_sec": float(np.mean(rt)),
            }
        )
    return pd.DataFrame(sum_rows), pd.DataFrame(seed_rows)


def _save_incremental_csv(path: Path, df_new: pd.DataFrame, key_cols: list[str]) -> None:
    if path.is_file() and len(df_new) > 0:
        old = pd.read_csv(path)
        new_keys = set(zip(*(df_new[c].astype(str) for c in key_cols)))
        keep_mask = [k not in new_keys for k in zip(*(old[c].astype(str) for c in key_cols))]
        combined = pd.concat([old.loc[keep_mask], df_new], ignore_index=True)
    else:
        combined = df_new.copy()
    combined.to_csv(path, index=False)


def _load_or_run_model(
    cache_path: Path,
    resume: bool,
    label: str,
    m_seeds: list[int],
    run_one_seed: Any,
    y_eval: np.ndarray,
    d_eval: pd.DatetimeIndex,
    n_nodes: int,
) -> tuple[np.ndarray, list[np.ndarray], list[int], list[float]]:
    if resume and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            p_ens = cached["ens_pred"].astype(np.float32)
            sp_arr = cached["seed_preds"].astype(np.float32)
            loaded_seeds = [int(x) for x in cached["seeds"].tolist()]
            loaded_times = [float(x) for x in cached["runtimes"].tolist()]
        sp_list = [sp_arr[i] for i in range(sp_arr.shape[0])]
        print(f"    [{label}] loaded from cache ({len(loaded_seeds)} seeds)", flush=True)
        return p_ens, sp_list, loaded_seeds, loaded_times

    sp_list: list[np.ndarray] = []
    rt_list: list[float] = []
    for s in m_seeds:
        t_s = time.perf_counter()
        p_s = np.asarray(run_one_seed(s), dtype=np.float32)
        dt_s = float(time.perf_counter() - t_s)
        sp_list.append(p_s)
        rt_list.append(dt_s)
        sm = compute_fold_metrics(y_eval, p_s, d_eval, n_nodes=n_nodes, top_k=(10,))
        print(
            f"    [{label}] seed={s}: AP={sm['ap']:.4f} P@10={sm['precision_at_10']*100:.2f}% "
            f"Hits@10={int(sm['hits_at_10'])} ({dt_s:.1f}s)",
            flush=True,
        )

    p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ens_pred=p_ens,
        seed_preds=np.stack(sp_list, axis=0).astype(np.float32),
        seeds=np.asarray(m_seeds, dtype=np.int64),
        runtimes=np.asarray(rt_list, dtype=np.float64),
    )
    return p_ens, sp_list, list(m_seeds), rt_list


def _run_region1(
    cfg: dict[str, Any],
    device: torch.device,
    tables_dir: Path,
    preds_root: Path,
    resume: bool,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    biome = "region1_cordoba"
    slug = BIOME_SLUGS[biome]
    print(f"\n==================== [{biome}] Operational 7d FIRMS History ====================", flush=True)

    base = load_gnn_base(ROOT / "data" / "raw" / "gnn_model", cfg)
    X_firms = np.load(ROOT / "data" / "processed" / "firms_features.npy", allow_pickle=False).astype(np.float32)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    n_nodes = int(cfg["region"]["n_nodes"])
    ev_cfg = cfg["evaluation"]
    seeds_5 = [int(s) for s in ev_cfg["seeds"]]
    years = [int(y) for y in ev_cfg["walkforward_years"]]
    inner_val_days = int(ev_cfg["inner_val_days"])
    test_start = str(ev_cfg["test_start"])

    lgb_hp = dict(cfg["hyperparameters"]["lightgbm"])
    xgb_hp = dict(cfg["hyperparameters"]["xgboost"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    hp_ov = {
        "learning_rate": float(base_gnn_hp["learning_rate"]),
        "weight_decay": float(base_gnn_hp["weight_decay"]),
        "dropout": float(base_gnn_hp["dropout"]),
    }
    bs_cuda = 32 if device.type == "cuda" else 8

    X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
    X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
    X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
    n_39 = n_35 + n_hist4

    # --- PART A: Walk-Forward 2022-2024 ---
    wf_splits = {y: get_walkforward_splits(base.target_dates, y, inner_val_days, test_start) for y in years}
    eval_days_pool = np.concatenate([wf_splits[y].eval_days for y in years], axis=0)
    y_wf = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_wf = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))

    print(f"  [{slug} WF] Caching GPU fold tensors (35f & 39f)...", flush=True)
    cache_35 = {
        y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device)
        for y in years
    }
    cache_39 = {
        y: _prepare_fold_gpu_cache(X_39, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_39, cfg, device)
        for y in years
    }

    wf_specs = [
        ("persistence_7d", "persistence", [42]),
        ("heuristic_firms", "heuristic", [42]),
        ("firms_hist7d_heuristic", "hist_heur", [42]),
        ("lightgbm_full_35", "lgb_35", seeds_5),
        ("lightgbm_full_35_hist", "lgb_39", seeds_5),
        ("xgboost_full_35", "xgb_35", seeds_5),
        ("xgboost_full_35_hist", "xgb_39", seeds_5),
        ("cnn_3x3_full_35", "cnn_35", seeds_5),
        ("cnn_3x3_hist", "cnn_39", seeds_5),
        ("gatv2_full_35", "gat_35", seeds_5),
        ("gatv2_full_hist", "gat_39", seeds_5),
    ]

    wf_ens: dict[str, np.ndarray] = {}
    wf_sp: dict[str, list[np.ndarray]] = {}
    wf_seeds: dict[str, list[int]] = {}
    wf_times: dict[str, list[float]] = {}
    preds_wf_dir = preds_root / slug

    for mname, kind, ms in wf_specs:
        def _run_seed(s: int, _kind: str = kind) -> np.ndarray:
            parts = []
            for y in years:
                sp = wf_splits[y]
                if _kind == "persistence":
                    pr = predict_burn_persistence(base.y, sp.eval_days, window_days=7, decay=0.7)
                elif _kind == "heuristic":
                    pr = predict_heuristic_firms(X_firms[sp.eval_days], firms_names)
                elif _kind == "hist_heur":
                    pr = predict_firms_history_heuristic(X_firms, firms_names, sp.eval_days, window_days=7, decay=0.7)
                elif _kind == "lgb_35":
                    pr, _ = run_lightgbm_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, lgb_hp, seed=s)
                elif _kind == "lgb_39":
                    pr, _ = run_lightgbm_fold(X_39, base.y, sp.train_days, sp.val_days, sp.eval_days, lgb_hp, seed=s)
                elif _kind == "xgb_35":
                    pr, _ = run_xgboost_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, xgb_hp, seed=s)
                elif _kind == "xgb_39":
                    pr, _ = run_xgboost_fold(X_39, base.y, sp.train_days, sp.val_days, sp.eval_days, xgb_hp, seed=s)
                elif _kind == "cnn_35":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, cache_35[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                elif _kind == "cnn_39":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, cache_39[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                elif _kind == "gat_35":
                    pr, _ = _train_neural_from_cache("gatv2_full", s, cache_35[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, cache_39[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                parts.append(pr)
            return np.concatenate(parts, axis=0)

        p_ens, sp_list, used_ms, rt_list = _load_or_run_model(
            preds_wf_dir / f"{mname}.npz", resume, f"{slug} WF {mname}", ms, _run_seed, y_wf, d_wf, n_nodes
        )
        wf_ens[mname] = p_ens
        wf_sp[mname] = sp_list
        wf_seeds[mname] = used_ms
        wf_times[mname] = rt_list

    del cache_35, cache_39
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_names_wf = [m for m, _, _ in wf_specs]
    idx_own = firms_names.index("firms_active_t")
    firms_cells = (X_firms[eval_days_pool, :, idx_own] > 0).sum(axis=1)
    masks = [("global", np.ones(len(y_wf), dtype=bool))]
    if int((firms_cells >= 30).sum()) >= 10 and int(y_wf[firms_cells >= 30].sum()) > 0:
        masks.append(("high_ge30", firms_cells >= 30))

    sum_dfs, seed_dfs, boot_dfs = [], [], []
    for sname, smask in masks:
        df_s, df_sd = _summarize_stratum(
            biome, slug, sname, model_names_wf, y_wf, d_wf, smask, wf_ens, wf_sp, wf_seeds, wf_times, n_nodes, n_boot
        )
        df_b = _compute_hist_contrast_table(
            y_wf[smask], d_wf[smask], wf_ens, wf_sp, wf_seeds, smask, R1_CONTRASTS, n_boot=n_boot
        )
        df_b = _attach_hits(df_b, df_s)
        df_b.insert(0, "biome", biome)
        df_b.insert(1, "slug", slug)
        df_b.insert(2, "stratum", sname)
        df_b.insert(3, "n_days", int(smask.sum()))
        df_b.insert(4, "positives", int(y_wf[smask].sum()))
        sum_dfs.append(df_s)
        if len(df_sd) > 0:
            seed_dfs.append(df_sd)
        boot_dfs.append(df_b)

    # --- PART B: Frozen OOT Holdout (full_540d & firms_511d) ---
    print(f"\n  [{slug} OOT] Running Frozen Holdout 2025-2026 (full_35 vs full_35_hist)...", flush=True)
    oot = get_frozen_oot_splits(base.target_dates, inner_val_days, test_start)
    y_oot = base.y[oot.eval_days]
    d_oot = base.target_dates[oot.eval_days]
    mask_firms = np.asarray(d_oot <= pd.Timestamp("2026-06-30"), dtype=bool)

    oot_cache_35 = _prepare_fold_gpu_cache(X_35, base, oot.train_days, oot.val_days, oot.eval_days, n_35, cfg, device)
    oot_cache_39 = _prepare_fold_gpu_cache(X_39, base, oot.train_days, oot.val_days, oot.eval_days, n_39, cfg, device)

    oot_ens: dict[str, np.ndarray] = {}
    oot_sp: dict[str, list[np.ndarray]] = {}
    oot_seeds: dict[str, list[int]] = {}
    oot_times: dict[str, list[float]] = {}
    preds_oot_dir = preds_root / f"{slug}_oot"

    for mname, kind, ms in wf_specs:
        def _run_oot_seed(s: int, _kind: str = kind) -> np.ndarray:
            if _kind == "persistence":
                return predict_burn_persistence(base.y, oot.eval_days, window_days=7, decay=0.7)
            if _kind == "heuristic":
                return predict_heuristic_firms(X_firms[oot.eval_days], firms_names)
            if _kind == "hist_heur":
                return predict_firms_history_heuristic(X_firms, firms_names, oot.eval_days, window_days=7, decay=0.7)
            if _kind == "lgb_35":
                pr, _ = run_lightgbm_fold(X_35, base.y, oot.train_days, oot.val_days, oot.eval_days, lgb_hp, seed=s)
                return pr
            if _kind == "lgb_39":
                pr, _ = run_lightgbm_fold(X_39, base.y, oot.train_days, oot.val_days, oot.eval_days, lgb_hp, seed=s)
                return pr
            if _kind == "xgb_35":
                pr, _ = run_xgboost_fold(X_35, base.y, oot.train_days, oot.val_days, oot.eval_days, xgb_hp, seed=s)
                return pr
            if _kind == "xgb_39":
                pr, _ = run_xgboost_fold(X_39, base.y, oot.train_days, oot.val_days, oot.eval_days, xgb_hp, seed=s)
                return pr
            if _kind == "cnn_35":
                pr, _ = _train_neural_from_cache("cnn_3x3", s, oot_cache_35, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                return pr
            if _kind == "cnn_39":
                pr, _ = _train_neural_from_cache("cnn_3x3", s, oot_cache_39, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                return pr
            if _kind == "gat_35":
                pr, _ = _train_neural_from_cache("gatv2_full", s, oot_cache_35, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                return pr
            pr, _ = _train_neural_from_cache("gatv2_full", s, oot_cache_39, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
            return pr

        p_ens, sp_list, used_ms, rt_list = _load_or_run_model(
            preds_oot_dir / f"{mname}.npz", resume, f"{slug} OOT {mname}", ms, _run_oot_seed, y_oot, d_oot, n_nodes
        )
        oot_ens[mname] = p_ens
        oot_sp[mname] = sp_list
        oot_seeds[mname] = used_ms
        oot_times[mname] = rt_list

    del oot_cache_35, oot_cache_39
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    firms_label = f"firms_{int(mask_firms.sum())}d"
    oot_sum_dfs, oot_boot_dfs = [], []
    for wname, wmask in [("full_540d", np.ones(len(y_oot), dtype=bool)), (firms_label, mask_firms)]:
        df_s, _ = _summarize_stratum(
            biome, slug, wname, model_names_wf, y_oot, d_oot, wmask, oot_ens, oot_sp, oot_seeds, oot_times, n_nodes, n_boot
        )
        df_s = df_s.rename(columns={"stratum": "window"})
        df_b = _compute_hist_contrast_table(
            y_oot[wmask], d_oot[wmask], oot_ens, oot_sp, oot_seeds, wmask, R1_CONTRASTS, n_boot=n_boot
        )
        df_b = _attach_hits(df_b, df_s)
        df_b.insert(0, "window", wname)
        df_b.insert(1, "n_days", int(wmask.sum()))
        df_b.insert(2, "positives", int(y_oot[wmask].sum()))
        oot_sum_dfs.append(df_s)
        oot_boot_dfs.append(df_b)

    df_oot_sum = pd.concat(oot_sum_dfs, ignore_index=True)
    df_oot_boot = pd.concat(oot_boot_dfs, ignore_index=True)
    df_oot_sum.to_csv(tables_dir / "firms_hist_r1_oot_summary.csv", index=False)
    df_oot_boot.to_csv(tables_dir / "firms_hist_r1_oot_bootstrap.csv", index=False)

    print(f"\n  [{slug} OOT full_540d Summary]", flush=True)
    print(
        df_oot_sum[df_oot_sum["window"] == "full_540d"][
            ["model", "ap_ensemble", "roc_auc", "p_at_10", "hits_at_10"]
        ].to_string(index=False),
        flush=True,
    )

    return (
        pd.concat(sum_dfs, ignore_index=True),
        pd.concat(seed_dfs, ignore_index=True),
        pd.concat(boot_dfs, ignore_index=True),
    )


def _run_open_biome(
    rkey: str,
    cfg: dict[str, Any],
    device: torch.device,
    tables_dir: Path,
    preds_root: Path,
    resume: bool,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    slug = BIOME_SLUGS[rkey]
    print(f"\n==================== [{rkey}] Operational 7d FIRMS History ====================", flush=True)

    tuning_log_path = tables_dir / f"{slug}_q1_tuning_log.json"
    if not tuning_log_path.is_file():
        raise FileNotFoundError(f"Missing required per-fold tuning log: {tuning_log_path}")
    tuning_entries = json.loads(tuning_log_path.read_text(encoding="utf-8"))
    tuned_lgb = {int(e["fold_year"]): dict(e["lightgbm_hp"]) for e in tuning_entries}
    tuned_xgb = {int(e["fold_year"]): dict(e["xgboost_hp"]) for e in tuning_entries}
    tuned_cnn = {int(e["fold_year"]): dict(e["cnn_3x3_hp"]) for e in tuning_entries}
    tuned_gat = {int(e["fold_year"]): dict(e["gatv2_full_hp"]) for e in tuning_entries}

    base, X_firms, _manifest = build_open_region_dataset(cfg, rkey, ROOT / "data" / "raw", ROOT / "data" / "processed")
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    n_nodes = int(cfg[rkey]["n_nodes"])
    ev_cfg = cfg["evaluation"]
    seeds_5 = [int(s) for s in ev_cfg["seeds"]]
    seeds_10 = [int(s) for s in ev_cfg["seeds_10"]]
    years = [int(y) for y in cfg[rkey]["walkforward_years"]]
    inner_val_days = int(ev_cfg["inner_val_days"])
    test_start = str(ev_cfg["test_start"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])

    X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
    X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
    X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
    n_39 = n_35 + n_hist4

    wf_splits = {y: get_walkforward_splits(base.target_dates, y, inner_val_days, test_start) for y in years}
    eval_days_pool = np.concatenate([wf_splits[y].eval_days for y in years], axis=0)
    y_pool = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_pool = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))

    print(f"  [{slug}] Caching GPU fold tensors (35f & 39f)...", flush=True)
    cache_35 = {
        y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device)
        for y in years
    }
    cache_39 = {
        y: _prepare_fold_gpu_cache(X_39, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_39, cfg, device)
        for y in years
    }

    specs = [
        ("persistence_7d", "persistence", [42]),
        ("heuristic_firms", "heuristic", [42]),
        ("firms_hist7d_heuristic", "hist_heur", [42]),
        ("lightgbm_tuned", "lgb_35", seeds_10),
        ("lightgbm_full_35_hist", "lgb_39", seeds_10),
        ("xgboost_tuned", "xgb_35", seeds_10),
        ("xgboost_full_35_hist", "xgb_39", seeds_10),
        ("cnn_3x3_tuned", "cnn_35", seeds_10),
        ("cnn_3x3_hist", "cnn_39", seeds_10),
        ("gatv2_full_tuned", "gat_35", seeds_5),
        ("gatv2_full_hist", "gat_39", seeds_5),
    ]

    ens_preds: dict[str, np.ndarray] = {}
    seed_preds: dict[str, list[np.ndarray]] = {}
    seeds_used: dict[str, list[int]] = {}
    runtimes_used: dict[str, list[float]] = {}
    preds_dir = preds_root / slug

    for mname, kind, ms in specs:
        def _run_seed(s: int, _kind: str = kind) -> np.ndarray:
            parts = []
            for y in years:
                sp = wf_splits[y]
                if _kind == "persistence":
                    pr = predict_burn_persistence(base.y, sp.eval_days, window_days=7, decay=0.7)
                elif _kind == "heuristic":
                    pr = predict_heuristic_firms(X_firms[sp.eval_days], firms_names)
                elif _kind == "hist_heur":
                    pr = predict_firms_history_heuristic(X_firms, firms_names, sp.eval_days, window_days=7, decay=0.7)
                elif _kind == "lgb_35":
                    pr, _ = run_lightgbm_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                elif _kind == "lgb_39":
                    pr, _ = run_lightgbm_fold(X_39, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                elif _kind == "xgb_35":
                    pr, _ = run_xgboost_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_xgb[y], seed=s)
                elif _kind == "xgb_39":
                    pr, _ = run_xgboost_fold(X_39, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_xgb[y], seed=s)
                elif _kind == "cnn_35":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, cache_35[y], base_gnn_hp, tuned_cnn[y], device, batch_size=64)
                elif _kind == "cnn_39":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, cache_39[y], base_gnn_hp, tuned_cnn[y], device, batch_size=64)
                elif _kind == "gat_35":
                    pr, _ = _train_neural_from_cache("gatv2_full", s, cache_35[y], base_gnn_hp, tuned_gat[y], device, batch_size=64)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, cache_39[y], base_gnn_hp, tuned_gat[y], device, batch_size=64)
                parts.append(pr)
            return np.concatenate(parts, axis=0)

        p_ens, sp_list, used_ms, rt_list = _load_or_run_model(
            preds_dir / f"{mname}.npz", resume, f"{slug} {mname}", ms, _run_seed, y_pool, d_pool, n_nodes
        )
        ens_preds[mname] = p_ens
        seed_preds[mname] = sp_list
        seeds_used[mname] = used_ms
        runtimes_used[mname] = rt_list

    del cache_35, cache_39
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_names = [m for m, _, _ in specs]
    idx_own = firms_names.index("firms_active_t")
    firms_cells = (X_firms[eval_days_pool, :, idx_own] > 0).sum(axis=1)
    masks = [("global", np.ones(len(y_pool), dtype=bool))]
    if int((firms_cells >= 30).sum()) >= 10 and int(y_pool[firms_cells >= 30].sum()) > 0:
        masks.append(("high_ge30", firms_cells >= 30))

    sum_dfs, seed_dfs, boot_dfs = [], [], []
    for sname, smask in masks:
        df_s, df_sd = _summarize_stratum(
            rkey, slug, sname, model_names, y_pool, d_pool, smask, ens_preds, seed_preds, seeds_used, runtimes_used, n_nodes, n_boot
        )
        df_b = _compute_hist_contrast_table(
            y_pool[smask], d_pool[smask], ens_preds, seed_preds, seeds_used, smask, OPEN_CONTRASTS, n_boot=n_boot
        )
        df_b = _attach_hits(df_b, df_s)
        df_b.insert(0, "biome", rkey)
        df_b.insert(1, "slug", slug)
        df_b.insert(2, "stratum", sname)
        df_b.insert(3, "n_days", int(smask.sum()))
        df_b.insert(4, "positives", int(y_pool[smask].sum()))
        sum_dfs.append(df_s)
        if len(df_sd) > 0:
            seed_dfs.append(df_sd)
        boot_dfs.append(df_b)

    return (
        pd.concat(sum_dfs, ignore_index=True),
        pd.concat(seed_dfs, ignore_index=True),
        pd.concat(boot_dfs, ignore_index=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--biomes",
        nargs="+",
        default=[
            "region1_cordoba",
            "region2_corrientes",
            "region3_chaco_seco",
            "region4_delta_parana",
            "region5_chaco_oriental",
        ],
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t_all = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_root = ROOT / "results" / "preds_hist"
    preds_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Operational 7d FIRMS History Suite (full_35_hist) | device={device} | biomes={args.biomes} ===", flush=True)

    sum_path = tables_dir / "firms_hist_all5_summary.csv"
    seed_path = tables_dir / "firms_hist_all5_by_seed.csv"
    boot_path = tables_dir / "firms_hist_all5_bootstrap.csv"

    for rkey in args.biomes:
        if rkey == "region1_cordoba":
            df_sum, df_seed, df_boot = _run_region1(cfg, device, tables_dir, preds_root, args.resume, args.n_boot)
        else:
            df_sum, df_seed, df_boot = _run_open_biome(rkey, cfg, device, tables_dir, preds_root, args.resume, args.n_boot)

        _save_incremental_csv(sum_path, df_sum, ["biome", "stratum", "model"])
        _save_incremental_csv(seed_path, df_seed, ["biome", "stratum", "model", "seed"])
        _save_incremental_csv(boot_path, df_boot, ["biome", "stratum", "model_a", "model_b"])

        g = df_sum[df_sum["stratum"] == "global"]
        print(f"\n--- [{rkey}] GLOBAL SUMMARY (updated {sum_path.name}) ---", flush=True)
        print(g[["model", "ap_seed_mean", "ap_ensemble", "roc_auc", "p_at_10", "hits_at_10", "mean_runtime_sec"]].to_string(index=False), flush=True)

        gb = df_boot[df_boot["stratum"] == "global"]
        print(f"--- [{rkey}] GLOBAL BOOTSTRAP (B={args.n_boot}) ---", flush=True)
        print(gb[["model_a", "model_b", "delta_ap", "p_ap_7d", "p_holm_ap_7d", "p_ap_14d", "p_holm_ap_14d", "paired_t_p"]].to_string(index=False), flush=True)

    print(f"\n=== ALL FIRMS-HISTORY BENCHMARKS COMPLETE in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
