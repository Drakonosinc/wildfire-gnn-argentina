"""Unified Q1 multi-biome benchmark suite (optimized for Colab T4 GPU with fold caching & checkpointing).

Implements:
- Canadian FWI (Van Wagner, 1987) & strictly causal 7-day burn persistence baselines
- Symmetric causal per-fold val_days tuning (6-config grid per family: LightGBM, XGBoost, MLP, CNN 3x3, GATv2 Full)
- 10-seed Walk-Forward (2022-2024) evaluation across 17 model-regime configurations with GPU fold-tensor caching
- Dual 7-day & 14-day moving-block bootstrap (B=10,000, Holm-Bonferroni) + 10-seed paired t-test & Wilcoxon
- Ex-ante day-t FIRMS stratification (quiet/low/moderate/high >=30), threshold sensitivity (>=20,25,30,40), and per-year breakdown
- Optional 5-draw thinning & quiet-day composition control (--run-thinning)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_corrientes_v2_final import paired_block_bootstrap_mc  # noqa: E402
from run_gnn_colab import _slice_edge_attr, build_batched_edge_index, set_seed  # noqa: E402
from run_q2_hardening import _predict_logits_dyn, _scale_graph_split  # noqa: E402
from run_reviewer_hardening import add_2hop_firms_features, holm_bonferroni  # noqa: E402
from wildfire_gnn.baselines import (  # noqa: E402
    predict_heuristic_firms,
    run_lightgbm_fold,
    run_logreg_fold,
    run_xgboost_fold,
)
from wildfire_gnn.data import (  # noqa: E402
    fit_edge_scaler,
    fit_feature_scaler,
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.fwi import compute_fwi_grid, predict_burn_persistence  # noqa: E402
from wildfire_gnn.metrics import apply_platt_scaler, compute_fold_metrics, fit_platt_scaler, sigmoid_np  # noqa: E402
from wildfire_gnn.models_gnn import build_neural_model  # noqa: E402
from wildfire_gnn.region2_ingest import build_open_region_dataset  # noqa: E402


DISPLAY_NAMES_Q1 = {
    "fwi_raw": "Canadian FWI (Zero-ML)",
    "persistence_7d": "Burn Persistence 7d (Zero-ML)",
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "logreg_full_35": "Logistic Regression (Full 35)",
    "lightgbm_base_25": "LightGBM (Base 25)",
    "lightgbm_tuned": "LightGBM (Full 35, Tuned)",
    "lightgbm_full_35_fwi": "LightGBM (Full 35 + FWI)",
    "lightgbm_full_38_2hop": "LightGBM (Full 35 + 2-Hop)",
    "xgboost_tuned": "XGBoost (Full 35, Tuned)",
    "mlp_tuned": "MLP (Full 35, Tuned)",
    "cnn_3x3_tuned": "CNN 3x3 (Full 35, Tuned)",
    "gatv2_1layer": "GATv2 1-Layer (Full 35)",
    "gatv2_topo_only": "GATv2 Topo-Only (Full 35)",
    "gatv2_dist_only": "GATv2 Dist-Only [d] (Full 35)",
    "gatv2_elev_only": "GATv2 Elev-Only [dz] (Full 35)",
    "gatv2_nowind": "GATv2 No-Wind [d, dz] (Full 35)",
    "gatv2_full_tuned": "GATv2 Full (Full 35, Tuned)",
}

LGB_GRID_6 = [
    {"num_leaves": 15, "max_depth": 5, "min_child_samples": 80, "reg_lambda": 3.5},
    {"num_leaves": 31, "max_depth": 6, "min_child_samples": 80, "reg_lambda": 3.5},
    {"num_leaves": 63, "max_depth": 8, "min_child_samples": 80, "reg_lambda": 3.5},
    {"num_leaves": 31, "max_depth": 6, "min_child_samples": 20, "reg_lambda": 3.5},
    {"num_leaves": 47, "max_depth": 7, "min_child_samples": 241, "reg_lambda": 3.7},
    {"num_leaves": 63, "max_depth": 8, "min_child_samples": 20, "reg_lambda": 1.0},
]

XGB_GRID_6 = [
    {"max_depth": 4, "min_child_weight": 20, "reg_lambda": 3.5},
    {"max_depth": 6, "min_child_weight": 20, "reg_lambda": 3.5},
    {"max_depth": 8, "min_child_weight": 20, "reg_lambda": 3.5},
    {"max_depth": 6, "min_child_weight": 5, "reg_lambda": 3.5},
    {"max_depth": 6, "min_child_weight": 50, "reg_lambda": 3.5},
    {"max_depth": 4, "min_child_weight": 5, "reg_lambda": 1.0},
]

NEURAL_GRID_6 = [
    {"learning_rate": 1.5e-3, "dropout": 0.05, "pos_weight_scale": 0.25},
    {"learning_rate": 1.5e-3, "dropout": 0.115, "pos_weight_scale": 0.25},
    {"learning_rate": 2.8e-3, "dropout": 0.05, "pos_weight_scale": 0.25},
    {"learning_rate": 2.8e-3, "dropout": 0.115, "pos_weight_scale": 0.25},
    {"learning_rate": 2.8e-3, "dropout": 0.20, "pos_weight_scale": 0.50},
    {"learning_rate": 5.0e-3, "dropout": 0.115, "pos_weight_scale": 0.25},
]

MAIN_CONTRASTS = [
    ("gatv2_full_tuned", "lightgbm_tuned"),
    ("gatv2_full_tuned", "cnn_3x3_tuned"),
    ("gatv2_full_tuned", "mlp_tuned"),
    ("gatv2_full_tuned", "xgboost_tuned"),
    ("gatv2_full_tuned", "gatv2_1layer"),
    ("gatv2_full_tuned", "gatv2_topo_only"),
    ("gatv2_full_tuned", "gatv2_dist_only"),
    ("gatv2_full_tuned", "gatv2_elev_only"),
    ("gatv2_full_tuned", "gatv2_nowind"),
    ("gatv2_full_tuned", "lightgbm_full_35_fwi"),
    ("gatv2_full_tuned", "lightgbm_full_38_2hop"),
    ("gatv2_nowind", "gatv2_topo_only"),
    ("gatv2_dist_only", "gatv2_topo_only"),
    ("gatv2_elev_only", "gatv2_topo_only"),
    ("cnn_3x3_tuned", "lightgbm_tuned"),
    ("cnn_3x3_tuned", "mlp_tuned"),
    ("gatv2_1layer", "mlp_tuned"),
    ("lightgbm_full_35_fwi", "lightgbm_tuned"),
    ("lightgbm_full_38_2hop", "lightgbm_tuned"),
    ("fwi_raw", "persistence_7d"),
]


def _prepare_fold_gpu_cache(
    X_arr: np.ndarray,
    base: Any,
    train_days: np.ndarray,
    val_days: np.ndarray,
    eval_days: np.ndarray,
    feat_names: list[str],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Pre-scale and cache one fold's node & edge tensors on GPU for reuse across tuning & seeds."""
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    scale_idx, x_mean, x_std = fit_feature_scaler(X_arr, train_days, feat_names, unscaled_cols)
    edge_mean, edge_std = fit_edge_scaler(base, train_days)

    X_tr, EA_tr_full, Y_tr = _scale_graph_split(
        X_arr, base, train_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )
    X_va, EA_va_full, Y_va = _scale_graph_split(
        X_arr, base, val_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )
    X_ev, EA_ev_full, _ = _scale_graph_split(
        X_arr, base, eval_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )
    ei = torch.as_tensor(base.edge_index, dtype=torch.long, device=device)
    y_va_np = Y_va.detach().cpu().numpy().astype(np.uint8).ravel()
    pos = int((Y_tr > 0.5).sum().item())
    neg = int(Y_tr.numel() - pos)
    return {
        "X_tr": X_tr,
        "EA_tr_full": EA_tr_full,
        "Y_tr": Y_tr,
        "X_va": X_va,
        "EA_va_full": EA_va_full,
        "y_va_np": y_va_np,
        "X_ev": X_ev,
        "EA_ev_full": EA_ev_full,
        "ei": ei,
        "pos_neg_ratio": float(neg / max(1, pos)),
        "edge_cache": {},
    }


def _train_neural_from_cache(
    arch: str,
    seed: int,
    cache: dict[str, Any],
    base_gnn_hp: dict[str, Any],
    override_hp: dict[str, Any],
    device: torch.device,
    eval_target: str = "eval",
    batch_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Train & Platt-calibrate one neural model directly from cached GPU tensors."""
    hp = dict(base_gnn_hp)
    hp.update(override_hp)

    X_tr = cache["X_tr"]
    Y_tr = cache["Y_tr"]
    X_va = cache["X_va"]
    y_va_np = cache["y_va_np"]
    ei = cache["ei"]
    edge_cache = cache["edge_cache"]

    EA_tr = _slice_edge_attr(cache["EA_tr_full"], arch)
    EA_va = _slice_edge_attr(cache["EA_va_full"], arch)
    X_ev = X_va if eval_target == "val" else cache["X_ev"]
    EA_ev = EA_va if eval_target == "val" else _slice_edge_attr(cache["EA_ev_full"], arch)

    n_tr, n_nodes, in_channels = X_tr.shape
    bs = int(batch_size) if device.type == "cuda" else 8
    inf_bs = max(bs * 2, 128) if device.type == "cuda" else 16

    set_seed(seed)
    model = build_neural_model(arch, in_channels, hp).to(device)
    pos_weight_t = torch.tensor(
        cache["pos_neg_ratio"] * float(hp["pos_weight_scale"]),
        device=device,
        dtype=torch.float32,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
    )

    best_val_ap = -1.0
    best_state = None
    patience_left = int(hp["patience"])
    t0 = time.perf_counter()

    for _epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            cur_bs = int(idx.shape[0])
            if cur_bs not in edge_cache:
                edge_cache[cur_bs] = build_batched_edge_index(ei, n_nodes, cur_bs)
            xb = X_tr[idx].reshape(cur_bs * n_nodes, in_channels)
            yb = Y_tr[idx].reshape(cur_bs * n_nodes)
            eab = EA_tr[idx].reshape(cur_bs * ei.shape[1], EA_tr.shape[-1]) if EA_tr is not None else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, edge_cache[cur_bs], eab)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        va_logits = _predict_logits_dyn(model, X_va, EA_va, ei, edge_cache, inf_bs)
        val_ap = float(average_precision_score(y_va_np, sigmoid_np(va_logits).ravel()))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = int(hp["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_logits = _predict_logits_dyn(model, X_va, EA_va, ei, edge_cache, inf_bs)
    if eval_target == "val":
        ev_logits = va_logits
    else:
        ev_logits = _predict_logits_dyn(model, X_ev, EA_ev, ei, edge_cache, inf_bs)
    elapsed = time.perf_counter() - t0
    a_platt, b_platt = fit_platt_scaler(va_logits, y_va_np)
    return apply_platt_scaler(ev_logits, a_platt, b_platt), float(elapsed)


def _seed_paired_stats(aps_a: list[float], aps_b: list[float]) -> dict[str, float]:
    if len(aps_a) < 2 or len(aps_b) < 2 or len(aps_a) != len(aps_b):
        return {
            "seed_delta_mean": float("nan"),
            "seed_delta_sd": float("nan"),
            "paired_t_p": float("nan"),
            "wilcoxon_p": float("nan"),
        }
    diffs = np.asarray(aps_a, dtype=np.float64) - np.asarray(aps_b, dtype=np.float64)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1))
    t_p = float(ttest_rel(aps_a, aps_b).pvalue) if sd_d > 0 else 1.0
    try:
        w_p = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0.0) else 1.0
    except ValueError:
        w_p = 1.0
    return {
        "seed_delta_mean": mean_d,
        "seed_delta_sd": sd_d,
        "paired_t_p": t_p,
        "wilcoxon_p": w_p,
    }


def _tune_gbdt_fold(
    kind: str,
    X_arr: np.ndarray,
    y_all: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    """Causal per-fold 6-config tuning scored strictly on inner val_days AP."""
    y_va = y_all[val_days].ravel()
    best_ap = -1.0
    best_hp: dict[str, Any] = {}
    grid = LGB_GRID_6 if kind == "lightgbm" else XGB_GRID_6

    for cand in grid:
        hp_c = {
            "learning_rate": 0.03,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.05,
            "max_bin": 127,
            "n_estimators": 600,
            "early_stopping_rounds": 50,
            **cand,
        }
        if kind == "lightgbm":
            pr, _ = run_lightgbm_fold(X_arr, y_all, train_days, val_days, val_days, hp_c, seed=seed)
        else:
            pr, _ = run_xgboost_fold(X_arr, y_all, train_days, val_days, val_days, hp_c, seed=seed)
        ap = float(average_precision_score(y_va, pr.ravel()))
        if ap > best_ap:
            best_ap = ap
            best_hp = hp_c
    return best_hp, best_ap


def _tune_neural_fold_cached(
    arch: str,
    cache: dict[str, Any],
    base_gnn_hp: dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    """Causal per-fold 6-config tuning using pre-cached GPU fold tensors."""
    y_va = cache["y_va_np"]
    best_ap = -1.0
    best_hp: dict[str, Any] = {}
    for cand in NEURAL_GRID_6:
        pr_cal, _ = _train_neural_from_cache(arch, seed, cache, base_gnn_hp, cand, device, eval_target="val", batch_size=64)
        ap = float(average_precision_score(y_va, pr_cal.ravel()))
        if ap > best_ap:
            best_ap = ap
            best_hp = dict(cand)
    return best_hp, best_ap


def _compute_contrast_table(
    y_sub: np.ndarray,
    d_sub: pd.DatetimeIndex,
    ens_preds: dict[str, np.ndarray],
    seed_preds: dict[str, list[np.ndarray]],
    mask: np.ndarray,
    contrasts: list[tuple[str, str]],
    n_boot: int = 10000,
) -> pd.DataFrame:
    rows = []
    for ma, mb in contrasts:
        b7 = paired_block_bootstrap_mc(y_sub, ens_preds[ma][mask], ens_preds[mb][mask], d_sub, k=10, n_boot=n_boot, block_days=7, seed=42)
        b14 = paired_block_bootstrap_mc(y_sub, ens_preds[ma][mask], ens_preds[mb][mask], d_sub, k=10, n_boot=n_boot, block_days=14, seed=42)

        aps_a = [float(average_precision_score(y_sub.ravel(), p[mask].ravel())) for p in seed_preds[ma]]
        aps_b = [float(average_precision_score(y_sub.ravel(), p[mask].ravel())) for p in seed_preds[mb]]
        s_stats = _seed_paired_stats(aps_a, aps_b)

        rows.append(
            {
                "model_a": ma,
                "model_b": mb,
                "delta_ap": b7["delta_ap"],
                "ap_a": b7["ap_a"],
                "ap_b": b7["ap_b"],
                "ci95_low_7d": b7["delta_ap_ci_low"],
                "ci95_high_7d": b7["delta_ap_ci_high"],
                "ci90_low_7d": b7.get("delta_ap_ci90_low", float("nan")),
                "ci90_high_7d": b7.get("delta_ap_ci90_high", float("nan")),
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


def _run_multidraw_thinning(
    slug: str,
    X_35: np.ndarray,
    fnames: list[str],
    base: Any,
    wf_splits: dict[int, Any],
    years: list[int],
    y_pool: np.ndarray,
    d_pool: pd.DatetimeIndex,
    tuned_lgb: dict[int, dict[str, Any]],
    tuned_cnn: dict[int, dict[str, Any]],
    tuned_gat: dict[int, dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    tables_dir: Path,
) -> None:
    """5-draw thinning & composition control comparing LightGBM, CNN 3x3, and GATv2 Full (3 seeds/draw)."""
    print(f"\n=== [{slug}] STEP 5: 5-Draw Thinning & Composition Controls ===", flush=True)
    draw_seeds = [11, 22, 33, 44, 55]
    model_seeds = [42, 123, 2024]
    base_gnn_hp = cfg["hyperparameters"]["gnn"]
    n_nodes = int(base.y.shape[1])

    rows = []
    for cond in ("thin_pos_10pct", "uniform_vol_matched", "quiet_share_matched"):
        for d_idx, ds in enumerate(draw_seeds):
            t_d = time.perf_counter()
            rng = np.random.default_rng(ds * 100 + d_idx)
            fold_train_sub: dict[int, np.ndarray] = {}
            tr_prevs, tr_qshares, tr_counts = [], [], []

            for y in years:
                tr_days = wf_splits[y].train_days
                day_pos = base.y[tr_days].sum(axis=1)
                pos_days = tr_days[day_pos > 0]
                zero_days = tr_days[day_pos == 0]

                n_pos_keep = max(10, int(round(0.10 * len(pos_days))))
                n_total_keep = len(zero_days) + n_pos_keep

                if cond == "thin_pos_10pct":
                    keep_pos = rng.choice(pos_days, size=n_pos_keep, replace=False)
                    sub = np.sort(np.concatenate([zero_days, keep_pos]))
                elif cond == "uniform_vol_matched":
                    sub = np.sort(rng.choice(tr_days, size=min(n_total_keep, len(tr_days)), replace=False))
                else:
                    n_zero_keep = min(len(zero_days), int(round(0.52 * n_total_keep)))
                    n_act_keep = min(len(pos_days), n_total_keep - n_zero_keep)
                    k_z = rng.choice(zero_days, size=n_zero_keep, replace=False)
                    k_a = rng.choice(pos_days, size=n_act_keep, replace=False)
                    sub = np.sort(np.concatenate([k_z, k_a]))

                fold_train_sub[y] = sub
                tr_prevs.append(float(base.y[sub].mean()))
                tr_qshares.append(float((base.y[sub].sum(axis=1) == 0).mean()))
                tr_counts.append(int(len(sub)))

            # Build per-fold GPU caches once per draw for CNN + GATv2 reuse across seeds
            draw_caches = {
                y: _prepare_fold_gpu_cache(X_35, base, fold_train_sub[y], wf_splits[y].val_days, wf_splits[y].eval_days, fnames, cfg, device)
                for y in years
            }

            for mname in ("lightgbm_tuned", "cnn_3x3_tuned", "gatv2_full_tuned"):
                sp_list = []
                for ms in model_seeds:
                    fp = []
                    for y in years:
                        sp = wf_splits[y]
                        if mname == "lightgbm_tuned":
                            pr, _ = run_lightgbm_fold(X_35, base.y, fold_train_sub[y], sp.val_days, sp.eval_days, tuned_lgb[y], seed=ms)
                        elif mname == "cnn_3x3_tuned":
                            pr, _ = _train_neural_from_cache("cnn_3x3", ms, draw_caches[y], base_gnn_hp, tuned_cnn[y], device, batch_size=64)
                        else:
                            pr, _ = _train_neural_from_cache("gatv2_full", ms, draw_caches[y], base_gnn_hp, tuned_gat[y], device, batch_size=64)
                        fp.append(pr)
                    sp_list.append(np.concatenate(fp, axis=0))
                p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
                em = compute_fold_metrics(y_pool, p_ens, d_pool, n_nodes=n_nodes, top_k=(10,))
                rows.append(
                    {
                        "condition": cond,
                        "draw_seed": ds,
                        "model": mname,
                        "mean_train_days": float(np.mean(tr_counts)),
                        "mean_train_prevalence": float(np.mean(tr_prevs)),
                        "mean_quiet_day_share": float(np.mean(tr_qshares)),
                        "ap_ensemble": float(em["ap"]),
                        "p_at_10": float(em["precision_at_10"]),
                        "roc_auc": float(em["roc_auc"]),
                    }
                )
            del draw_caches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(tables_dir / f"{slug}_q1_multidraw_thinning.csv", index=False)
            print(f"  [thinning] {cond} draw={ds} done ({time.perf_counter()-t_d:.1f}s)", flush=True)

    df_th = pd.DataFrame(rows)
    print(f"\n[{slug}] Multi-draw thinning mean summary:", flush=True)
    print(
        df_th.groupby(["condition", "model"])[["mean_train_prevalence", "mean_quiet_day_share", "ap_ensemble", "p_at_10"]]
        .agg(["mean", "std"])
        .to_string(),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True, help="Config key, e.g. region2_corrientes, region3_chaco_seco, region4_delta_parana")
    parser.add_argument("--run-thinning", action="store_true", help="Run 5-draw thinning & composition controls")
    parser.add_argument("--resume", action="store_true", help="Resume from saved tuning log and per-model .npz prediction caches")
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    reg_cfg = cfg[args.region]
    slug = str(reg_cfg.get("slug", args.region))
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    preds_dir = ROOT / "results" / "preds" / f"{slug}_q1"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Q1 Biome Suite (Optimized): {reg_cfg['name']} ({slug}) | device={device} ===", flush=True)

    base, X_firms, _manifest = build_open_region_dataset(cfg, args.region, raw_dir, proc_dir)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    base_gnn_hp = cfg["hyperparameters"]["gnn"]
    ev_cfg = cfg["evaluation"]
    seeds_10 = [int(s) for s in ev_cfg["seeds_10"]]
    years = [int(y) for y in reg_cfg["walkforward_years"]]
    n_nodes = int(reg_cfg["n_nodes"])
    grid_n = int(reg_cfg["grid_n"])

    # Compute Canadian FWI from day-t NASA POWER covariates in X_base[:, :, 0:5]
    wind_kmh = np.hypot(base.X_base[:, :, 3], base.X_base[:, :, 4]) * 3.6
    fwi_dict = compute_fwi_grid(
        temp_c=base.X_base[:, :, 0],
        rh_pct=base.X_base[:, :, 1],
        rain_mm=base.X_base[:, :, 2],
        wind_kmh=wind_kmh,
        months=base.input_dates.month.to_numpy(dtype=np.int64),
        southern_hemisphere=True,
    )
    fwi_arr = fwi_dict["fwi"][:, :, None]

    X_25, n_25 = select_regime_features(base.X_base, X_firms, "base_25", cfg)
    X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
    X_36_fwi = np.ascontiguousarray(np.concatenate([X_35, fwi_arr], axis=-1), dtype=np.float32)
    X_2hop, n_2hop = add_2hop_firms_features(X_firms, firms_names, grid_n=grid_n)
    X_38 = np.ascontiguousarray(np.concatenate([X_35, X_2hop], axis=-1), dtype=np.float32)

    wf_splits = {
        y: get_walkforward_splits(base.target_dates, y, int(ev_cfg["inner_val_days"]), "2026-01-01")
        for y in years
    }
    eval_days_pool = np.concatenate([wf_splits[y].eval_days for y in years], axis=0)
    y_pool = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_pool = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))
    eval_years_pool = np.concatenate([np.full(len(wf_splits[y].eval_days), y, dtype=np.int32) for y in years], axis=0)

    # Pre-scale & cache GPU tensors once per fold (reused across Step 1 tuning & ALL Step 2 neural models!)
    print(f"\n=== [{slug}] Caching pre-scaled GPU fold tensors for {years} ===", flush=True)
    fold_caches = {
        y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device)
        for y in years
    }

    # ------------------------------------------------------------------
    # STEP 1: Symmetric causal per-fold tuning (6 configs per family)
    # ------------------------------------------------------------------
    print(f"\n=== [{slug}] STEP 1: Symmetric Causal Tuning (6 configs x 5 families x 3 folds) ===", flush=True)
    tuned_lgb: dict[int, dict[str, Any]] = {}
    tuned_xgb: dict[int, dict[str, Any]] = {}
    tuned_mlp: dict[int, dict[str, Any]] = {}
    tuned_cnn: dict[int, dict[str, Any]] = {}
    tuned_gat: dict[int, dict[str, Any]] = {}
    tuning_log_path = tables_dir / f"{slug}_q1_tuning_log.json"
    tuning_logs: list[dict[str, Any]] = []
    cached_tune_years: set[int] = set()
    if args.resume and tuning_log_path.is_file():
        tuning_logs = json.loads(tuning_log_path.read_text(encoding="utf-8"))
        for entry in tuning_logs:
            fy = int(entry["fold_year"])
            tuned_lgb[fy] = dict(entry["lightgbm_hp"])
            tuned_xgb[fy] = dict(entry["xgboost_hp"])
            tuned_mlp[fy] = dict(entry["mlp_hp"])
            tuned_cnn[fy] = dict(entry["cnn_3x3_hp"])
            tuned_gat[fy] = dict(entry["gatv2_full_hp"])
            cached_tune_years.add(fy)
        print(f"  [resume] Loaded cached tuning log for folds: {sorted(cached_tune_years)}", flush=True)

    for y in years:
        if y in cached_tune_years:
            print(f"  [tune fold={y}] skipped (loaded from cache)", flush=True)
            continue
        sp = wf_splits[y]
        t0 = time.perf_counter()
        t_a = time.perf_counter()
        tuned_lgb[y], ap_lgb = _tune_gbdt_fold("lightgbm", X_35, base.y, sp.train_days, sp.val_days, seed=42)
        dt_lgb = time.perf_counter() - t_a
        t_a = time.perf_counter()
        tuned_xgb[y], ap_xgb = _tune_gbdt_fold("xgboost", X_35, base.y, sp.train_days, sp.val_days, seed=42)
        dt_xgb = time.perf_counter() - t_a
        t_a = time.perf_counter()
        tuned_mlp[y], ap_mlp = _tune_neural_fold_cached("mlp", fold_caches[y], base_gnn_hp, device, seed=42)
        dt_mlp = time.perf_counter() - t_a
        t_a = time.perf_counter()
        tuned_cnn[y], ap_cnn = _tune_neural_fold_cached("cnn_3x3", fold_caches[y], base_gnn_hp, device, seed=42)
        dt_cnn = time.perf_counter() - t_a
        t_a = time.perf_counter()
        tuned_gat[y], ap_gat = _tune_neural_fold_cached("gatv2_full", fold_caches[y], base_gnn_hp, device, seed=42)
        dt_gat = time.perf_counter() - t_a

        tuning_logs.append(
            {
                "fold_year": y,
                "lightgbm_val_ap": ap_lgb,
                "lightgbm_hp": tuned_lgb[y],
                "lightgbm_sec": dt_lgb,
                "xgboost_val_ap": ap_xgb,
                "xgboost_hp": tuned_xgb[y],
                "xgboost_sec": dt_xgb,
                "mlp_val_ap": ap_mlp,
                "mlp_hp": tuned_mlp[y],
                "mlp_sec": dt_mlp,
                "cnn_3x3_val_ap": ap_cnn,
                "cnn_3x3_hp": tuned_cnn[y],
                "cnn_3x3_sec": dt_cnn,
                "gatv2_full_val_ap": ap_gat,
                "gatv2_full_hp": tuned_gat[y],
                "gatv2_full_sec": dt_gat,
                "elapsed_sec": float(time.perf_counter() - t0),
            }
        )
        # Incremental checkpoint after EVERY fold
        (tables_dir / f"{slug}_q1_tuning_log.json").write_text(json.dumps(tuning_logs, indent=2), encoding="utf-8")
        print(
            f"  [tune fold={y}] val_AP: LGB={ap_lgb:.4f}({dt_lgb:.0f}s) XGB={ap_xgb:.4f}({dt_xgb:.0f}s) "
            f"MLP={ap_mlp:.4f}({dt_mlp:.0f}s) CNN={ap_cnn:.4f}({dt_cnn:.0f}s) GAT={ap_gat:.4f}({dt_gat:.0f}s)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP 2: Unified 10-seed Walk-Forward across 17 configurations
    # ------------------------------------------------------------------
    print(f"\n=== [{slug}] STEP 2: Unified 10-Seed Walk-Forward (17 Models) ===", flush=True)
    specs = [
        ("fwi_raw", "fwi"),
        ("persistence_7d", "persistence"),
        ("heuristic_firms", "heuristic"),
        ("logreg_full_35", "logreg"),
        ("lightgbm_base_25", "lgb_base"),
        ("lightgbm_tuned", "lgb_tuned"),
        ("lightgbm_full_35_fwi", "lgb_fwi"),
        ("lightgbm_full_38_2hop", "lgb_2hop"),
        ("xgboost_tuned", "xgb_tuned"),
        ("mlp_tuned", "mlp"),
        ("cnn_3x3_tuned", "cnn_3x3"),
        ("gatv2_1layer", "gatv2_1layer"),
        ("gatv2_topo_only", "gatv2_noedge_attr"),
        ("gatv2_dist_only", "gatv2_dist_only"),
        ("gatv2_elev_only", "gatv2_elev_only"),
        ("gatv2_nowind", "gatv2_nowind"),
        ("gatv2_full_tuned", "gatv2_full"),
    ]

    ens_preds: dict[str, np.ndarray] = {}
    seed_preds: dict[str, list[np.ndarray]] = {}
    by_seed_rows = []
    summary_rows = []

    for mname, kind in specs:
        m_seeds = [42] if kind in ("fwi", "persistence", "heuristic", "logreg") else seeds_10
        cache_path = preds_dir / f"{mname}.npz"
        if args.resume and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                p_ens = cached["ens_pred"].astype(np.float32)
                sp_arr = cached["seed_preds"].astype(np.float32)
                loaded_seeds = [int(x) for x in cached["seeds"].tolist()]
                loaded_times = [float(x) for x in cached["runtimes"].tolist()]
            sp_list = [sp_arr[i] for i in range(sp_arr.shape[0])]
            s_aps, s_p10s, s_times = [], [], loaded_times
            for i, s in enumerate(loaded_seeds):
                sm = compute_fold_metrics(y_pool, sp_list[i], d_pool, n_nodes=n_nodes, top_k=(10,))
                s_aps.append(float(sm["ap"]))
                s_p10s.append(float(sm["precision_at_10"]))
                by_seed_rows.append(
                    {
                        "model": mname,
                        "seed": s,
                        "ap": float(sm["ap"]),
                        "roc_auc": float(sm["roc_auc"]),
                        "p_at_10": float(sm["precision_at_10"]),
                        "hits_at_10": int(sm["hits_at_10"]),
                        "brier": float(sm["brier"]),
                        "ece_15": float(sm["ece_15"]),
                        "runtime_sec": float(loaded_times[i]),
                    }
                )
            m_seeds = loaded_seeds
            print(f"    [{slug}] {mname} loaded from cache ({len(m_seeds)} seeds)", flush=True)
        else:
            sp_list, s_aps, s_p10s, s_times = [], [], [], []
            for s in m_seeds:
                t_s = time.perf_counter()
                fp = []
                for y in years:
                    sp = wf_splits[y]
                    if kind == "fwi":
                        pr = fwi_dict["fwi"][sp.eval_days]
                    elif kind == "persistence":
                        pr = predict_burn_persistence(base.y, sp.eval_days, window_days=7, decay=0.7)
                    elif kind == "heuristic":
                        pr = predict_heuristic_firms(X_firms[sp.eval_days], firms_names)
                    elif kind == "logreg":
                        s_idx, xm, xs = fit_feature_scaler(X_35, sp.train_days, n_35, unscaled_cols)
                        pr, _ = run_logreg_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, s_idx, xm, xs, cfg["hyperparameters"]["logreg"], seed=s)
                    elif kind == "lgb_base":
                        pr, _ = run_lightgbm_fold(X_25, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                    elif kind == "lgb_tuned":
                        pr, _ = run_lightgbm_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                    elif kind == "lgb_fwi":
                        pr, _ = run_lightgbm_fold(X_36_fwi, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                    elif kind == "lgb_2hop":
                        pr, _ = run_lightgbm_fold(X_38, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb[y], seed=s)
                    elif kind == "xgb_tuned":
                        pr, _ = run_xgboost_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, tuned_xgb[y], seed=s)
                    elif kind == "mlp":
                        pr, _ = _train_neural_from_cache("mlp", s, fold_caches[y], base_gnn_hp, tuned_mlp[y], device, batch_size=64)
                    elif kind == "cnn_3x3":
                        pr, _ = _train_neural_from_cache("cnn_3x3", s, fold_caches[y], base_gnn_hp, tuned_cnn[y], device, batch_size=64)
                    else:
                        pr, _ = _train_neural_from_cache(kind, s, fold_caches[y], base_gnn_hp, tuned_gat[y], device, batch_size=64)
                    fp.append(pr)
                p_s = np.concatenate(fp, axis=0)
                elapsed_s = float(time.perf_counter() - t_s)
                sp_list.append(p_s)
                sm = compute_fold_metrics(y_pool, p_s, d_pool, n_nodes=n_nodes, top_k=(10,))
                s_aps.append(float(sm["ap"]))
                s_p10s.append(float(sm["precision_at_10"]))
                s_times.append(elapsed_s)
                by_seed_rows.append(
                    {
                        "model": mname,
                        "seed": s,
                        "ap": float(sm["ap"]),
                        "roc_auc": float(sm["roc_auc"]),
                        "p_at_10": float(sm["precision_at_10"]),
                        "hits_at_10": int(sm["hits_at_10"]),
                        "brier": float(sm["brier"]),
                        "ece_15": float(sm["ece_15"]),
                        "runtime_sec": elapsed_s,
                    }
                )
                print(f"    [{slug}] {mname} seed={s}: AP={sm['ap']:.4f} P@10={sm['precision_at_10']*100:.2f}% ({elapsed_s:.1f}s)", flush=True)

            p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
            np.savez_compressed(
                cache_path,
                ens_pred=p_ens,
                seed_preds=np.stack(sp_list, axis=0).astype(np.float32),
                seeds=np.asarray(m_seeds, dtype=np.int64),
                runtimes=np.asarray(s_times, dtype=np.float64),
            )

        ens_preds[mname] = p_ens
        seed_preds[mname] = sp_list
        em = compute_fold_metrics(y_pool, p_ens, d_pool, n_nodes=n_nodes, top_k=(5, 10, 25))
        ref_b = ens_preds["heuristic_firms"] if "heuristic_firms" in ens_preds else p_ens
        bci = paired_block_bootstrap_mc(y_pool, p_ens, ref_b, d_pool, k=10, n_boot=10000, block_days=7, seed=42)
        summary_rows.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES_Q1[mname],
                "n_seeds": len(m_seeds),
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": bci["ap_a_ci_low"],
                "ap_ci95_high": bci["ap_a_ci_high"],
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
                "mean_runtime_sec": float(np.mean(s_times)),
            }
        )
        # Incremental checkpoint after EVERY model
        pd.DataFrame(by_seed_rows).to_csv(tables_dir / f"{slug}_q1_by_seed.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(tables_dir / f"{slug}_q1_summary.csv", index=False)

    # Free main fold caches before thinning
    del fold_caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df_sum = pd.DataFrame(summary_rows)
    print(f"\n=== [{slug}] GLOBAL 10-SEED WALK-FORWARD SUMMARY ===", flush=True)
    print(df_sum[["model", "ap_seed_mean", "ap_seed_std", "ap_ensemble", "roc_auc", "p_at_10", "hits_at_10", "mean_runtime_sec"]].to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Global B=10,000 (7d & 14d) bootstrap + 10-seed paired tests
    # ------------------------------------------------------------------
    print(f"\n=== [{slug}] STEP 3: Global Bootstrap (7d & 14d, B=10,000) & 10-Seed Tests ===", flush=True)
    all_mask = np.ones(len(y_pool), dtype=bool)
    df_boot = _compute_contrast_table(y_pool, d_pool, ens_preds, seed_preds, all_mask, MAIN_CONTRASTS, n_boot=10000)
    df_boot.to_csv(tables_dir / f"{slug}_q1_bootstrap_b10000.csv", index=False)
    print(df_boot[["model_a", "model_b", "delta_ap", "p_ap_7d", "p_holm_ap_7d", "p_ap_14d", "p_holm_ap_14d", "paired_t_p", "wilcoxon_p"]].to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # STEP 4: Ex-ante FIRMS stratification, thresholds, & per-year breakdown
    # ------------------------------------------------------------------
    print(f"\n=== [{slug}] STEP 4: Ex-Ante Stratification, Thresholds & Year Breakdown ===", flush=True)
    idx_own = firms_names.index("firms_active_t")
    firms_cells = (X_firms[eval_days_pool, :, idx_own] > 0).sum(axis=1)

    strata_defs = [
        ("quiet_0", firms_cells == 0),
        ("low_1_9", (firms_cells >= 1) & (firms_cells <= 9)),
        ("moderate_10_29", (firms_cells >= 10) & (firms_cells <= 29)),
        ("high_ge30", firms_cells >= 30),
        ("thresh_ge20", firms_cells >= 20),
        ("thresh_ge25", firms_cells >= 25),
        ("thresh_ge40", firms_cells >= 40),
    ]
    key_models = [
        "fwi_raw",
        "persistence_7d",
        "heuristic_firms",
        "lightgbm_tuned",
        "xgboost_tuned",
        "mlp_tuned",
        "cnn_3x3_tuned",
        "gatv2_1layer",
        "gatv2_topo_only",
        "gatv2_nowind",
        "gatv2_full_tuned",
    ]
    strata_rows = []
    strata_boot_dfs = []
    strata_contrasts = [
        ("gatv2_full_tuned", "lightgbm_tuned"),
        ("gatv2_full_tuned", "cnn_3x3_tuned"),
        ("gatv2_full_tuned", "mlp_tuned"),
        ("gatv2_full_tuned", "gatv2_1layer"),
        ("gatv2_full_tuned", "gatv2_topo_only"),
        ("cnn_3x3_tuned", "lightgbm_tuned"),
    ]
    for sname, smask in strata_defs:
        n_d = int(smask.sum())
        if n_d == 0:
            continue
        y_s = y_pool[smask]
        d_s = d_pool[smask]
        pos_s = int(y_s.sum())
        prev_s = float(y_s.mean())
        for m in key_models:
            em = compute_fold_metrics(y_s, ens_preds[m][smask], d_s, n_nodes=n_nodes, top_k=(10,))
            strata_rows.append(
                {
                    "stratum": sname,
                    "n_days": n_d,
                    "positives": pos_s,
                    "prevalence": prev_s,
                    "model": m,
                    "ap": float(em["ap"]),
                    "p_at_10": float(em["precision_at_10"]),
                    "hits_at_10": int(em["hits_at_10"]),
                }
            )
        if pos_s > 0 and n_d >= 10:
            bdf = _compute_contrast_table(y_s, d_s, ens_preds, seed_preds, smask, strata_contrasts, n_boot=10000)
            bdf.insert(0, "stratum", sname)
            bdf.insert(1, "n_days", n_d)
            bdf.insert(2, "positives", pos_s)
            strata_boot_dfs.append(bdf)

    pd.DataFrame(strata_rows).to_csv(tables_dir / f"{slug}_q1_exante_strata.csv", index=False)
    if strata_boot_dfs:
        df_sboot = pd.concat(strata_boot_dfs, ignore_index=True)
        df_sboot.to_csv(tables_dir / f"{slug}_q1_exante_bootstrap.csv", index=False)
        h30 = df_sboot[df_sboot["stratum"] == "high_ge30"]
        if len(h30) > 0:
            print(f"\n[{slug}] PRIMARY STRATUM (high_ge30):", flush=True)
            print(h30[["model_a", "model_b", "ap_a", "ap_b", "delta_ap", "p_ap_7d", "p_ap_14d", "p_holm_ap_7d", "paired_t_p", "wilcoxon_p"]].to_string(index=False), flush=True)

    yr_rows = []
    for y in years:
        for scope, mask_y in (("all_days", eval_years_pool == y), ("high_ge30", (eval_years_pool == y) & (firms_cells >= 30))):
            if int(mask_y.sum()) == 0 or int(y_pool[mask_y].sum()) == 0:
                continue
            for m in ("lightgbm_tuned", "cnn_3x3_tuned", "mlp_tuned", "gatv2_1layer", "gatv2_full_tuned"):
                em = compute_fold_metrics(y_pool[mask_y], ens_preds[m][mask_y], d_pool[mask_y], n_nodes=n_nodes, top_k=(10,))
                yr_rows.append(
                    {
                        "year": y,
                        "scope": scope,
                        "n_days": int(mask_y.sum()),
                        "positives": int(y_pool[mask_y].sum()),
                        "model": m,
                        "ap": float(em["ap"]),
                        "p_at_10": float(em["precision_at_10"]),
                    }
                )
    pd.DataFrame(yr_rows).to_csv(tables_dir / f"{slug}_q1_by_year.csv", index=False)

    if args.run_thinning:
        _run_multidraw_thinning(
            slug, X_35, n_35, base, wf_splits, years, y_pool, d_pool,
            tuned_lgb, tuned_cnn, tuned_gat, cfg, device, tables_dir,
        )

    print(f"\n=== [{slug}] Q1 SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
