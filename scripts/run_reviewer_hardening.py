"""Reviewer-hardening experiments for Region 2 (Corrientes): unified full_35 + 2-hop GBDT + 1-layer GATv2 + activity stratification + prevalence thinning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_q2_hardening import train_and_eval_gnn_general  # noqa: E402
from run_tabular_benchmarks import _run_one_split  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    FoldSplits,
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.metrics import (  # noqa: E402
    _ap_from_hist,
    _build_day_ap_histograms,
    compute_fold_metrics,
    daily_topk_ranks,
)
from wildfire_gnn.region2_ingest import build_corrientes_dataset  # noqa: E402


DISPLAY_NAMES = {
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "lightgbm_full_35": "LightGBM (Full 35)",
    "lightgbm_full_38_2hop": "LightGBM (Full 35 + 2-Hop)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "xgboost_full_38_2hop": "XGBoost (Full 35 + 2-Hop)",
    "mlp:full_35": "MLP (Full 35)",
    "gatv2_1layer:full_35": "GATv2 1-Layer (Full 35)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_nowind:full_35": "GATv2 No-Wind (Full 35)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def sum_two_hop_ring(grid_3d: np.ndarray) -> np.ndarray:
    """Sum exact Chebyshev-distance-2 ring (16 cells where max(|dr|, |dc|) == 2, excluding self & 1-hop)."""
    padded = np.pad(grid_3d, ((0, 0), (2, 2), (2, 2)), mode="constant", constant_values=0.0)
    h, w = grid_3d.shape[1], grid_3d.shape[2]
    acc = np.zeros_like(grid_3d, dtype=np.float64)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-2, -1, 0, 1, 2):
            if max(abs(dr), abs(dc)) != 2:
                continue
            acc += padded[:, 2 + dr : 2 + dr + h, 2 + dc : 2 + dc + w]
    return acc


def add_2hop_firms_features(
    X_firms: np.ndarray,
    firms_names: list[str],
    grid_n: int = 25,
) -> tuple[np.ndarray, list[str]]:
    """Compute 3 Chebyshev-distance-2 FIRMS ring features matching 1-hop aggregations."""
    n_days, n_nodes, _ = X_firms.shape
    idx_act = firms_names.index("firms_active_t")
    idx_det = firms_names.index("firms_detection_count_log1p_t")
    idx_frp = firms_names.index("firms_frp_sum_log1p_t")

    active_3d = (X_firms[:, :, idx_act] > 0).astype(np.float64).reshape(n_days, grid_n, grid_n)
    det_3d = np.expm1(np.clip(X_firms[:, :, idx_det].astype(np.float64), 0.0, 20.0)).reshape(n_days, grid_n, grid_n)
    frp_3d = np.expm1(np.clip(X_firms[:, :, idx_frp].astype(np.float64), 0.0, 20.0)).reshape(n_days, grid_n, grid_n)

    ring_act = sum_two_hop_ring(active_3d).reshape(n_days, n_nodes).astype(np.float32)
    ring_det_log1p = np.log1p(sum_two_hop_ring(det_3d).reshape(n_days, n_nodes)).astype(np.float32)
    ring_frp_log1p = np.log1p(sum_two_hop_ring(frp_3d).reshape(n_days, n_nodes)).astype(np.float32)

    X_2hop = np.stack([ring_act, ring_det_log1p, ring_frp_log1p], axis=-1).astype(np.float32)
    names_2hop = [
        "firms_2hop_active_cells_t",
        "firms_2hop_detection_count_log1p_t",
        "firms_2hop_frp_sum_log1p_t",
    ]
    return X_2hop, names_2hop


def holm_bonferroni(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n - rank) * float(p[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_block_bootstrap_full(
    y_true_2d: np.ndarray,
    p_a_2d: np.ndarray,
    p_b_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    k: int = 10,
    n_boot: int = 1000,
    block_days: int = 7,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block bootstrap returning 95% and 90% (TOST) CIs + two-sided p-values."""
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
        "delta_ap_ci90_low": float(np.percentile(d_ap, 5.0)),
        "delta_ap_ci90_high": float(np.percentile(d_ap, 95.0)),
        "p_value_ap": min(1.0, p_ap),
        f"p_at_{k}_a": obs_p_k_a,
        f"p_at_{k}_b": obs_p_k_b,
        f"delta_p_at_{k}": obs_p_k_a - obs_p_k_b,
        f"delta_p_at_{k}_ci_low": float(np.percentile(d_pk, 2.5)),
        f"delta_p_at_{k}_ci_high": float(np.percentile(d_pk, 97.5)),
        f"delta_p_at_{k}_ci90_low": float(np.percentile(d_pk, 5.0)),
        f"delta_p_at_{k}_ci90_high": float(np.percentile(d_pk, 95.0)),
        f"p_value_p_at_{k}": min(1.0, p_pk),
        "n_boot": float(n_boot),
        "block_days": float(block_days),
    }


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Reviewer Hardening Suite (Corrientes) on device={device} ===", flush=True)

    base2, X_firms2, manifest2 = build_corrientes_dataset(cfg, raw_dir, proc_dir)
    base_names = list(cfg["features"]["base_25"])
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    hp = cfg["hyperparameters"]
    ev_cfg = cfg["evaluation"]
    seeds = [42, 123, 2024]
    years = [2022, 2023, 2024]
    n_nodes = int(cfg["region2_corrientes"]["n_nodes"])

    imp_idx = base_names.index("is_imputed")
    imp_frac_r2 = float(base2.X_base[:, :, imp_idx].mean())
    imp_cell_days_r2 = int((base2.X_base[:, :, imp_idx] > 0).sum())

    X2_35, n35 = select_regime_features(base2.X_base, X_firms2, "full_35", cfg)
    X_2hop, n_2hop = add_2hop_firms_features(X_firms2, firms_names, grid_n=25)
    X2_38 = np.ascontiguousarray(np.concatenate([X2_35, X_2hop], axis=-1), dtype=np.float32)
    n38 = n35 + n_2hop

    wf_splits2 = {
        y: get_walkforward_splits(base2.target_dates, y, int(ev_cfg["inner_val_days"]), "2026-01-01")
        for y in years
    }
    y_pool2 = np.concatenate([base2.y[wf_splits2[y].eval_days] for y in years], axis=0)
    d_pool2 = pd.DatetimeIndex(
        np.concatenate([base2.target_dates[wf_splits2[y].eval_days].to_numpy() for y in years])
    )

    # --------------------------------------------------------------------------
    # EXPERIMENT A: Unified Single-Run Corrientes Suite (10 Models, Same Splits)
    # --------------------------------------------------------------------------
    print("\n=== EXPERIMENT A: Unified Corrientes full_35 + 2-hop GBDT + 1-layer GATv2 ===", flush=True)
    specs = [
        ("heuristic_firms", "heuristic", "full_35"),
        ("lightgbm_full_35", "lightgbm", "full_35"),
        ("lightgbm_full_38_2hop", "lightgbm", "full_38"),
        ("xgboost_full_35", "xgboost", "full_35"),
        ("xgboost_full_38_2hop", "xgboost", "full_38"),
        ("mlp:full_35", "mlp", "full_35"),
        ("gatv2_1layer:full_35", "gatv2_1layer", "full_35"),
        ("gatv2_noedge_attr:full_35", "gatv2_noedge_attr", "full_35"),
        ("gatv2_nowind:full_35", "gatv2_nowind", "full_35"),
        ("gatv2_full:full_35", "gatv2_full", "full_35"),
    ]

    preds_a: dict[str, np.ndarray] = {}
    rows_a = []
    for mname, kind, reg in specs:
        X_arr = X2_38 if reg == "full_38" else X2_35
        fnames = n38 if reg == "full_38" else n35
        m_seeds = [42] if kind == "heuristic" else seeds
        sp_list, s_aps, s_p10s = [], [], []
        for s in m_seeds:
            fp = []
            for y in years:
                sp = wf_splits2[y]
                if kind in ("heuristic", "lightgbm", "xgboost"):
                    pr, _ = _run_one_split(kind, X_arr, X_firms2, fnames, firms_names, unscaled_cols, base2.y, sp, hp, s)
                else:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X_arr, base2, sp.train_days, sp.val_days, X_arr, base2, sp.eval_days, fnames, cfg, device
                    )
                fp.append(pr)
                print(f"    [ExpA] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            sm = compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            s_p10s.append(float(sm["precision_at_10"]))
            print(f"  [ExpA] {mname} seed={s} AP={sm['ap']:.5f} P@10={sm['precision_at_10']*100:.3f}%", flush=True)

        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        preds_a[mname] = p_ens
        em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
        boot_ci = paired_block_bootstrap_full(
            y_pool2, p_ens, preds_a["heuristic_firms"], d_pool2, k=10, n_boot=1000, block_days=7, seed=42
        )
        rows_a.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "regime": reg,
                "n_features": len(fnames),
                "n_seeds": len(m_seeds),
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": boot_ci["ap_a_ci_low"],
                "ap_ci95_high": boot_ci["ap_a_ci_high"],
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "p_at_10_seed_mean": float(np.mean(s_p10s)),
                "p_at_10_seed_std": float(np.std(s_p10s, ddof=1)) if len(s_p10s) > 1 else 0.0,
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
            }
        )
        print(
            f"  [ExpA Ensemble] {mname:26s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} "
            f"| P@10={em['precision_at_10']*100:.3f}% ({int(em['hits_at_10'])} hits)",
            flush=True,
        )

    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(tables_dir / "corrientes_reviewer_summary.csv", index=False)

    # --------------------------------------------------------------------------
    # EXPERIMENT B: Paired Block Bootstrap + 90%/95% CIs + Holm-Bonferroni
    # --------------------------------------------------------------------------
    print("\n=== EXPERIMENT B: Paired Block Bootstrap + Holm-Bonferroni ===", flush=True)
    boot_pairs = [
        ("gatv2_full:full_35", "mlp:full_35"),
        ("gatv2_nowind:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "lightgbm_full_38_2hop"),
        ("lightgbm_full_38_2hop", "lightgbm_full_35"),
        ("xgboost_full_38_2hop", "xgboost_full_35"),
        ("gatv2_full:full_35", "gatv2_1layer:full_35"),
        ("gatv2_1layer:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "gatv2_nowind:full_35"),
        ("gatv2_full:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_nowind:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_full:full_35", "heuristic_firms"),
    ]
    b_rows = []
    for ma, mb in boot_pairs:
        res = paired_block_bootstrap_full(
            y_pool2, preds_a[ma], preds_a[mb], d_pool2, k=10, n_boot=1000, block_days=7, seed=42
        )
        res["model_a"] = ma
        res["model_b"] = mb
        b_rows.append(res)
    df_b = pd.DataFrame(b_rows)
    df_b["p_value_ap_holm"] = holm_bonferroni(df_b["p_value_ap"].values)
    df_b["p_value_p_at_10_holm"] = holm_bonferroni(df_b["p_value_p_at_10"].values)
    df_b.to_csv(tables_dir / "corrientes_reviewer_bootstrap.csv", index=False)
    print(
        df_b[
            [
                "model_a",
                "model_b",
                "delta_ap",
                "delta_ap_ci_low",
                "delta_ap_ci_high",
                "p_value_ap",
                "p_value_ap_holm",
                "delta_p_at_10",
                "p_value_p_at_10",
                "p_value_p_at_10_holm",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # --------------------------------------------------------------------------
    # EXPERIMENT C: Activity-Stratified Evaluation (Zero Extra Training)
    # --------------------------------------------------------------------------
    print("\n=== EXPERIMENT C: Activity-Stratified Evaluation ===", flush=True)
    pos_per_day = y_pool2.sum(axis=1)
    strata = [
        ("sparse_1_to_5", (pos_per_day >= 1) & (pos_per_day <= 5)),
        ("moderate_6_to_19", (pos_per_day >= 6) & (pos_per_day <= 19)),
        ("high_ge_20", pos_per_day >= 20),
    ]
    rows_c = []
    for sname, mask in strata:
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        n_d = int(mask.sum())
        n_pos = int(y_s.sum())
        prev_s = float(y_s.mean()) if n_d > 0 else float("nan")
        for mname, _, _ in specs:
            p_s = preds_a[mname][mask]
            em = compute_fold_metrics(y_s, p_s, d_s, n_nodes=n_nodes, top_k=(10,))
            rows_c.append(
                {
                    "stratum": sname,
                    "n_days": n_d,
                    "positives": n_pos,
                    "prevalence": prev_s,
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    "ap": float(em["ap"]),
                    "p_at_10": float(em["precision_at_10"]),
                    "hits_at_10": int(em["hits_at_10"]),
                    "roc_auc": float(em["roc_auc"]),
                }
            )
    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(tables_dir / "corrientes_activity_stratified.csv", index=False)

    # --------------------------------------------------------------------------
    # EXPERIMENT D: Controlled Prevalence Thinning (~10% of Positive-Fire Days)
    # --------------------------------------------------------------------------
    print("\n=== EXPERIMENT D: Controlled Prevalence Thinning (~0.24% Training Prev.) ===", flush=True)
    thin_specs = [
        ("lightgbm_full_35", "lightgbm"),
        ("mlp:full_35", "mlp"),
        ("gatv2_full:full_35", "gatv2_full"),
    ]
    thinned_splits: dict[int, FoldSplits] = {}
    fold_thin_stats = []
    for y in years:
        sp = wf_splits2[y]
        tr = sp.train_days
        day_pos = base2.y[tr].sum(axis=1)
        zero_days = tr[day_pos == 0]
        pos_days = tr[day_pos > 0]
        rng = np.random.default_rng(1000 + y)
        keep_n = max(1, int(round(0.10 * len(pos_days))))
        keep_pos = np.sort(rng.choice(pos_days, size=keep_n, replace=False))
        tr_thin = np.sort(np.concatenate([zero_days, keep_pos]))
        thinned_splits[y] = FoldSplits(y, tr_thin, sp.val_days, sp.eval_days)
        fold_thin_stats.append(
            {
                "fold_year": int(y),
                "raw_train_days": int(len(tr)),
                "raw_pos_days": int(len(pos_days)),
                "raw_train_positives": int(base2.y[tr].sum()),
                "raw_train_prevalence": float(base2.y[tr].mean()),
                "thinned_train_days": int(len(tr_thin)),
                "thinned_pos_days": int(len(keep_pos)),
                "thinned_train_positives": int(base2.y[tr_thin].sum()),
                "thinned_train_prevalence": float(base2.y[tr_thin].mean()),
            }
        )
        print(
            f"  [Thinning fold={y}] train_days {len(tr)}->{len(tr_thin)} | pos_days {len(pos_days)}->{len(keep_pos)} "
            f"| prev {base2.y[tr].mean()*100:.3f}% -> {base2.y[tr_thin].mean()*100:.3f}%",
            flush=True,
        )

    mean_raw_prev = float(np.mean([r["raw_train_prevalence"] for r in fold_thin_stats]))
    mean_thin_prev = float(np.mean([r["thinned_train_prevalence"] for r in fold_thin_stats]))

    preds_d: dict[str, np.ndarray] = {}
    rows_d = []
    for mname, kind in thin_specs:
        sp_list, s_aps, s_p10s = [], [], []
        for s in seeds:
            fp = []
            for y in years:
                sp = thinned_splits[y]
                if kind == "lightgbm":
                    pr, _ = _run_one_split(
                        kind, X2_35, X_firms2, n35, firms_names, unscaled_cols, base2.y, sp, hp, s
                    )
                else:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X2_35, base2, sp.train_days, sp.val_days, X2_35, base2, sp.eval_days, n35, cfg, device
                    )
                fp.append(pr)
                print(f"    [ExpD] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            sm = compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            s_p10s.append(float(sm["precision_at_10"]))
            print(f"  [ExpD] {mname} seed={s} AP={sm['ap']:.5f} P@10={sm['precision_at_10']*100:.3f}%", flush=True)

        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        preds_d[mname] = p_ens
        em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
        boot_ci = paired_block_bootstrap_full(
            y_pool2, p_ens, preds_a["heuristic_firms"], d_pool2, k=10, n_boot=1000, block_days=7, seed=42
        )
        rows_d.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "regime": "full_35_thinned_10pct",
                "n_features": len(n35),
                "n_seeds": len(seeds),
                "mean_raw_train_prevalence": mean_raw_prev,
                "mean_thinned_train_prevalence": mean_thin_prev,
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)),
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": boot_ci["ap_a_ci_low"],
                "ap_ci95_high": boot_ci["ap_a_ci_high"],
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "p_at_10_seed_mean": float(np.mean(s_p10s)),
                "p_at_10_seed_std": float(np.std(s_p10s, ddof=1)),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
            }
        )
        print(
            f"  [ExpD Ensemble] {mname:22s} | AP={em['ap']:.5f} | P@10={em['precision_at_10']*100:.3f}%",
            flush=True,
        )

    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(tables_dir / "corrientes_prevalence_thinning.csv", index=False)

    d_boot_pairs = [
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "mlp:full_35"),
        ("mlp:full_35", "lightgbm_full_35"),
    ]
    db_rows = []
    for ma, mb in d_boot_pairs:
        res = paired_block_bootstrap_full(
            y_pool2, preds_d[ma], preds_d[mb], d_pool2, k=10, n_boot=1000, block_days=7, seed=42
        )
        res["model_a"] = ma
        res["model_b"] = mb
        db_rows.append(res)
    df_db = pd.DataFrame(db_rows)
    df_db["p_value_ap_holm"] = holm_bonferroni(df_db["p_value_ap"].values)
    df_db["p_value_p_at_10_holm"] = holm_bonferroni(df_db["p_value_p_at_10"].values)
    df_db.to_csv(tables_dir / "corrientes_prevalence_thinning_bootstrap.csv", index=False)

    reviewer_manifest = {
        "corrientes_dataset": manifest2,
        "is_imputed_fraction_r2": imp_frac_r2,
        "is_imputed_cell_days_r2": imp_cell_days_r2,
        "eval_pooled_days": int(len(y_pool2)),
        "eval_pooled_positives": int(y_pool2.sum()),
        "eval_pooled_prevalence": float(y_pool2.mean()),
        "activity_strata_summary": [
            {"stratum": sname, "n_days": int(mask.sum()), "positives": int(y_pool2[mask].sum()), "prevalence": float(y_pool2[mask].mean())}
            for sname, mask in strata
        ],
        "thinning_fold_stats": fold_thin_stats,
        "mean_raw_train_prevalence": mean_raw_prev,
        "mean_thinned_train_prevalence": mean_thin_prev,
    }
    (tables_dir / "corrientes_reviewer_manifest.json").write_text(
        json.dumps(reviewer_manifest, indent=2), encoding="utf-8"
    )
    print("\n=== ALL REVIEWER HARDENING EXPERIMENTS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
