"""Region 1 (Cordoba-San Luis) Q1 add-ons: WF CNN/FWI/Persistence + Frozen OOT B=10,000 bootstrap."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_biome_q1_suite import (  # noqa: E402
    _compute_contrast_table,
    _prepare_fold_gpu_cache,
    _train_neural_from_cache,
)
from run_corrientes_v2_final import paired_block_bootstrap_mc  # noqa: E402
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
from wildfire_gnn.fwi import compute_fwi_grid, predict_burn_persistence  # noqa: E402
from wildfire_gnn.metrics import compute_fold_metrics  # noqa: E402


DISPLAY_NAMES_R1 = {
    "fwi_raw": "Canadian FWI (Zero-ML)",
    "persistence_7d": "Burn Persistence 7d (Zero-ML)",
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "lightgbm_base_25": "LightGBM (Base 25)",
    "lightgbm_full_35": "LightGBM (Full 35)",
    "lightgbm_full_35_fwi": "LightGBM (Full 35 + FWI)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "mlp_full_35": "MLP (Full 35)",
    "cnn_3x3_local_32": "CNN 3x3 (Local 32)",
    "cnn_3x3_full_35": "CNN 3x3 (Full 35)",
    "graphsage_local_32": "GraphSAGE (Local 32)",
    "gatv2_full_35": "GATv2 Full (Full 35)",
}

WF_CONTRASTS = [
    ("gatv2_full_35", "cnn_3x3_full_35"),
    ("cnn_3x3_full_35", "lightgbm_full_35"),
    ("cnn_3x3_full_35", "cnn_3x3_local_32"),
    ("lightgbm_full_35_fwi", "lightgbm_full_35"),
    ("gatv2_full_35", "lightgbm_full_35"),
    ("gatv2_full_35", "xgboost_full_35"),
    ("persistence_7d", "gatv2_full_35"),
    ("gatv2_full_35", "heuristic_firms"),
]

OOT_CONTRASTS = [
    ("gatv2_full_35", "lightgbm_full_35"),
    ("gatv2_full_35", "lightgbm_base_25"),
    ("gatv2_full_35", "xgboost_full_35"),
    ("gatv2_full_35", "cnn_3x3_full_35"),
    ("gatv2_full_35", "mlp_full_35"),
    ("gatv2_full_35", "graphsage_local_32"),
    ("cnn_3x3_full_35", "lightgbm_full_35"),
    ("lightgbm_full_35_fwi", "lightgbm_full_35"),
    ("gatv2_full_35", "heuristic_firms"),
    ("persistence_7d", "gatv2_full_35"),
]


def _summarize_window(
    window_name: str,
    model_names: list[str],
    y_win: np.ndarray,
    d_win: pd.DatetimeIndex,
    ens_preds: dict[str, np.ndarray],
    seed_preds: dict[str, list[np.ndarray]],
    seeds_used: dict[str, list[int]],
    runtimes_used: dict[str, list[float]],
    n_nodes: int,
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_days = int(len(y_win))
    positives = int(y_win.sum())
    prevalence = float(y_win.mean())
    ref_b = ens_preds["heuristic_firms"]

    sum_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    for mname in model_names:
        sp_list = seed_preds[mname]
        ms = seeds_used[mname]
        rt = runtimes_used[mname]
        s_aps: list[float] = []
        for i, s in enumerate(ms):
            sm = compute_fold_metrics(y_win, sp_list[i], d_win, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            seed_rows.append(
                {
                    "window": window_name,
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
        p_ens = ens_preds[mname]
        em = compute_fold_metrics(y_win, p_ens, d_win, n_nodes=n_nodes, top_k=(5, 10, 25))
        bci = paired_block_bootstrap_mc(y_win, p_ens, ref_b, d_win, k=10, n_boot=n_boot, block_days=7, seed=42)
        sum_rows.append(
            {
                "window": window_name,
                "n_days": n_days,
                "positives": positives,
                "prevalence": prevalence,
                "model": mname,
                "display_name": DISPLAY_NAMES_R1[mname],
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


def _attach_hit_cols(
    df_boot: pd.DataFrame,
    df_sum: pd.DataFrame,
) -> pd.DataFrame:
    p10_map = dict(zip(df_sum["model"], df_sum["p_at_10"]))
    hits_map = dict(zip(df_sum["model"], df_sum["hits_at_10"]))
    df_boot = df_boot.copy()
    df_boot["p_at_10_a"] = df_boot["model_a"].map(p10_map)
    df_boot["p_at_10_b"] = df_boot["model_b"].map(p10_map)
    df_boot["hits_at_10_a"] = df_boot["model_a"].map(hits_map)
    df_boot["hits_at_10_b"] = df_boot["model_b"].map(hits_map)
    return df_boot


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Region 1 (Cordoba-San Luis) Q1 Add-Ons | device={device} ===", flush=True)

    base = load_gnn_base(ROOT / "data" / "raw" / "gnn_model", cfg)
    X_firms = np.load(ROOT / "data" / "processed" / "firms_features.npy", allow_pickle=False).astype(np.float32)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    n_nodes = int(cfg["region"]["n_nodes"])
    ev_cfg = cfg["evaluation"]
    seeds = [int(s) for s in ev_cfg["seeds"]]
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

    print(
        f"Loaded Region 1 locally: X_base={base.X_base.shape}, X_firms={X_firms.shape}, "
        f"y={base.y.shape}, pos={int(base.y.sum())}, dates={base.target_dates[0].date()}..{base.target_dates[-1].date()}",
        flush=True,
    )

    wind_kmh = np.hypot(base.X_base[:, :, 3], base.X_base[:, :, 4]) * 3.6
    fwi_dict = compute_fwi_grid(
        temp_c=base.X_base[:, :, 0],
        rh_pct=base.X_base[:, :, 1],
        rain_mm=base.X_base[:, :, 2],
        wind_kmh=wind_kmh,
        months=base.input_dates.month.to_numpy(dtype=np.int64),
        southern_hemisphere=True,
    )
    fwi_arr = fwi_dict["fwi"][:, :, None].astype(np.float32)

    X_25, n_25 = select_regime_features(base.X_base, X_firms, "base_25", cfg)
    X_32, n_32 = select_regime_features(base.X_base, X_firms, "local_32", cfg)
    X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
    X_36_fwi = np.ascontiguousarray(np.concatenate([X_35, fwi_arr], axis=-1), dtype=np.float32)

    # ------------------------------------------------------------------
    # PART A: Region 1 Walk-Forward (2022-2024)
    # ------------------------------------------------------------------
    print("\n=== PART A: Region 1 Walk-Forward Add-Ons (2022-2024, 5 seeds) ===", flush=True)
    wf_splits = {y: get_walkforward_splits(base.target_dates, y, inner_val_days, test_start) for y in years}
    y_wf = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_wf = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))
    print(f"WF pool: n_days={len(y_wf)}, positives={int(y_wf.sum())}, prev={float(y_wf.mean())*100:.4f}%", flush=True)

    wf_cache_32 = {
        y: _prepare_fold_gpu_cache(X_32, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_32, cfg, device)
        for y in years
    }
    wf_cache_35 = {
        y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device)
        for y in years
    }

    wf_specs = [
        ("fwi_raw", "fwi"),
        ("persistence_7d", "persistence"),
        ("heuristic_firms", "heuristic"),
        ("lightgbm_full_35", "lgb_35"),
        ("lightgbm_full_35_fwi", "lgb_fwi"),
        ("xgboost_full_35", "xgb_35"),
        ("cnn_3x3_local_32", "cnn_32"),
        ("cnn_3x3_full_35", "cnn_35"),
        ("gatv2_full_35", "gatv2_35"),
    ]
    wf_ens: dict[str, np.ndarray] = {}
    wf_sp: dict[str, list[np.ndarray]] = {}
    wf_seeds_used: dict[str, list[int]] = {}
    wf_times: dict[str, list[float]] = {}

    for mname, kind in wf_specs:
        ms = [42] if kind in ("fwi", "persistence", "heuristic") else seeds
        sp_list, rt_list = [], []
        for s in ms:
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
                elif kind == "lgb_35":
                    pr, _ = run_lightgbm_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, lgb_hp, seed=s)
                elif kind == "lgb_fwi":
                    pr, _ = run_lightgbm_fold(X_36_fwi, base.y, sp.train_days, sp.val_days, sp.eval_days, lgb_hp, seed=s)
                elif kind == "xgb_35":
                    pr, _ = run_xgboost_fold(X_35, base.y, sp.train_days, sp.val_days, sp.eval_days, xgb_hp, seed=s)
                elif kind == "cnn_32":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, wf_cache_32[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                elif kind == "cnn_35":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, wf_cache_35[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, wf_cache_35[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                fp.append(pr)
            p_s = np.concatenate(fp, axis=0).astype(np.float32)
            dt_s = float(time.perf_counter() - t_s)
            sp_list.append(p_s)
            rt_list.append(dt_s)
            sm = compute_fold_metrics(y_wf, p_s, d_wf, n_nodes=n_nodes, top_k=(10,))
            print(f"  [WF] {mname} seed={s}: AP={sm['ap']:.4f} P@10={sm['precision_at_10']*100:.2f}% ({dt_s:.1f}s)", flush=True)
        wf_ens[mname] = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        wf_sp[mname] = sp_list
        wf_seeds_used[mname] = ms
        wf_times[mname] = rt_list

    del wf_cache_32, wf_cache_35
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df_wf_sum, df_wf_seed = _summarize_window(
        "wf_2022_2024", [m for m, _ in wf_specs], y_wf, d_wf, wf_ens, wf_sp, wf_seeds_used, wf_times, n_nodes, n_boot=10000
    )
    df_wf_sum.to_csv(tables_dir / "region1_q1_wf_addons_summary.csv", index=False)
    df_wf_seed.to_csv(tables_dir / "region1_q1_wf_addons_by_seed.csv", index=False)

    wf_mask = np.ones(len(y_wf), dtype=bool)
    df_wf_boot = _compute_contrast_table(y_wf, d_wf, wf_ens, wf_sp, wf_mask, WF_CONTRASTS, n_boot=10000)
    df_wf_boot = _attach_hit_cols(df_wf_boot, df_wf_sum)
    df_wf_boot.to_csv(tables_dir / "region1_q1_wf_addons_bootstrap.csv", index=False)

    print("\n--- Region 1 WF Summary ---", flush=True)
    print(df_wf_sum[["model", "ap_seed_mean", "ap_seed_std", "ap_ensemble", "roc_auc", "p_at_10", "hits_at_10", "mean_runtime_sec"]].to_string(index=False), flush=True)
    print("\n--- Region 1 WF Bootstrap (B=10,000) ---", flush=True)
    print(df_wf_boot[["model_a", "model_b", "delta_ap", "p_ap_7d", "p_holm_ap_7d", "p_ap_14d", "p_holm_ap_14d", "paired_t_p"]].to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # PART B: Region 1 Frozen OOT Holdout (2025-02-05 .. 2026-07-29)
    # ------------------------------------------------------------------
    print("\n=== PART B: Region 1 Frozen OOT Holdout (540d + 511d FIRMS-covered) ===", flush=True)
    oot = get_frozen_oot_splits(base.target_dates, inner_val_days, test_start)
    y_oot = base.y[oot.eval_days]
    d_oot = base.target_dates[oot.eval_days]
    mask_firms = np.asarray(d_oot <= pd.Timestamp("2026-06-30"), dtype=bool)
    print(
        f"OOT full: n_days={len(y_oot)}, pos={int(y_oot.sum())}, prev={float(y_oot.mean())*100:.4f}% "
        f"({d_oot[0].date()}..{d_oot[-1].date()})",
        flush=True,
    )
    print(
        f"OOT FIRMS-covered (<=2026-06-30): n_days={int(mask_firms.sum())}, pos={int(y_oot[mask_firms].sum())}, "
        f"prev={float(y_oot[mask_firms].mean())*100:.4f}%",
        flush=True,
    )

    oot_cache_32 = _prepare_fold_gpu_cache(X_32, base, oot.train_days, oot.val_days, oot.eval_days, n_32, cfg, device)
    oot_cache_35 = _prepare_fold_gpu_cache(X_35, base, oot.train_days, oot.val_days, oot.eval_days, n_35, cfg, device)

    oot_specs = [
        ("fwi_raw", "fwi"),
        ("persistence_7d", "persistence"),
        ("heuristic_firms", "heuristic"),
        ("lightgbm_base_25", "lgb_25"),
        ("lightgbm_full_35", "lgb_35"),
        ("lightgbm_full_35_fwi", "lgb_fwi"),
        ("xgboost_full_35", "xgb_35"),
        ("mlp_full_35", "mlp_35"),
        ("cnn_3x3_full_35", "cnn_35"),
        ("graphsage_local_32", "sage_32"),
        ("gatv2_full_35", "gatv2_35"),
    ]
    oot_ens: dict[str, np.ndarray] = {}
    oot_sp: dict[str, list[np.ndarray]] = {}
    oot_seeds_used: dict[str, list[int]] = {}
    oot_times: dict[str, list[float]] = {}

    for mname, kind in oot_specs:
        ms = [42] if kind in ("fwi", "persistence", "heuristic") else seeds
        sp_list, rt_list = [], []
        for s in ms:
            t_s = time.perf_counter()
            if kind == "fwi":
                pr = fwi_dict["fwi"][oot.eval_days]
            elif kind == "persistence":
                pr = predict_burn_persistence(base.y, oot.eval_days, window_days=7, decay=0.7)
            elif kind == "heuristic":
                pr = predict_heuristic_firms(X_firms[oot.eval_days], firms_names)
            elif kind == "lgb_25":
                pr, _ = run_lightgbm_fold(X_25, base.y, oot.train_days, oot.val_days, oot.eval_days, lgb_hp, seed=s)
            elif kind == "lgb_35":
                pr, _ = run_lightgbm_fold(X_35, base.y, oot.train_days, oot.val_days, oot.eval_days, lgb_hp, seed=s)
            elif kind == "lgb_fwi":
                pr, _ = run_lightgbm_fold(X_36_fwi, base.y, oot.train_days, oot.val_days, oot.eval_days, lgb_hp, seed=s)
            elif kind == "xgb_35":
                pr, _ = run_xgboost_fold(X_35, base.y, oot.train_days, oot.val_days, oot.eval_days, xgb_hp, seed=s)
            elif kind == "mlp_35":
                pr, _ = _train_neural_from_cache("mlp", s, oot_cache_35, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
            elif kind == "cnn_35":
                pr, _ = _train_neural_from_cache("cnn_3x3", s, oot_cache_35, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
            elif kind == "sage_32":
                pr, _ = _train_neural_from_cache("graphsage", s, oot_cache_32, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
            else:
                pr, _ = _train_neural_from_cache("gatv2_full", s, oot_cache_35, base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
            dt_s = float(time.perf_counter() - t_s)
            p_s = np.asarray(pr, dtype=np.float32)
            sp_list.append(p_s)
            rt_list.append(dt_s)
            sm = compute_fold_metrics(y_oot, p_s, d_oot, n_nodes=n_nodes, top_k=(10,))
            print(f"  [OOT] {mname} seed={s}: AP={sm['ap']:.4f} Hits@10={int(sm['hits_at_10'])} ({dt_s:.1f}s)", flush=True)
        oot_ens[mname] = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        oot_sp[mname] = sp_list
        oot_seeds_used[mname] = ms
        oot_times[mname] = rt_list

    del oot_cache_32, oot_cache_35
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_names_oot = [m for m, _ in oot_specs]
    sum_dfs, seed_dfs, boot_dfs = [], [], []
    firms_label = f"firms_{int(mask_firms.sum())}d"
    for wname, wmask in [("full_540d", np.ones(len(y_oot), dtype=bool)), (firms_label, mask_firms)]:
        y_w = y_oot[wmask]
        d_w = d_oot[wmask]
        ens_w = {k: v[wmask] for k, v in oot_ens.items()}
        sp_w = {k: [p[wmask] for p in v] for k, v in oot_sp.items()}
        df_s, df_sd = _summarize_window(
            wname, model_names_oot, y_w, d_w, ens_w, sp_w, oot_seeds_used, oot_times, n_nodes, n_boot=10000
        )
        df_b = _compute_contrast_table(
            y_w, d_w, ens_w, sp_w, np.ones(len(y_w), dtype=bool), OOT_CONTRASTS, n_boot=10000
        )
        df_b = _attach_hit_cols(df_b, df_s)
        df_b.insert(0, "window", wname)
        df_b.insert(1, "n_days", int(len(y_w)))
        df_b.insert(2, "positives", int(y_w.sum()))
        sum_dfs.append(df_s)
        seed_dfs.append(df_sd)
        boot_dfs.append(df_b)

    df_oot_sum = pd.concat(sum_dfs, ignore_index=True)
    df_oot_seed = pd.concat(seed_dfs, ignore_index=True)
    df_oot_boot = pd.concat(boot_dfs, ignore_index=True)
    df_oot_sum.to_csv(tables_dir / "region1_q1_oot_summary.csv", index=False)
    df_oot_seed.to_csv(tables_dir / "region1_q1_oot_by_seed.csv", index=False)
    df_oot_boot.to_csv(tables_dir / "region1_q1_oot_bootstrap.csv", index=False)

    print("\n--- Region 1 OOT Summary (full_540d) ---", flush=True)
    s540 = df_oot_sum[df_oot_sum["window"] == "full_540d"]
    print(s540[["model", "ap_seed_mean", "ap_ensemble", "roc_auc", "p_at_10", "hits_at_10", "positives"]].to_string(index=False), flush=True)
    print("\n--- Region 1 OOT Bootstrap (full_540d, B=10,000) ---", flush=True)
    b540 = df_oot_boot[df_oot_boot["window"] == "full_540d"]
    print(b540[["model_a", "model_b", "delta_ap", "p_ap_7d", "p_holm_ap_7d", "delta_p10", "p_p10_7d", "p_holm_p10_7d"]].to_string(index=False), flush=True)

    print(f"\n=== Region 1 Q1 Add-Ons COMPLETE in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
