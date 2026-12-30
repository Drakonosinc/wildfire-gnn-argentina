"""Q1 bulletproofing audit suite (B1-B4) for Environmental Modelling & Software.

Audits:
  B1: MCD64A1 QA/Burn_Date_Uncertainty filtering (R2, R4) + VIIRS-only (zero-MODIS) test (R1, R2, R4)
  B2: NASA POWER time-standard=UTC alignment (R2, R4) + causal-meteorology UTC cutoff control (R1)
  B3: 4-quadrant buffered spatial block CV across R2, R3, R4, and R5
  B4: Independent frozen 2025 out-of-time holdout across R2, R3, R4, and R5 (912,500 new cell-days)

All heavy neural training runs on GPU; bootstrap uses exact BLAS-vectorized B=10,000 circular blocks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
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
from run_firms_hist_all_biomes import _paired_block_bootstrap_fast  # noqa: E402
from run_q2_hardening import _slice_sub_base  # noqa: E402
from run_reviewer_hardening import holm_bonferroni  # noqa: E402
from wildfire_gnn.baselines import (  # noqa: E402
    _flatten_days,
    predict_heuristic_firms,
    run_lightgbm_fold,
    run_xgboost_fold,
)
from wildfire_gnn.data import (  # noqa: E402
    WildfireBaseData,
    build_firms_features_from_frames,
    get_walkforward_splits,
    load_config,
    load_gnn_base,
    select_regime_features,
)
from wildfire_gnn.fwi import (  # noqa: E402
    add_firms_history_features,
    compute_fwi_grid,
    predict_burn_persistence,
)
from wildfire_gnn.metrics import (  # noqa: E402
    compute_fold_metrics,
    paired_calendar_stratum_bootstrap,
)
from wildfire_gnn.region2_ingest import (  # noqa: E402
    _download_with_retry,
    _fetch_nasa_power_grid,
    build_open_region_dataset,
    build_open_region_dataset_extended,
    fetch_mcd64a1_qa_uncertainty,
    filter_mcd64a1_qa_uncertainty,
)


BIOME_SLUGS = {
    "region1_cordoba": "cordoba",
    "region2_corrientes": "corrientes",
    "region3_chaco_seco": "chaco_seco",
    "region4_delta_parana": "delta_parana",
    "region5_chaco_oriental": "chaco_oriental",
}

CONTRASTS_8 = [
    ("lightgbm_hist", "lightgbm_dayt"),
    ("xgboost_hist", "xgboost_dayt"),
    ("cnn_3x3_hist", "cnn_3x3_dayt"),
    ("gatv2_full_hist", "gatv2_full_dayt"),
    ("gatv2_full_dayt", "lightgbm_dayt"),
    ("gatv2_full_dayt", "cnn_3x3_dayt"),
    ("gatv2_full_hist", "lightgbm_hist"),
    ("gatv2_full_hist", "cnn_3x3_hist"),
]


def _load_tuning_hps(tables_dir: Path, slug: str) -> dict[str, dict[int, dict[str, Any]]]:
    p = tables_dir / f"{slug}_q1_tuning_log.json"
    entries = json.loads(p.read_text(encoding="utf-8"))
    return {
        "lightgbm": {int(e["fold_year"]): dict(e["lightgbm_hp"]) for e in entries},
        "xgboost": {int(e["fold_year"]): dict(e["xgboost_hp"]) for e in entries},
        "cnn_3x3": {int(e["fold_year"]): dict(e["cnn_3x3_hp"]) for e in entries},
        "gatv2_full": {int(e["fold_year"]): dict(e["gatv2_full_hp"]) for e in entries},
    }


def _fetch_firms_range(
    years: list[int], raw_dir: Path, reg: dict[str, Any], include_modis: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    firms_dir = raw_dir / "argentina_firms"
    firms_dir.mkdir(parents=True, exist_ok=True)
    m_parts: list[pd.DataFrame] = []
    v_parts: list[pd.DataFrame] = []
    for y in years:
        v_url = f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_Argentina.csv"
        v_path = _download_with_retry(v_url, firms_dir / f"viirs_snpp_{y}_Argentina.csv")
        v_df = pd.read_csv(v_path, low_memory=False)
        v_mask = v_df["latitude"].between(lat_min, lat_max) & v_df["longitude"].between(lon_min, lon_max)
        v_parts.append(v_df.loc[v_mask].copy())
        if include_modis:
            m_url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{y}/modis_{y}_Argentina.csv"
            m_path = _download_with_retry(m_url, firms_dir / f"modis_{y}_Argentina.csv")
            m_df = pd.read_csv(m_path, low_memory=False)
            m_mask = m_df["latitude"].between(lat_min, lat_max) & m_df["longitude"].between(lon_min, lon_max)
            m_parts.append(m_df.loc[m_mask].copy())
    empty = pd.DataFrame(columns=["acq_date", "acq_time", "latitude", "longitude", "frp", "confidence"])
    return (
        pd.concat(m_parts, ignore_index=True) if m_parts else empty,
        pd.concat(v_parts, ignore_index=True) if v_parts else empty,
    )


def _with_y(base: WildfireBaseData, new_y: np.ndarray) -> WildfireBaseData:
    return WildfireBaseData(
        X_base=base.X_base,
        y=new_y.astype(np.uint8),
        wind_uv=base.wind_uv,
        input_dates=base.input_dates,
        target_dates=base.target_dates,
        edge_index=base.edge_index,
        edge_static=base.edge_static,
        edge_src_point=base.edge_src_point,
        dir_east=base.dir_east,
        dir_north=base.dir_north,
        base_feature_names=base.base_feature_names,
        raw_metadata=base.raw_metadata,
    )


def _run_wf_dayt_and_hist(
    tag: str,
    biome: str,
    base: WildfireBaseData,
    X_firms: np.ndarray,
    cfg: dict[str, Any],
    hps_by_fam: dict[str, dict[int, dict[str, Any]]],
    device: torch.device,
    seeds: list[int],
    n_boot: int,
    include_persistence: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired full_35 and full_35_hist walk-forward (2022-2024) + B=10,000 bootstrap."""
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    n_nodes = int(base.X_base.shape[1])
    years = [2022, 2023, 2024]
    ev_cfg = cfg["evaluation"]
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    bs_cuda = 64 if device.type == "cuda" else 8

    X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
    X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
    X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
    n_39 = n_35 + n_hist4

    wf_splits = {
        y: get_walkforward_splits(base.target_dates, y, int(ev_cfg["inner_val_days"]), str(ev_cfg["test_start"]))
        for y in years
    }
    eval_pool = np.concatenate([wf_splits[y].eval_days for y in years], axis=0)
    y_pool = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_pool = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))

    cache_35 = {
        y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device)
        for y in years
    }
    cache_39 = {
        y: _prepare_fold_gpu_cache(X_39, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_39, cfg, device)
        for y in years
    }

    ens_preds: dict[str, np.ndarray] = {}
    seed_preds: dict[str, list[np.ndarray]] = {}
    sum_rows: list[dict[str, Any]] = []

    if include_persistence:
        p_per = np.concatenate([predict_burn_persistence(base.y, wf_splits[y].eval_days, 7, 0.7) for y in years], axis=0)
        em = compute_fold_metrics(y_pool, p_per, d_pool, n_nodes=n_nodes, top_k=(10,))
        sum_rows.append({
            "tag": tag, "biome": biome, "model": "persistence_7d", "n_days": len(y_pool),
            "positives": int(y_pool.sum()), "prevalence": float(y_pool.mean()), "n_seeds": 1,
            "ap_seed_mean": float(em["ap"]), "ap_seed_std": 0.0, "ap_ensemble": float(em["ap"]),
            "roc_auc": float(em["roc_auc"]), "p_at_10": float(em["precision_at_10"]),
            "hits_at_10": int(em["hits_at_10"]), "brier": float(em["brier"]), "ece_15": float(em["ece_15"]),
        })

    specs = [
        ("lightgbm_dayt", "lgb", 35), ("lightgbm_hist", "lgb", 39),
        ("xgboost_dayt", "xgb", 35), ("xgboost_hist", "xgb", 39),
        ("cnn_3x3_dayt", "cnn", 35), ("cnn_3x3_hist", "cnn", 39),
        ("gatv2_full_dayt", "gat", 35), ("gatv2_full_hist", "gat", 39),
    ]

    for mname, kind, nfeat in specs:
        sp_list: list[np.ndarray] = []
        s_aps: list[float] = []
        X_use = X_35 if nfeat == 35 else X_39
        c_use = cache_35 if nfeat == 35 else cache_39
        for s in seeds:
            parts = []
            for y in years:
                sp = wf_splits[y]
                if kind == "lgb":
                    pr, _ = run_lightgbm_fold(X_use, base.y, sp.train_days, sp.val_days, sp.eval_days, hps_by_fam["lightgbm"][y], seed=s)
                elif kind == "xgb":
                    pr, _ = run_xgboost_fold(X_use, base.y, sp.train_days, sp.val_days, sp.eval_days, hps_by_fam["xgboost"][y], seed=s)
                elif kind == "cnn":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, c_use[y], base_gnn_hp, hps_by_fam["cnn_3x3"][y], device, batch_size=bs_cuda)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, c_use[y], base_gnn_hp, hps_by_fam["gatv2_full"][y], device, batch_size=bs_cuda)
                parts.append(pr)
            ps = np.concatenate(parts, axis=0)
            sp_list.append(ps)
            s_aps.append(float(average_precision_score(y_pool.ravel(), ps.ravel())))
        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        ens_preds[mname] = p_ens
        seed_preds[mname] = sp_list
        em = compute_fold_metrics(y_pool, p_ens, d_pool, n_nodes=n_nodes, top_k=(10,))
        print(f"  [{tag} | {biome}] {mname:16s} AP={em['ap']:.4f} (seed={np.mean(s_aps):.4f}±{np.std(s_aps,ddof=1):.4f}) ROC={em['roc_auc']:.4f} P@10={em['precision_at_10']*100:.2f}%", flush=True)
        sum_rows.append({
            "tag": tag, "biome": biome, "model": mname, "n_days": len(y_pool),
            "positives": int(y_pool.sum()), "prevalence": float(y_pool.mean()), "n_seeds": len(seeds),
            "ap_seed_mean": float(np.mean(s_aps)), "ap_seed_std": float(np.std(s_aps, ddof=1)),
            "ap_ensemble": float(em["ap"]), "roc_auc": float(em["roc_auc"]),
            "p_at_10": float(em["precision_at_10"]), "hits_at_10": int(em["hits_at_10"]),
            "brier": float(em["brier"]), "ece_15": float(em["ece_15"]),
        })

    del cache_35, cache_39
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    boot_rows: list[dict[str, Any]] = []
    for ma, mb in CONTRASTS_8:
        b7 = _paired_block_bootstrap_fast(y_pool, ens_preds[ma], ens_preds[mb], d_pool, 10, n_boot, 7, 42)
        b14 = _paired_block_bootstrap_fast(y_pool, ens_preds[ma], ens_preds[mb], d_pool, 10, n_boot, 14, 42)
        aps_a = [float(average_precision_score(y_pool.ravel(), p.ravel())) for p in seed_preds[ma]]
        aps_b = [float(average_precision_score(y_pool.ravel(), p.ravel())) for p in seed_preds[mb]]
        boot_rows.append({
            "tag": tag, "biome": biome, "model_a": ma, "model_b": mb,
            "ap_a": b7["ap_a"], "ap_b": b7["ap_b"], "delta_ap": b7["delta_ap"],
            "ci95_low_7d": b7["delta_ap_ci_low"], "ci95_high_7d": b7["delta_ap_ci_high"],
            "p_ap_7d": b7["p_value_ap"], "p_ap_14d": b14["p_value_ap"],
            **_seed_paired_stats(aps_a, aps_b),
        })
    df_b = pd.DataFrame(boot_rows)
    df_b["p_holm_ap_7d"] = holm_bonferroni(df_b["p_ap_7d"].to_numpy())
    df_b["p_holm_ap_14d"] = holm_bonferroni(df_b["p_ap_14d"].to_numpy())
    return pd.DataFrame(sum_rows), df_b


def _r1_canonical_hps(cfg: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    g = cfg["hyperparameters"]["gnn"]
    ov = {"learning_rate": float(g["learning_rate"]), "weight_decay": float(g["weight_decay"]), "dropout": float(g["dropout"])}
    return {
        "lightgbm": {y: dict(cfg["hyperparameters"]["lightgbm"]) for y in (2022, 2023, 2024)},
        "xgboost": {y: dict(cfg["hyperparameters"]["xgboost"]) for y in (2022, 2023, 2024)},
        "cnn_3x3": {y: dict(ov) for y in (2022, 2023, 2024)},
        "gatv2_full": {y: dict(ov) for y in (2022, 2023, 2024)},
    }


def run_audit_b1_qa(cfg: dict[str, Any], device: torch.device, tables_dir: Path, n_boot: int) -> None:
    print("\n================ AUDIT B1a: MCD64A1 Joint Pixel QA/Unc (R2, R4; <=1d,2d,3d) ================", flush=True)
    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"

    qa_audit_rows, qa_sum_list, qa_boot_list = [], [], []
    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        base, X_firms, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        all_dates = pd.date_range(f"{reg['start_year']}-01-01", f"{reg['end_year']}-12-31", freq="D")
        cache_p = raw_dir / f"{slug}_qa_cache" / f"mcd64a1_qa_{slug}.npz"
        burn_g, min_unc, qa_ok, stats = fetch_mcd64a1_qa_uncertainty(all_dates, reg, cache_p)
        qa_audit_rows.append({"biome": rkey, "slug": slug, **stats})
        print(f"  [B1 QA v2 {slug}] {stats}", flush=True)

        valid_idx = np.arange(7, len(all_dates) - 1, dtype=np.int64)
        hps = _load_tuning_hps(tables_dir, slug)
        for max_unc in (1, 2, 3):
            y_qa_full, st_thr = filter_mcd64a1_qa_uncertainty(burn_g, min_unc, qa_ok, max_uncertainty_days=max_unc)
            tag = f"qa_valid_unc_le{max_unc}d"
            print(f"  [B1 QA v2 {slug}] threshold<= {max_unc}d -> positives={st_thr['filtered_positives']}", flush=True)
            base_qa = _with_y(base, y_qa_full[valid_idx + 1])
            ds, db = _run_wf_dayt_and_hist(tag, rkey, base_qa, X_firms, cfg, hps, device, seeds_5, n_boot)
            qa_sum_list.append(ds)
            qa_boot_list.append(db)

    pd.DataFrame(qa_audit_rows).to_csv(tables_dir / "bulletproof_b1_mcd64a1_qa_audit.csv", index=False)
    pd.concat(qa_sum_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b1_qa_filtered_summary.csv", index=False)
    pd.concat(qa_boot_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b1_qa_filtered_bootstrap.csv", index=False)
    print("  [B1a] Saved all joint-pixel multi-threshold QA CSVs.", flush=True)


def run_audit_b1_viirs(cfg: dict[str, Any], device: torch.device, tables_dir: Path, n_boot: int) -> None:
    print("\n================ AUDIT B1b: VIIRS-Only (Zero-MODIS, R1/R2/R4) ================", flush=True)
    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"

    viirs_sum_list, viirs_boot_list = [], []
    base1 = load_gnn_base(raw_dir / "gnn_model", cfg)
    empty_m, v_df1 = _fetch_firms_range(list(range(2016, 2025)), raw_dir, cfg["region"], include_modis=False)
    X_firms1_vo, st1 = build_firms_features_from_frames(empty_m, v_df1, base1.input_dates, cfg, region_cfg=cfg["region"])
    print(f"  [B1 VIIRS-only R1] matched={st1['panel_matched_detections']}, active_cd={st1['active_cell_days']}", flush=True)
    ds1, db1 = _run_wf_dayt_and_hist("viirs_only", "region1_cordoba", base1, X_firms1_vo, cfg, _r1_canonical_hps(cfg), device, seeds_5, n_boot)
    viirs_sum_list.append(ds1)
    viirs_boot_list.append(db1)

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        base, _, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        empty_m, v_df = _fetch_firms_range(list(range(2018, 2025)), raw_dir, cfg[rkey], include_modis=False)
        X_f_vo, st_v = build_firms_features_from_frames(empty_m, v_df, base.input_dates, cfg, region_cfg=cfg[rkey])
        print(f"  [B1 VIIRS-only {slug}] matched={st_v['panel_matched_detections']}, active_cd={st_v['active_cell_days']}", flush=True)
        hps = _load_tuning_hps(tables_dir, slug)
        ds, db = _run_wf_dayt_and_hist("viirs_only", rkey, base, X_f_vo, cfg, hps, device, seeds_5, n_boot)
        viirs_sum_list.append(ds)
        viirs_boot_list.append(db)

    pd.concat(viirs_sum_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b1_viirs_only_summary.csv", index=False)
    pd.concat(viirs_boot_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b1_viirs_only_bootstrap.csv", index=False)
    print("  [B1b] Saved all VIIRS-only CSVs.", flush=True)


def run_audit_b2_utc(cfg: dict[str, Any], device: torch.device, tables_dir: Path, n_boot: int) -> None:
    print("\n================ AUDIT B2a: NASA POWER time-standard=UTC (R2, R4) ================", flush=True)
    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"

    diff_rows, utc_sum_list, utc_boot_list = [], [], []
    var_names = ["T2M", "RH2M", "PRECTOTCORR", "wind_u", "wind_v"]
    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        all_dates = pd.date_range(f"{reg['start_year']}-01-01", f"{reg['end_year']}-12-31", freq="D")
        cache_subdir = "region2_cache" if slug == "corrientes" else f"{slug}_cache"
        met_lst, _, _ = _fetch_nasa_power_grid(all_dates, reg, raw_dir / cache_subdir / f"power_{slug}.npz", time_standard=None)
        met_utc, imp_utc, wind_utc = _fetch_nasa_power_grid(all_dates, reg, raw_dir / cache_subdir / f"power_{slug}_utc.npz", time_standard="UTC")

        for vi, vn in enumerate(var_names):
            a = met_lst[:, :, vi].ravel().astype(np.float64)
            b = met_utc[:, :, vi].ravel().astype(np.float64)
            corr = float(np.corrcoef(a, b)[0, 1])
            mae = float(np.mean(np.abs(a - b)))
            diff_rows.append({"biome": rkey, "slug": slug, "variable": vn, "pearson_r_lst_vs_utc": corr, "mae_lst_vs_utc": mae})
            print(f"  [B2 POWER {slug}] {vn:12s} r={corr:.4f} MAE={mae:.4f}", flush=True)

        base, X_firms, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        valid_idx = np.arange(7, len(all_dates) - 1, dtype=np.int64)
        grid_n = int(reg["grid_n"])
        cell_blocks = np.array([(r // 5) * 5 + (c // 5) for r in range(grid_n) for c in range(grid_n)], dtype=np.int64)
        X_base_utc = base.X_base.copy()
        for lag_k, offset in enumerate((0, 1, 3, 7)):
            X_base_utc[:, :, lag_k * 5 : (lag_k + 1) * 5] = met_utc[valid_idx - offset][:, cell_blocks, :]
        X_base_utc[:, :, 22] = imp_utc[valid_idx][:, cell_blocks]
        base_utc = WildfireBaseData(
            X_base=X_base_utc, y=base.y, wind_uv=wind_utc[valid_idx].astype(np.float32),
            input_dates=base.input_dates, target_dates=base.target_dates, edge_index=base.edge_index,
            edge_static=base.edge_static, edge_src_point=base.edge_src_point,
            dir_east=base.dir_east, dir_north=base.dir_north,
            base_feature_names=base.base_feature_names, raw_metadata=base.raw_metadata,
        )
        hps = _load_tuning_hps(tables_dir, slug)
        ds, db = _run_wf_dayt_and_hist("power_utc", rkey, base_utc, X_firms, cfg, hps, device, seeds_5, n_boot, include_persistence=False)
        utc_sum_list.append(ds)
        utc_boot_list.append(db)

    pd.DataFrame(diff_rows).to_csv(tables_dir / "bulletproof_b2_power_utc_diff.csv", index=False)
    pd.concat(utc_sum_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b2_power_utc_summary.csv", index=False)
    pd.concat(utc_boot_list, ignore_index=True).to_csv(tables_dir / "bulletproof_b2_power_utc_bootstrap.csv", index=False)
    print("  [B2a] Saved all POWER UTC CSVs.", flush=True)


def run_audit_b2_cut(cfg: dict[str, Any], device: torch.device, tables_dir: Path) -> None:
    print("\n================ AUDIT B2b: Causal-Met UTC Cutoff Control (R1) ================", flush=True)
    raw_dir = ROOT / "data" / "raw"
    base1 = load_gnn_base(raw_dir / "gnn_model", cfg)
    m_df1, v_df1 = _fetch_firms_range(list(range(2016, 2025)), raw_dir, cfg["region"], include_modis=True)
    years = [2022, 2023, 2024]
    seeds_3 = [42, 123, 2024]
    ev_cfg = cfg["evaluation"]
    wf_splits = {y: get_walkforward_splits(base1.target_dates, y, int(ev_cfg["inner_val_days"]), str(ev_cfg["test_start"])) for y in years}
    y_wf = np.concatenate([base1.y[wf_splits[y].eval_days] for y in years], axis=0)
    d_wf = pd.DatetimeIndex(np.concatenate([base1.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))
    lgb_hp = dict(cfg["hyperparameters"]["lightgbm"])
    xgb_hp = dict(cfg["hyperparameters"]["xgboost"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    hp_ov = {"learning_rate": float(base_gnn_hp["learning_rate"]), "weight_decay": float(base_gnn_hp["weight_decay"]), "dropout": float(base_gnn_hp["dropout"])}
    bs_cuda = 32 if device.type == "cuda" else 8

    lag0_cols = {"temperature_2m_C", "relative_humidity_2m_pct", "precipitation_mm", "wind_u_model", "wind_v_model"}
    cut_rows = []
    for cutoff in (1200, 1800, 2100, 2359):
        X_f_cut, st = build_firms_features_from_frames(m_df1, v_df1, base1.input_dates, cfg, region_cfg=cfg["region"], max_acq_time_utc=cutoff)
        X_35, n_35 = select_regime_features(base1.X_base, X_f_cut, "full_35", cfg)
        keep_idx = [i for i, nm in enumerate(n_35) if nm not in lag0_cols]
        X_30 = np.ascontiguousarray(X_35[:, :, keep_idx], dtype=np.float32)
        n_30 = [n_35[i] for i in keep_idx]

        for mode, X_use, n_use in (("full_35_with_lag0_met", X_35, n_35), ("causal_no_lag0_met_30", X_30, n_30)):
            c_gnn = {
                y: _prepare_fold_gpu_cache(X_use, base1, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_use, cfg, device)
                for y in years
            }
            for mname in ("lightgbm", "xgboost", "gatv2_full"):
                sp_list = []
                for s in seeds_3:
                    parts = []
                    for y in years:
                        sp = wf_splits[y]
                        if mname == "lightgbm":
                            pr, _ = run_lightgbm_fold(X_use, base1.y, sp.train_days, sp.val_days, sp.eval_days, lgb_hp, seed=s)
                        elif mname == "xgboost":
                            pr, _ = run_xgboost_fold(X_use, base1.y, sp.train_days, sp.val_days, sp.eval_days, xgb_hp, seed=s)
                        else:
                            pr, _ = _train_neural_from_cache("gatv2_full", s, c_gnn[y], base_gnn_hp, hp_ov, device, batch_size=bs_cuda)
                        parts.append(pr)
                    sp_list.append(np.concatenate(parts, axis=0))
                p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
                em = compute_fold_metrics(y_wf, p_ens, d_wf, n_nodes=625, top_k=(10,))
                cut_rows.append({
                    "cutoff_utc": cutoff, "detections_matched": st["panel_matched_detections"],
                    "met_mode": mode, "model": mname, "ap_ensemble": float(em["ap"]),
                    "roc_auc": float(em["roc_auc"]), "p_at_10": float(em["precision_at_10"]),
                    "hits_at_10": int(em["hits_at_10"]),
                })
                print(f"  [B2 cutoff={cutoff:04d} | {mode:21s}] {mname:10s} AP={em['ap']:.4f} Hits@10={int(em['hits_at_10'])}", flush=True)
            del c_gnn
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pd.DataFrame(cut_rows).to_csv(tables_dir / "bulletproof_b2_utc_cutoff_causal_met.csv", index=False)
    print("  [B2b] Saved bulletproof_b2_utc_cutoff_causal_met.csv.", flush=True)


def run_audit_b3(cfg: dict[str, Any], device: torch.device, tables_dir: Path) -> None:
    print("\n================ AUDIT B3: 4-Quadrant Spatial Block CV (R2-R5) ================", flush=True)
    import lightgbm as lgb
    import xgboost as xgb

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    seeds_3 = [42, 123, 2024]
    bs_cuda = 64 if device.type == "cuda" else 8

    grid_n = 25
    cids = np.arange(grid_n * grid_n)
    rr, cc = cids // grid_n, cids % grid_n
    quad_id = np.full(grid_n * grid_n, -1, dtype=np.int64)
    quad_id[(rr < 12) & (cc < 12)] = 0
    quad_id[(rr < 12) & (cc > 12)] = 1
    quad_id[(rr > 12) & (cc < 12)] = 2
    quad_id[(rr > 12) & (cc > 12)] = 3

    rows = []
    for rkey in ("region2_corrientes", "region3_chaco_seco", "region4_delta_parana", "region5_chaco_oriental"):
        slug = BIOME_SLUGS[rkey]
        base, X_firms, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        hps = _load_tuning_hps(tables_dir, slug)
        # Use fold-2022 causally tuned HPs (tuned strictly on pre-2022 data!)
        lgb_hp = hps["lightgbm"][2022]
        xgb_hp = hps["xgboost"][2022]
        cnn_hp = hps["cnn_3x3"][2022]
        gat_hp = hps["gatv2_full"][2022]

        X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
        X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
        X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
        n_39 = n_35 + n_hist4

        pre_2022 = np.flatnonzero(base.target_dates < pd.Timestamp("2022-01-01")).astype(np.int64)
        tr_days, va_days = pre_2022[:-180], pre_2022[-180:]
        ev_days = np.flatnonzero((base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates < pd.Timestamp("2025-01-01"))).astype(np.int64)
        d_ev = base.target_dates[ev_days]

        specs = [
            ("heuristic_firms", "heur", 35),
            ("lightgbm_dayt", "lgb", 35), ("lightgbm_hist", "lgb", 39),
            ("xgboost_dayt", "xgb", 35), ("xgboost_hist", "xgb", 39),
            ("cnn_3x3_dayt", "cnn", 35), ("cnn_3x3_hist", "cnn", 39),
            ("gatv2_full_dayt", "gat", 35), ("gatv2_full_hist", "gat", 39),
        ]
        pooled_p: dict[str, list[np.ndarray]] = {m: [] for m, _, _ in specs}
        pooled_y: list[np.ndarray] = []

        for q in range(4):
            ev_nodes = np.flatnonzero(quad_id == q)
            tr_nodes = np.flatnonzero((quad_id >= 0) & (quad_id != q))
            b_tr = _slice_sub_base(base, tr_nodes)
            b_ev = _slice_sub_base(base, ev_nodes)
            y_q = b_ev.y[ev_days]
            pooled_y.append(y_q)

            # Build neural caches with train-only scaler on b_tr and evaluate on b_ev
            caches: dict[int, dict[str, Any]] = {}
            for nf, X_all, n_all in ((35, X_35, n_35), (39, X_39, n_39)):
                X_tr_sub = X_all[:, tr_nodes, :]
                X_ev_sub = X_all[:, ev_nodes, :]
                c_tr = _prepare_fold_gpu_cache(X_tr_sub, b_tr, tr_days, va_days, tr_days[:1], n_all, cfg, device)
                # Build matching eval tensors using train-only scaler from b_tr
                from wildfire_gnn.data import fit_edge_scaler, fit_feature_scaler
                from run_gnn_colab import _scale_graph_split as _sgs
                sc_idx, xm, xs = fit_feature_scaler(X_tr_sub, tr_days, n_all, set(cfg["features"]["unscaled_cols"]))
                em_e, es_e = fit_edge_scaler(b_tr, tr_days)
                x_e_s = X_ev_sub[ev_days].copy()
                x_e_s[:, :, sc_idx] = (x_e_s[:, :, sc_idx] - xm) / xs
                w_e = b_ev.wind_uv[ev_days]
                proj_e = w_e[:, b_ev.edge_src_point, 0] * b_ev.dir_east[None, :] + w_e[:, b_ev.edge_src_point, 1] * b_ev.dir_north[None, :]
                ea_e = np.stack([
                    np.broadcast_to(b_ev.edge_static[None, :, 0], proj_e.shape),
                    proj_e,
                    np.broadcast_to(b_ev.edge_static[None, :, 1], proj_e.shape),
                ], axis=-1).astype(np.float32)
                ea_e = (ea_e - em_e) / es_e
                c_tr["X_ev"] = torch.from_numpy(np.ascontiguousarray(x_e_s, dtype=np.float32)).to(device)
                c_tr["EA_ev"] = torch.from_numpy(np.ascontiguousarray(ea_e, dtype=np.float32)).to(device)
                c_tr["edge_index_ev"] = torch.as_tensor(b_ev.edge_index, dtype=torch.long, device=device)
                caches[nf] = c_tr

            for mname, kind, nf in specs:
                X_all = X_35 if nf == 35 else X_39
                X_tr_sub = X_all[:, tr_nodes, :]
                X_ev_sub = X_all[:, ev_nodes, :]
                if kind == "heur":
                    p_ens = predict_heuristic_firms(X_firms[ev_days][:, ev_nodes, :], firms_names)
                elif kind in ("lgb", "xgb"):
                    X_t, y_t = _flatten_days(X_tr_sub, b_tr.y, tr_days)
                    X_v, y_v = _flatten_days(X_tr_sub, b_tr.y, va_days)
                    X_e = np.ascontiguousarray(X_ev_sub[ev_days].reshape(-1, X_ev_sub.shape[-1]), dtype=np.float32)
                    sp_l = []
                    for s in seeds_3:
                        if kind == "lgb":
                            clf = lgb.LGBMClassifier(
                                objective="binary", metric="binary_logloss", learning_rate=float(lgb_hp["learning_rate"]),
                                num_leaves=int(lgb_hp["num_leaves"]), max_depth=int(lgb_hp["max_depth"]),
                                min_child_samples=int(lgb_hp["min_child_samples"]), subsample=float(lgb_hp["subsample"]),
                                subsample_freq=1, colsample_bytree=float(lgb_hp["colsample_bytree"]),
                                reg_alpha=float(lgb_hp["reg_alpha"]), reg_lambda=float(lgb_hp["reg_lambda"]),
                                max_bin=int(lgb_hp["max_bin"]), n_estimators=int(lgb_hp["n_estimators"]),
                                random_state=s, n_jobs=-1, verbose=-1, force_col_wise=True,
                            )
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(int(lgb_hp["early_stopping_rounds"]), verbose=False)])
                                pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(len(ev_days), len(ev_nodes))
                        else:
                            clf = xgb.XGBClassifier(
                                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                                device="cuda" if device.type == "cuda" else "cpu",
                                learning_rate=float(xgb_hp["learning_rate"]), max_depth=int(xgb_hp["max_depth"]),
                                min_child_weight=float(xgb_hp["min_child_weight"]), subsample=float(xgb_hp["subsample"]),
                                colsample_bytree=float(xgb_hp["colsample_bytree"]), reg_alpha=float(xgb_hp["reg_alpha"]),
                                reg_lambda=float(xgb_hp["reg_lambda"]), max_bin=int(xgb_hp["max_bin"]),
                                n_estimators=int(xgb_hp["n_estimators"]), early_stopping_rounds=int(xgb_hp["early_stopping_rounds"]),
                                random_state=s, n_jobs=-1,
                            )
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
                                pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(len(ev_days), len(ev_nodes))
                        sp_l.append(pr)
                    p_ens = np.mean(np.stack(sp_l, axis=0), axis=0).astype(np.float32)
                else:
                    # Handle 12x12 CNN eval gracefully via manual GNN/CNN eval on 12x12 grid
                    p_ens = _train_eval_spatial_neural(
                        "cnn_3x3" if kind == "cnn" else "gatv2_full",
                        seeds_3, caches[nf], base_gnn_hp,
                        cnn_hp if kind == "cnn" else gat_hp, device, bs_cuda, len(ev_days), len(ev_nodes),
                    )

                qm = compute_fold_metrics(y_q, p_ens, d_ev, n_nodes=len(ev_nodes), top_k=(5,))
                rows.append({
                    "biome": rkey, "slug": slug, "quadrant": f"Q{q}", "model": mname,
                    "ap": float(qm["ap"]), "roc_auc": float(qm["roc_auc"]), "p_at_k": float(qm["precision_at_5"]),
                })
                pooled_p[mname].append(p_ens)
            del caches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        y_all_q = np.concatenate(pooled_y, axis=1)
        for mname, _, _ in specs:
            p_all_q = np.concatenate(pooled_p[mname], axis=1)
            pm = compute_fold_metrics(y_all_q, p_all_q, d_ev, n_nodes=y_all_q.shape[1], top_k=(10,))
            rows.append({
                "biome": rkey, "slug": slug, "quadrant": "POOLED_4Q", "model": mname,
                "ap": float(pm["ap"]), "roc_auc": float(pm["roc_auc"]), "p_at_k": float(pm["precision_at_10"]),
            })
            print(f"  [B3 {slug} POOLED_4Q] {mname:16s} AP={pm['ap']:.4f} ROC={pm['roc_auc']:.4f}", flush=True)

        pd.DataFrame(rows).to_csv(tables_dir / "bulletproof_b3_spatial_cv_r2_r5.csv", index=False)
    print("  [B3] Saved bulletproof_b3_spatial_cv_r2_r5.csv.", flush=True)


def _train_eval_spatial_neural(
    arch: str,
    seeds: list[int],
    cache: dict[str, Any],
    base_gnn_hp: dict[str, Any],
    hp_ov: dict[str, Any],
    device: torch.device,
    batch_size: int,
    n_ev_days: int,
    n_ev_nodes: int,
) -> np.ndarray:
    """Train CNN/GATv2 on non-square 432-node train set (CNN uses padded 25x25 masked conv) and eval on 144 nodes."""
    if arch == "gatv2_full":
        from run_q2_hardening import _predict_logits_dyn
        from run_gnn_colab import build_batched_edge_index, set_seed
        from wildfire_gnn.metrics import apply_platt_scaler, fit_platt_scaler, sigmoid_np
        from wildfire_gnn.models_gnn import build_neural_model
        import torch.nn.functional as F

        hp = dict(base_gnn_hp)
        hp.update(hp_ov)
        X_tr, EA_tr, Y_tr = cache["X_tr"], cache["EA_tr_full"], cache["Y_tr"]
        X_va, EA_va, y_va_np = cache["X_va"], cache["EA_va_full"], cache["y_va_np"]
        X_ev, EA_ev = cache["X_ev"], cache["EA_ev_full"]
        ei_tr = cache["ei"]
        ei_ev = cache["edge_index_ev"]
        n_tr, n_nodes_tr, n_f = X_tr.shape
        pos = int((Y_tr > 0.5).sum().item())
        neg = int(Y_tr.numel() - pos)
        pw = torch.tensor((neg / max(1, pos)) * float(hp["pos_weight_scale"]), device=device, dtype=torch.float32)

        sp_list = []
        for s in seeds:
            set_seed(s)
            model = build_neural_model("gatv2_full", n_f, hp).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))
            e_cache_tr: dict[int, torch.Tensor] = {}
            e_cache_ev: dict[int, torch.Tensor] = {}
            best_ap, best_st, pat = -1.0, None, int(hp["patience"])
            for _ in range(1, int(hp["max_epochs"]) + 1):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, batch_size):
                    idx = perm[st : st + batch_size]
                    bs = int(idx.shape[0])
                    if bs not in e_cache_tr:
                        e_cache_tr[bs] = build_batched_edge_index(ei_tr, n_nodes_tr, bs)
                    opt.zero_grad(set_to_none=True)
                    logits = model(X_tr[idx].reshape(bs * n_nodes_tr, n_f), e_cache_tr[bs], EA_tr[idx].reshape(bs * ei_tr.shape[1], EA_tr.shape[-1]))
                    loss = F.binary_cross_entropy_with_logits(logits, Y_tr[idx].reshape(bs * n_nodes_tr), pos_weight=pw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                va_l = _predict_logits_dyn(model, X_va, EA_va, ei_tr, e_cache_tr, batch_size * 2)
                vap = float(average_precision_score(y_va_np, sigmoid_np(va_l).ravel()))
                if vap > best_ap:
                    best_ap, best_st, pat = vap, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, int(hp["patience"])
                else:
                    pat -= 1
                    if pat <= 0:
                        break
            if best_st is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            va_l = _predict_logits_dyn(model, X_va, EA_va, ei_tr, e_cache_tr, batch_size * 2)
            ev_l = _predict_logits_dyn(model, X_ev, EA_ev, ei_ev, e_cache_ev, batch_size * 2)
            a, b = fit_platt_scaler(va_l, y_va_np)
            sp_list.append(apply_platt_scaler(ev_l, a, b).reshape(n_ev_days, n_ev_nodes))
        return np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)

    # For CNN on 12x12 quadrant evaluation, run per-quadrant masked 25x25 Conv2d using full 25x25 context with buffer excluded from loss/eval
    raise RuntimeError("CNN spatial CV must use _run_cnn_masked_25x25 helper.")


def _run_cnn_masked_25x25(
    seeds: list[int],
    X_all: np.ndarray,
    base: WildfireBaseData,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    ev_days: np.ndarray,
    tr_nodes: np.ndarray,
    ev_nodes: np.ndarray,
    feat_names: list[str],
    cfg: dict[str, Any],
    base_gnn_hp: dict[str, Any],
    hp_ov: dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Train WildfireCNN on full 25x25 grid with loss/val masked strictly to tr_nodes (432), eval on ev_nodes (144)."""
    import torch.nn.functional as F
    from run_gnn_colab import set_seed
    from wildfire_gnn.data import fit_feature_scaler
    from wildfire_gnn.metrics import apply_platt_scaler, fit_platt_scaler, sigmoid_np
    from wildfire_gnn.models_gnn import build_neural_model

    hp = dict(base_gnn_hp)
    hp.update(hp_ov)
    unscaled = set(cfg["features"]["unscaled_cols"])
    # Fit scaler strictly on tr_nodes & tr_days
    X_tr_only = X_all[:, tr_nodes, :]
    sc_idx, xm, xs = fit_feature_scaler(X_tr_only, tr_days, feat_names, unscaled)

    def _mk_t(days: np.ndarray, zero_ev: bool) -> torch.Tensor:
        arr = X_all[days].copy()
        if zero_ev:
            arr[:, ev_nodes, :] = 0.0
        arr[:, :, sc_idx] = (arr[:, :, sc_idx] - xm) / xs
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

    X_tr_t = _mk_t(tr_days, zero_ev=True)
    X_va_t = _mk_t(va_days, zero_ev=True)
    X_ev_t = _mk_t(ev_days, zero_ev=False)
    Y_tr_t = torch.from_numpy(np.ascontiguousarray(base.y[tr_days], dtype=np.float32)).to(device)
    Y_va_np = np.ascontiguousarray(base.y[va_days][:, tr_nodes], dtype=np.uint8)
    tr_idx_t = torch.as_tensor(tr_nodes, dtype=torch.long, device=device)
    ev_idx_t = torch.as_tensor(ev_nodes, dtype=torch.long, device=device)

    n_tr, n_nodes, n_f = X_tr_t.shape
    pos = int((Y_tr_t[:, tr_idx_t] > 0.5).sum().item())
    neg = int(len(tr_days) * len(tr_nodes) - pos)
    pw = torch.tensor((neg / max(1, pos)) * float(hp["pos_weight_scale"]), device=device, dtype=torch.float32)
    ei_dummy = torch.zeros((2, 0), dtype=torch.long, device=device)

    sp_list = []
    for s in seeds:
        set_seed(s)
        model = build_neural_model("cnn_3x3", n_f, hp).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))
        best_ap, best_st, pat = -1.0, None, int(hp["patience"])
        for _ in range(1, int(hp["max_epochs"]) + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, batch_size):
                idx = perm[st : st + batch_size]
                bs = int(idx.shape[0])
                opt.zero_grad(set_to_none=True)
                logits = model(X_tr_t[idx].reshape(bs * n_nodes, n_f), ei_dummy, None).view(bs, n_nodes)
                loss = F.binary_cross_entropy_with_logits(logits[:, tr_idx_t], Y_tr_t[idx][:, tr_idx_t], pos_weight=pw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                va_l = torch.cat([
                    model(X_va_t[st : min(st + batch_size * 2, len(va_days))].reshape(-1, n_f), ei_dummy, None)
                    .view(min(batch_size * 2, len(va_days) - st), n_nodes)[:, tr_idx_t]
                    for st in range(0, len(va_days), batch_size * 2)
                ], dim=0).cpu().numpy()
            vap = float(average_precision_score(Y_va_np.ravel(), sigmoid_np(va_l).ravel()))
            if vap > best_ap:
                best_ap, best_st, pat = vap, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, int(hp["patience"])
            else:
                pat -= 1
                if pat <= 0:
                    break
        if best_st is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        model.eval()
        with torch.no_grad():
            va_l = torch.cat([
                model(X_va_t[st : min(st + batch_size * 2, len(va_days))].reshape(-1, n_f), ei_dummy, None)
                .view(min(batch_size * 2, len(va_days) - st), n_nodes)[:, tr_idx_t]
                for st in range(0, len(va_days), batch_size * 2)
            ], dim=0).cpu().numpy()
            ev_l = torch.cat([
                model(X_ev_t[st : min(st + batch_size * 2, len(ev_days))].reshape(-1, n_f), ei_dummy, None)
                .view(min(batch_size * 2, len(ev_days) - st), n_nodes)[:, ev_idx_t]
                for st in range(0, len(ev_days), batch_size * 2)
            ], dim=0).cpu().numpy()
        a, b = fit_platt_scaler(va_l, Y_va_np.ravel())
        sp_list.append(apply_platt_scaler(ev_l, a, b).astype(np.float32))
    return np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)


def run_audit_b3_fixed(cfg: dict[str, Any], device: torch.device, tables_dir: Path) -> None:
    """Clean 4-quadrant buffered spatial CV across R2-R5 using masked 25x25 CNN & induced GATv2."""
    print("\n================ AUDIT B3: 4-Quadrant Spatial Block CV (R2-R5) ================", flush=True)
    import lightgbm as lgb
    import xgboost as xgb
    from wildfire_gnn.data import fit_edge_scaler, fit_feature_scaler

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    seeds_3 = [42, 123, 2024]
    bs_cuda = 64 if device.type == "cuda" else 8

    grid_n = 25
    cids = np.arange(grid_n * grid_n)
    rr, cc = cids // grid_n, cids % grid_n
    quad_id = np.full(grid_n * grid_n, -1, dtype=np.int64)
    quad_id[(rr < 12) & (cc < 12)] = 0
    quad_id[(rr < 12) & (cc > 12)] = 1
    quad_id[(rr > 12) & (cc < 12)] = 2
    quad_id[(rr > 12) & (cc > 12)] = 3

    rows = []
    for rkey in ("region2_corrientes", "region3_chaco_seco", "region4_delta_parana", "region5_chaco_oriental"):
        slug = BIOME_SLUGS[rkey]
        base, X_firms, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        hps = _load_tuning_hps(tables_dir, slug)
        lgb_hp, xgb_hp, cnn_hp, gat_hp = hps["lightgbm"][2022], hps["xgboost"][2022], hps["cnn_3x3"][2022], hps["gatv2_full"][2022]

        X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
        X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
        X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
        n_39 = n_35 + n_hist4

        pre_2022 = np.flatnonzero(base.target_dates < pd.Timestamp("2022-01-01")).astype(np.int64)
        tr_days, va_days = pre_2022[:-180], pre_2022[-180:]
        ev_days = np.flatnonzero((base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates < pd.Timestamp("2025-01-01"))).astype(np.int64)
        d_ev = base.target_dates[ev_days]

        specs = [
            ("heuristic_firms", "heur", 35),
            ("lightgbm_dayt", "lgb", 35), ("lightgbm_hist", "lgb", 39),
            ("xgboost_dayt", "xgb", 35), ("xgboost_hist", "xgb", 39),
            ("cnn_3x3_dayt", "cnn", 35), ("cnn_3x3_hist", "cnn", 39),
            ("gatv2_full_dayt", "gat", 35), ("gatv2_full_hist", "gat", 39),
        ]
        pooled_p: dict[str, list[np.ndarray]] = {m: [] for m, _, _ in specs}
        pooled_y: list[np.ndarray] = []

        for q in range(4):
            ev_nodes = np.flatnonzero(quad_id == q)
            tr_nodes = np.flatnonzero((quad_id >= 0) & (quad_id != q))
            b_tr = _slice_sub_base(base, tr_nodes)
            b_ev = _slice_sub_base(base, ev_nodes)
            y_q = b_ev.y[ev_days]
            pooled_y.append(y_q)

            caches_gat: dict[int, dict[str, Any]] = {}
            for nf, X_all, n_all in ((35, X_35, n_35), (39, X_39, n_39)):
                X_tr_sub = X_all[:, tr_nodes, :]
                X_ev_sub = X_all[:, ev_nodes, :]
                c_tr = _prepare_fold_gpu_cache(X_tr_sub, b_tr, tr_days, va_days, tr_days[:1], n_all, cfg, device)
                sc_idx, xm, xs = fit_feature_scaler(X_tr_sub, tr_days, n_all, set(cfg["features"]["unscaled_cols"]))
                em_e, es_e = fit_edge_scaler(b_tr, tr_days)
                x_e_s = X_ev_sub[ev_days].copy()
                x_e_s[:, :, sc_idx] = (x_e_s[:, :, sc_idx] - xm) / xs
                w_e = b_ev.wind_uv[ev_days]
                proj_e = w_e[:, b_ev.edge_src_point, 0] * b_ev.dir_east[None, :] + w_e[:, b_ev.edge_src_point, 1] * b_ev.dir_north[None, :]
                ea_e = np.stack([
                    np.broadcast_to(b_ev.edge_static[None, :, 0], proj_e.shape),
                    proj_e,
                    np.broadcast_to(b_ev.edge_static[None, :, 1], proj_e.shape),
                ], axis=-1).astype(np.float32)
                ea_e = (ea_e - em_e) / es_e
                c_tr["X_ev"] = torch.from_numpy(np.ascontiguousarray(x_e_s, dtype=np.float32)).to(device)
                c_tr["EA_ev_full"] = torch.from_numpy(np.ascontiguousarray(ea_e, dtype=np.float32)).to(device)
                c_tr["edge_index_ev"] = torch.as_tensor(b_ev.edge_index, dtype=torch.long, device=device)
                caches_gat[nf] = c_tr

            for mname, kind, nf in specs:
                X_all = X_35 if nf == 35 else X_39
                n_all = n_35 if nf == 35 else n_39
                X_tr_sub = X_all[:, tr_nodes, :]
                X_ev_sub = X_all[:, ev_nodes, :]
                if kind == "heur":
                    p_ens = predict_heuristic_firms(X_firms[ev_days][:, ev_nodes, :], firms_names)
                elif kind in ("lgb", "xgb"):
                    X_t, y_t = _flatten_days(X_tr_sub, b_tr.y, tr_days)
                    X_v, y_v = _flatten_days(X_tr_sub, b_tr.y, va_days)
                    X_e = np.ascontiguousarray(X_ev_sub[ev_days].reshape(-1, X_ev_sub.shape[-1]), dtype=np.float32)
                    sp_l = []
                    for s in seeds_3:
                        if kind == "lgb":
                            clf = lgb.LGBMClassifier(
                                objective="binary", metric="binary_logloss", learning_rate=float(lgb_hp["learning_rate"]),
                                num_leaves=int(lgb_hp["num_leaves"]), max_depth=int(lgb_hp["max_depth"]),
                                min_child_samples=int(lgb_hp["min_child_samples"]), subsample=float(lgb_hp["subsample"]),
                                subsample_freq=1, colsample_bytree=float(lgb_hp["colsample_bytree"]),
                                reg_alpha=float(lgb_hp["reg_alpha"]), reg_lambda=float(lgb_hp["reg_lambda"]),
                                max_bin=int(lgb_hp["max_bin"]), n_estimators=int(lgb_hp["n_estimators"]),
                                random_state=s, n_jobs=-1, verbose=-1, force_col_wise=True,
                            )
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(int(lgb_hp["early_stopping_rounds"]), verbose=False)])
                                pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(len(ev_days), len(ev_nodes))
                        else:
                            clf = xgb.XGBClassifier(
                                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                                device="cuda" if device.type == "cuda" else "cpu",
                                learning_rate=float(xgb_hp["learning_rate"]), max_depth=int(xgb_hp["max_depth"]),
                                min_child_weight=float(xgb_hp["min_child_weight"]), subsample=float(xgb_hp["subsample"]),
                                colsample_bytree=float(xgb_hp["colsample_bytree"]), reg_alpha=float(xgb_hp["reg_alpha"]),
                                reg_lambda=float(xgb_hp["reg_lambda"]), max_bin=int(xgb_hp["max_bin"]),
                                n_estimators=int(xgb_hp["n_estimators"]), early_stopping_rounds=int(xgb_hp["early_stopping_rounds"]),
                                random_state=s, n_jobs=-1,
                            )
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", UserWarning)
                                clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
                                pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(len(ev_days), len(ev_nodes))
                        sp_l.append(pr)
                    p_ens = np.mean(np.stack(sp_l, axis=0), axis=0).astype(np.float32)
                elif kind == "cnn":
                    p_ens = _run_cnn_masked_25x25(seeds_3, X_all, base, tr_days, va_days, ev_days, tr_nodes, ev_nodes, n_all, cfg, base_gnn_hp, cnn_hp, device, bs_cuda)
                else:
                    p_ens = _train_eval_spatial_neural("gatv2_full", seeds_3, caches_gat[nf], base_gnn_hp, gat_hp, device, bs_cuda, len(ev_days), len(ev_nodes))

                qm = compute_fold_metrics(y_q, p_ens, d_ev, n_nodes=len(ev_nodes), top_k=(5,))
                rows.append({"biome": rkey, "slug": slug, "quadrant": f"Q{q}", "model": mname, "ap": float(qm["ap"]), "roc_auc": float(qm["roc_auc"]), "p_at_k": float(qm["precision_at_5"])})
                pooled_p[mname].append(p_ens)
            del caches_gat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        y_all_q = np.concatenate(pooled_y, axis=1)
        for mname, _, _ in specs:
            p_all_q = np.concatenate(pooled_p[mname], axis=1)
            pm = compute_fold_metrics(y_all_q, p_all_q, d_ev, n_nodes=y_all_q.shape[1], top_k=(10,))
            rows.append({"biome": rkey, "slug": slug, "quadrant": "POOLED_4Q", "model": mname, "ap": float(pm["ap"]), "roc_auc": float(pm["roc_auc"]), "p_at_k": float(pm["precision_at_10"])})
            print(f"  [B3 {slug} POOLED_4Q] {mname:16s} AP={pm['ap']:.4f} ROC={pm['roc_auc']:.4f}", flush=True)

        pd.DataFrame(rows).to_csv(tables_dir / "bulletproof_b3_spatial_cv_r2_r5.csv", index=False)
    print("  [B3] Saved bulletproof_b3_spatial_cv_r2_r5.csv.", flush=True)


def _bootstrap_8_contrasts(
    y_eval: np.ndarray,
    d_eval: pd.DatetimeIndex,
    ens_preds: dict[str, np.ndarray],
    seed_preds: dict[str, list[np.ndarray]],
    n_boot: int,
    meta: dict[str, Any],
    stratum_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute paired B=10,000 circular-block bootstrap + seed stats + local m=8 Holm.

    When ``stratum_mask`` is provided, circular moving blocks of 7 and 14 days are
    drawn from the FULL calendar (``y_eval``, ``d_eval``) and ``stratum_mask`` is
    applied inside each resampled replicate (preventing calendar compression).
    """
    rows = []
    smask = None if stratum_mask is None else np.asarray(stratum_mask, dtype=bool).ravel()
    bmode = "calendar_block_global" if smask is None else "calendar_block_stratum"
    for ma, mb in CONTRASTS_8:
        if smask is None:
            b7 = _paired_block_bootstrap_fast(y_eval, ens_preds[ma], ens_preds[mb], d_eval, 10, n_boot, 7, 42)
            b14 = _paired_block_bootstrap_fast(y_eval, ens_preds[ma], ens_preds[mb], d_eval, 10, n_boot, 14, 42)
            aps_a = [float(average_precision_score(y_eval.ravel(), p.ravel())) for p in seed_preds[ma]]
            aps_b = [float(average_precision_score(y_eval.ravel(), p.ravel())) for p in seed_preds[mb]]
            nv7, nv14 = int(n_boot), int(n_boot)
        else:
            b7 = paired_calendar_stratum_bootstrap(
                y_eval, ens_preds[ma], ens_preds[mb], d_eval, smask, k=10, n_boot=n_boot, block_days=7, seed=42
            )
            b14 = paired_calendar_stratum_bootstrap(
                y_eval, ens_preds[ma], ens_preds[mb], d_eval, smask, k=10, n_boot=n_boot, block_days=14, seed=42
            )
            y_s_flat = y_eval[smask].ravel()
            aps_a = [float(average_precision_score(y_s_flat, p[smask].ravel())) for p in seed_preds[ma]]
            aps_b = [float(average_precision_score(y_s_flat, p[smask].ravel())) for p in seed_preds[mb]]
            nv7, nv14 = int(b7["n_valid_boot"]), int(b14["n_valid_boot"])
        rows.append({
            **meta, "bootstrap_mode": bmode, "model_a": ma, "model_b": mb,
            "ap_a": b7["ap_a"], "ap_b": b7["ap_b"], "delta_ap": b7["delta_ap"],
            "ci95_low_7d": b7["delta_ap_ci_low"], "ci95_high_7d": b7["delta_ap_ci_high"],
            "p_ap_7d": b7["p_value_ap"], "p_ap_14d": b14["p_value_ap"],
            "n_valid_boot_7d": nv7, "n_valid_boot_14d": nv14,
            "delta_p10": b7["delta_p_at_10"], "p_p10_7d": b7["p_value_p_at_10"],
            **_seed_paired_stats(aps_a, aps_b),
        })
    dfb = pd.DataFrame(rows)
    dfb["p_holm_ap_7d"] = holm_bonferroni(dfb["p_ap_7d"].to_numpy())
    dfb["p_holm_ap_14d"] = holm_bonferroni(dfb["p_ap_14d"].to_numpy())
    return dfb


def _add_global_holm(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Append global cross-biome Holm-Bonferroni columns (e.g. m=32 across 4 biomes x 8 contrasts)."""
    out = df.copy()
    if group_cols is None:
        out["p_holm_global32_ap_7d"] = holm_bonferroni(out["p_ap_7d"].to_numpy())
        out["p_holm_global32_ap_14d"] = holm_bonferroni(out["p_ap_14d"].to_numpy())
        return out
    out["p_holm_global32_ap_7d"] = np.nan
    out["p_holm_global32_ap_14d"] = np.nan
    for _, idx in out.groupby(group_cols).groups.items():
        idx_arr = list(idx)
        out.loc[idx_arr, "p_holm_global32_ap_7d"] = holm_bonferroni(out.loc[idx_arr, "p_ap_7d"].to_numpy())
        out.loc[idx_arr, "p_holm_global32_ap_14d"] = holm_bonferroni(out.loc[idx_arr, "p_ap_14d"].to_numpy())
    return out


def run_audit_b4(cfg: dict[str, Any], device: torch.device, tables_dir: Path, n_boot: int) -> None:
    print("\n================ AUDIT B4: Exploratory Frozen 2025 OOT Holdout (R2-R5, Full Inference + QA) ================", flush=True)
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    bs_cuda = 64 if device.type == "cuda" else 8

    sum_rows, h30_rows, boot_dfs, h30_boot_dfs = [], [], [], []
    qa_audit_rows, qa_sum_rows, qa_boot_dfs = [], [], []
    dates_2025 = pd.date_range("2025-01-01", "2025-12-31", freq="D")

    for rkey in ("region2_corrientes", "region3_chaco_seco", "region4_delta_parana", "region5_chaco_oriental"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        base, X_firms, _ = build_open_region_dataset_extended(cfg, rkey, raw_dir, proc_dir, end_year=2025, time_standard=None, viirs_only=False)
        hps = _load_tuning_hps(tables_dir, slug)
        # Strictly causal: reuse fold-2024 tuned HPs (tuned on 2023 inner val, zero 2025 leakage)
        lgb_hp, xgb_hp, cnn_hp, gat_hp = hps["lightgbm"][2024], hps["xgboost"][2024], hps["cnn_3x3"][2024], hps["gatv2_full"][2024]

        pre_2025 = np.flatnonzero(base.target_dates < pd.Timestamp("2025-01-01")).astype(np.int64)
        tr_days, va_days = pre_2025[:-180], pre_2025[-180:]
        ev_days = np.flatnonzero((base.target_dates >= pd.Timestamp("2025-01-01")) & (base.target_dates <= pd.Timestamp("2025-12-31"))).astype(np.int64)
        y_ev = base.y[ev_days]
        d_ev = base.target_dates[ev_days]

        X_35, n_35 = select_regime_features(base.X_base, X_firms, "full_35", cfg)
        X_hist4, n_hist4 = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
        X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
        n_39 = n_35 + n_hist4

        # Zero-ML baselines
        w_spd = np.hypot(base.X_base[:, :, 3], base.X_base[:, :, 4]) * 3.6
        fwi_all = compute_fwi_grid(base.X_base[:, :, 0], base.X_base[:, :, 1], base.X_base[:, :, 2], w_spd, base.input_dates.month.to_numpy(), southern_hemisphere=True)["fwi"]
        p_fwi = fwi_all[ev_days].astype(np.float32)
        p_heur = predict_heuristic_firms(X_firms[ev_days], firms_names)
        p_per = predict_burn_persistence(base.y, ev_days, window_days=7, decay=0.7)
        for mname, parr in (("fwi_raw", p_fwi), ("heuristic_firms", p_heur), ("persistence_7d", p_per)):
            em = compute_fold_metrics(y_ev, parr, d_ev, n_nodes=625, top_k=(10,))
            sum_rows.append({
                "biome": rkey, "slug": slug, "window": "oot_2025", "n_days": len(y_ev),
                "positives": int(y_ev.sum()), "prevalence": float(y_ev.mean()), "model": mname, "n_seeds": 1,
                "ap_ensemble": float(em["ap"]), "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]), "hits_at_10": int(em["hits_at_10"]),
            })

        c35 = _prepare_fold_gpu_cache(X_35, base, tr_days, va_days, ev_days, n_35, cfg, device)
        c39 = _prepare_fold_gpu_cache(X_39, base, tr_days, va_days, ev_days, n_39, cfg, device)

        specs_8 = (
            ("lightgbm_dayt", "lgb", 35), ("lightgbm_hist", "lgb", 39),
            ("xgboost_dayt", "xgb", 35), ("xgboost_hist", "xgb", 39),
            ("cnn_3x3_dayt", "cnn", 35), ("cnn_3x3_hist", "cnn", 39),
            ("gatv2_full_dayt", "gat", 35), ("gatv2_full_hist", "gat", 39),
        )
        ens_preds: dict[str, np.ndarray] = {}
        seed_preds: dict[str, list[np.ndarray]] = {}
        for mname, kind, nf in specs_8:
            X_u = X_35 if nf == 35 else X_39
            c_u = c35 if nf == 35 else c39
            sp_l = []
            for s in seeds_5:
                if kind == "lgb":
                    pr, _ = run_lightgbm_fold(X_u, base.y, tr_days, va_days, ev_days, lgb_hp, seed=s)
                elif kind == "xgb":
                    pr, _ = run_xgboost_fold(X_u, base.y, tr_days, va_days, ev_days, xgb_hp, seed=s)
                elif kind == "cnn":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, c_u, base_gnn_hp, cnn_hp, device, batch_size=bs_cuda)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, c_u, base_gnn_hp, gat_hp, device, batch_size=bs_cuda)
                sp_l.append(pr)
            p_ens = np.mean(np.stack(sp_l, axis=0), axis=0).astype(np.float32)
            ens_preds[mname] = p_ens
            seed_preds[mname] = sp_l
            em = compute_fold_metrics(y_ev, p_ens, d_ev, n_nodes=625, top_k=(10,))
            print(f"  [B4 OOT-2025 {slug}] {mname:16s} AP={em['ap']:.4f} ROC={em['roc_auc']:.4f} Hits@10={int(em['hits_at_10'])}", flush=True)
            sum_rows.append({
                "biome": rkey, "slug": slug, "window": "oot_2025", "n_days": len(y_ev),
                "positives": int(y_ev.sum()), "prevalence": float(y_ev.mean()), "model": mname, "n_seeds": len(seeds_5),
                "ap_ensemble": float(em["ap"]), "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]), "hits_at_10": int(em["hits_at_10"]),
            })

        del c35, c39
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Global 2025 bootstrap (with 95% CIs + per-biome m=8 Holm; global m=32 added after loop)
        dfb = _bootstrap_8_contrasts(
            y_ev, d_ev, ens_preds, seed_preds, n_boot,
            {"biome": rkey, "slug": slug, "window": "oot_2025"},
        )
        boot_dfs.append(dfb)

        # high_ge30 2025 stratum + full-calendar circular block bootstrap (no calendar compression!)
        idx_own = firms_names.index("firms_active_t")
        fc = (X_firms[ev_days, :, idx_own] > 0).sum(axis=1)
        hmask = fc >= 30

        # Cache per-biome 2025 predictions + hmask + y_ev so downstream audits need zero retraining
        b4_cache_dir = raw_dir / "b4_preds_cache"
        b4_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_payload: dict[str, Any] = {
            "d_ev_ns": d_ev.asi8,
            "y_ev": y_ev.astype(np.uint8),
            "hmask": hmask.astype(np.uint8),
            "persistence_7d": p_per.astype(np.float32),
            "fwi_raw": p_fwi.astype(np.float32),
            "heuristic_firms": p_heur.astype(np.float32),
        }
        for mname, parr in ens_preds.items():
            cache_payload[f"ens_{mname}"] = parr.astype(np.float32)
        for mname, slist in seed_preds.items():
            cache_payload[f"seed_{mname}"] = np.stack(slist, axis=0).astype(np.float32)
        np.savez_compressed(b4_cache_dir / f"b4_2025_{slug}.npz", **cache_payload)

        if int(hmask.sum()) >= 5 and int(y_ev[hmask].sum()) > 0:
            for mname, parr in [("persistence_7d", p_per), *ens_preds.items()]:
                hm = compute_fold_metrics(y_ev[hmask], parr[hmask], d_ev[hmask], n_nodes=625, top_k=(10,))
                h30_rows.append({
                    "biome": rkey, "slug": slug, "n_days": int(hmask.sum()), "positives": int(y_ev[hmask].sum()),
                    "model": mname, "ap_ensemble": float(hm["ap"]), "hits_at_10": int(hm["hits_at_10"]),
                })
            df_hb = _bootstrap_8_contrasts(
                y_ev, d_ev, ens_preds, seed_preds, n_boot,
                {"biome": rkey, "slug": slug, "window": "oot_2025_high_ge30", "n_days": int(hmask.sum()), "positives": int(y_ev[hmask].sum())},
                stratum_mask=hmask,
            )
            h30_boot_dfs.append(df_hb)
            print(
                f"  [B4 OOT-2025 high_ge30 {slug}] days={int(hmask.sum())} pos={int(y_ev[hmask].sum())} "
                f"valid_boot_7d={int(df_hb['n_valid_boot_7d'].min())} valid_boot_14d={int(df_hb['n_valid_boot_14d'].min())}",
                flush=True,
            )

        # QA-harmonized 2025 target audit (pixel-level joint QA+unc, schema_version=2)
        qa25_cache = raw_dir / f"{slug}_qa_cache" / f"mcd64a1_qa_{slug}_2025.npz"
        burn25, unc25, qa25, st25 = fetch_mcd64a1_qa_uncertainty(dates_2025, reg, qa25_cache)
        qa_audit_rows.append({"biome": rkey, "slug": slug, "year": 2025, **st25})
        print(f"  [B4 2025 QA v2 {slug}] {st25}", flush=True)

        d25_idx_map = {d: i for i, d in enumerate(dates_2025)}
        ev_qa_pos = np.array([d25_idx_map[pd.Timestamp(d).normalize()] for d in d_ev], dtype=np.int64)
        for max_u in (1, 3):
            y25_flt, _ = filter_mcd64a1_qa_uncertainty(burn25, unc25, qa25, max_uncertainty_days=max_u)
            y_ev_q = y25_flt[ev_qa_pos]
            tag_q = f"qa_eval_only_unc_le{max_u}d"
            for mname, parr in [("persistence_7d", p_per), *ens_preds.items()]:
                qm = compute_fold_metrics(y_ev_q, parr, d_ev, n_nodes=625, top_k=(10,))
                qa_sum_rows.append({
                    "tag": tag_q, "biome": rkey, "slug": slug, "n_days": len(y_ev_q),
                    "positives": int(y_ev_q.sum()), "prevalence": float(y_ev_q.mean()),
                    "model": mname, "n_seeds": 1 if mname == "persistence_7d" else len(seeds_5),
                    "ap_ensemble": float(qm["ap"]), "roc_auc": float(qm["roc_auc"]),
                    "p_at_10": float(qm["precision_at_10"]), "hits_at_10": int(qm["hits_at_10"]),
                })
            if max_u == 3 and int(y_ev_q.sum()) > 0:
                df_qb = _bootstrap_8_contrasts(
                    y_ev_q, d_ev, ens_preds, seed_preds, n_boot,
                    {"tag": tag_q, "biome": rkey, "slug": slug},
                )
                qa_boot_dfs.append(df_qb)

        # Full end-to-end QA train+eval harmonization for R2 and R4 (2018-2024 QA <=3d train -> 2025 QA <=3d eval)
        if rkey in ("region2_corrientes", "region4_delta_parana"):
            dates_1824 = pd.date_range(f"{reg['start_year']}-01-01", "2024-12-31", freq="D")
            qa1824_cache = raw_dir / f"{slug}_qa_cache" / f"mcd64a1_qa_{slug}.npz"
            b_1824, u_1824, q_1824, _ = fetch_mcd64a1_qa_uncertainty(dates_1824, reg, qa1824_cache)
            y_1824_q3, _ = filter_mcd64a1_qa_uncertainty(b_1824, u_1824, q_1824, max_uncertainty_days=3)
            y_2025_q3, _ = filter_mcd64a1_qa_uncertainty(burn25, unc25, qa25, max_uncertainty_days=3)
            y_all_q3 = np.concatenate([y_1824_q3, y_2025_q3], axis=0)
            all_dates_ext = pd.date_range(f"{reg['start_year']}-01-01", "2025-12-31", freq="D")
            d_ext_map = {d: i for i, d in enumerate(all_dates_ext)}
            t_pos = np.array([d_ext_map[pd.Timestamp(d).normalize()] for d in base.target_dates], dtype=np.int64)
            base_q3 = _with_y(base, y_all_q3[t_pos])
            y_ev_q3 = base_q3.y[ev_days]

            p_per_q3 = predict_burn_persistence(base_q3.y, ev_days, window_days=7, decay=0.7)
            qm_p = compute_fold_metrics(y_ev_q3, p_per_q3, d_ev, n_nodes=625, top_k=(10,))
            qa_sum_rows.append({
                "tag": "qa_train_and_eval_unc_le3d", "biome": rkey, "slug": slug, "n_days": len(y_ev_q3),
                "positives": int(y_ev_q3.sum()), "prevalence": float(y_ev_q3.mean()),
                "model": "persistence_7d", "n_seeds": 1,
                "ap_ensemble": float(qm_p["ap"]), "roc_auc": float(qm_p["roc_auc"]),
                "p_at_10": float(qm_p["precision_at_10"]), "hits_at_10": int(qm_p["hits_at_10"]),
            })

            c35_q = _prepare_fold_gpu_cache(X_35, base_q3, tr_days, va_days, ev_days, n_35, cfg, device)
            c39_q = _prepare_fold_gpu_cache(X_39, base_q3, tr_days, va_days, ev_days, n_39, cfg, device)
            q_ens_p: dict[str, np.ndarray] = {}
            q_seed_p: dict[str, list[np.ndarray]] = {}
            for mname, kind, nf in specs_8:
                X_u = X_35 if nf == 35 else X_39
                c_u = c35_q if nf == 35 else c39_q
                sp_l = []
                for s in seeds_5:
                    if kind == "lgb":
                        pr, _ = run_lightgbm_fold(X_u, base_q3.y, tr_days, va_days, ev_days, lgb_hp, seed=s)
                    elif kind == "xgb":
                        pr, _ = run_xgboost_fold(X_u, base_q3.y, tr_days, va_days, ev_days, xgb_hp, seed=s)
                    elif kind == "cnn":
                        pr, _ = _train_neural_from_cache("cnn_3x3", s, c_u, base_gnn_hp, cnn_hp, device, batch_size=bs_cuda)
                    else:
                        pr, _ = _train_neural_from_cache("gatv2_full", s, c_u, base_gnn_hp, gat_hp, device, batch_size=bs_cuda)
                    sp_l.append(pr)
                p_ens = np.mean(np.stack(sp_l, axis=0), axis=0).astype(np.float32)
                q_ens_p[mname] = p_ens
                q_seed_p[mname] = sp_l
                qm = compute_fold_metrics(y_ev_q3, p_ens, d_ev, n_nodes=625, top_k=(10,))
                print(f"  [B4 OOT-2025 QA-TrEv {slug}] {mname:16s} AP={qm['ap']:.4f} Hits@10={int(qm['hits_at_10'])}", flush=True)
                qa_sum_rows.append({
                    "tag": "qa_train_and_eval_unc_le3d", "biome": rkey, "slug": slug, "n_days": len(y_ev_q3),
                    "positives": int(y_ev_q3.sum()), "prevalence": float(y_ev_q3.mean()),
                    "model": mname, "n_seeds": len(seeds_5),
                    "ap_ensemble": float(qm["ap"]), "roc_auc": float(qm["roc_auc"]),
                    "p_at_10": float(qm["precision_at_10"]), "hits_at_10": int(qm["hits_at_10"]),
                })
            del c35_q, c39_q
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            qa_boot_dfs.append(_bootstrap_8_contrasts(
                y_ev_q3, d_ev, q_ens_p, q_seed_p, n_boot,
                {"tag": "qa_train_and_eval_unc_le3d", "biome": rkey, "slug": slug},
            ))

        # Incremental checkpoints after each biome
        pd.DataFrame(sum_rows).to_csv(tables_dir / "bulletproof_b4_oot2025_summary.csv", index=False)
        pd.concat(boot_dfs, ignore_index=True).to_csv(tables_dir / "bulletproof_b4_oot2025_bootstrap.csv", index=False)
        if h30_rows:
            pd.DataFrame(h30_rows).to_csv(tables_dir / "bulletproof_b4_oot2025_high30.csv", index=False)
        if h30_boot_dfs:
            pd.concat(h30_boot_dfs, ignore_index=True).to_csv(tables_dir / "bulletproof_b4_oot2025_high30_bootstrap.csv", index=False)
        pd.DataFrame(qa_audit_rows).to_csv(tables_dir / "bulletproof_b4_oot2025_qa_audit.csv", index=False)
        pd.DataFrame(qa_sum_rows).to_csv(tables_dir / "bulletproof_b4_oot2025_qa_summary.csv", index=False)
        if qa_boot_dfs:
            pd.concat(qa_boot_dfs, ignore_index=True).to_csv(tables_dir / "bulletproof_b4_oot2025_qa_bootstrap.csv", index=False)

    # Final pass: append global cross-biome m=32 Holm-Bonferroni corrections!
    df_boot_all = _add_global_holm(pd.concat(boot_dfs, ignore_index=True))
    df_boot_all.to_csv(tables_dir / "bulletproof_b4_oot2025_bootstrap.csv", index=False)
    if h30_boot_dfs:
        df_h30_all = _add_global_holm(pd.concat(h30_boot_dfs, ignore_index=True))
        df_h30_all.to_csv(tables_dir / "bulletproof_b4_oot2025_high30_bootstrap.csv", index=False)
    if qa_boot_dfs:
        df_qa_all = _add_global_holm(pd.concat(qa_boot_dfs, ignore_index=True), group_cols=["tag"])
        df_qa_all.to_csv(tables_dir / "bulletproof_b4_oot2025_qa_bootstrap.csv", index=False)

    print("  [B4] Saved all OOT-2025 full-inference (m=8 & m=32 Holm), high_ge30 bootstrap, and QA-harmonized CSVs.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", default="all", help="Comma-separated: b1_qa,b1_viirs,b2_utc,b2_cut,b3,b4 or all")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    all_stages = ("b1_qa", "b1_viirs", "b2_utc", "b2_cut", "b3", "b4")
    selected = set(all_stages) if args.audits == "all" else {s.strip().lower() for s in args.audits.split(",")}
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running Q1 Bulletproofing Audits: {sorted(selected)} | device={device} | n_boot={args.n_boot}", flush=True)

    t0 = time.perf_counter()
    if "b1_qa" in selected:
        run_audit_b1_qa(cfg, device, tables_dir, args.n_boot)
    if "b1_viirs" in selected:
        run_audit_b1_viirs(cfg, device, tables_dir, args.n_boot)
    if "b2_utc" in selected:
        run_audit_b2_utc(cfg, device, tables_dir, args.n_boot)
    if "b2_cut" in selected:
        run_audit_b2_cut(cfg, device, tables_dir)
    if "b3" in selected:
        run_audit_b3_fixed(cfg, device, tables_dir)
    if "b4" in selected:
        run_audit_b4(cfg, device, tables_dir, args.n_boot)
    print(f"\nALL_REQUESTED_AUDITS_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
