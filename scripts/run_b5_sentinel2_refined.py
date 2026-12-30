"""Fast CPU recompute of B5 dual-SCL tables and aggregation sensitivity from caches.

Supports:
  - Default mode: loads cached s2_dual_*.npz and b5_viirs_wf_*.npz (training only if missing).
  - ``--agg-sensitivity-only``: pure CPU comparison of ``cum_prod`` (1 - prod_t(1 - p_t))
    vs. ``max_daily`` (max_t p_t) across SCL {4,5} and {4,5,7} using 5x5 spatial macro-block
    cluster bootstrap (B=10,000, m=8 Holm). Zero gdown/STAC/GPU dependencies.
"""

from __future__ import annotations

import argparse
import calendar
import glob
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.metrics import paired_spatial_block_bootstrap  # noqa: E402

BLOCK_IDS_625 = (
    ((np.arange(625) // 25) // 5) * 5 + ((np.arange(625) % 25) // 5)
).astype(np.int64)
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


def _holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, (m - r) * p[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def _month_bounds(ym: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    year, month = int(ym[:4]), int(ym[5:7])
    return pd.Timestamp(year, month, 1), pd.Timestamp(year, month, calendar.monthrange(year, month)[1])


def compute_agg_sensitivity_from_caches(
    s2_cache_dir: Path,
    preds_cache_dir: Path,
    tables_dir: Path,
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare cum_prod (1 - prod_t(1-p_t)) vs. max_daily (max_t p_t) across dual-SCL caches."""
    configs = [
        ("region2_corrientes", "corrientes", ["2022-02", "2022-01", "2023-02"], [("POOLED_3EP", ["2022-02", "2022-01", "2023-02"])]),
        (
            "region4_delta_parana",
            "delta_parana",
            ["2022-08", "2022-09", "2023-01"],
            [
                ("POOLED_3EP", ["2022-08", "2022-09", "2023-01"]),
                ("EP_2022_08", ["2022-08"]),
                ("EP_2023_01", ["2023-01"]),
            ],
        ),
    ]
    mod_rows: list[dict[str, Any]] = []
    boot_dfs: list[pd.DataFrame] = []

    for rkey, slug, all_eps, subsets in configs:
        pz = np.load(preds_cache_dir / f"b5_viirs_wf_{slug}.npz", allow_pickle=False)
        d_pool = pd.DatetimeIndex(pz["d_pool_ns"])
        models = [k for k in pz.files if k != "d_pool_ns"]
        s2_map = {
            ym: np.load(s2_cache_dir / f"s2_dual_{slug}_{ym}.npz", allow_pickle=False)
            for ym in all_eps
        }
        for scl_mode in ("scl45", "scl457"):
            for sub_name, eps_sub in subsets:
                pv = np.concatenate([s2_map[ym][f"{scl_mode}_s2_valid"] for ym in eps_sub]).astype(bool)
                pblk = np.tile(BLOCK_IDS_625, len(eps_sub))[pv]
                pp95 = np.concatenate([s2_map[ym][f"{scl_mode}_dnbr_p95"] for ym in eps_sub])[pv].astype(np.float64)
                t_map = {
                    "s2_p95_ge_035": (pp95 >= 0.35).astype(np.uint8),
                    "s2_p95_ge_040": (pp95 >= 0.40).astype(np.uint8),
                }
                for agg_mode in ("cum_prod", "max_daily"):
                    ep_p: dict[str, np.ndarray] = {}
                    for mname in models:
                        arr = pz[mname]
                        plist = []
                        for ym in eps_sub:
                            ms, me = _month_bounds(ym)
                            em = (d_pool >= ms) & (d_pool <= me)
                            pc = np.clip(arr[em].astype(np.float64), 0.0, 1.0)
                            val = (1.0 - np.prod(1.0 - pc, axis=0)) if agg_mode == "cum_prod" else pc.max(axis=0)
                            plist.append(val.astype(np.float32))
                        ep_p[mname] = np.concatenate(plist)[pv]

                    for mname, pvec in ep_p.items():
                        rho, rho_p = spearmanr(pvec, pp95)
                        row: dict[str, Any] = {
                            "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                            "subset": sub_name, "agg_mode": agg_mode,
                            "n_valid_cells": int(len(pp95)), "model": mname,
                            "spearman_dnbr_p95": float(rho), "spearman_p": float(rho_p),
                        }
                        for tname, yvec in t_map.items():
                            row[f"pos_{tname}"] = int(yvec.sum())
                            row[f"ap_{tname}"] = float(average_precision_score(yvec, pvec)) if yvec.sum() > 0 else np.nan
                            row[f"roc_{tname}"] = float(roc_auc_score(yvec, pvec)) if (0 < yvec.sum() < len(yvec)) else np.nan
                        mod_rows.append(row)

                    for tname, yvec in t_map.items():
                        if yvec.sum() == 0 or yvec.sum() == len(yvec):
                            continue
                        bl = []
                        for ma, mb in CONTRASTS_8:
                            bt = paired_spatial_block_bootstrap(yvec, ep_p[ma], ep_p[mb], pblk, n_boot=n_boot, seed=42)
                            bl.append({
                                "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                                "subset": sub_name, "agg_mode": agg_mode,
                                "bootstrap_unit": "spatial_block_5x5",
                                "target": tname, "model_a": ma, "model_b": mb, **bt,
                            })
                        dfb = pd.DataFrame(bl)
                        dfb["p_holm_ap"] = _holm(dfb["p_ap"].to_numpy())
                        boot_dfs.append(dfb)

    df_m = pd.DataFrame(mod_rows)
    df_b = pd.concat(boot_dfs, ignore_index=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(tables_dir / "bulletproof_b5_sentinel2_agg_sensitivity_models.csv", index=False)
    df_b.to_csv(tables_dir / "bulletproof_b5_sentinel2_agg_sensitivity_bootstrap.csv", index=False)
    return df_m, df_b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agg-sensitivity-only", action="store_true")
    parser.add_argument("--s2-cache-dir", type=Path, default=ROOT / "data" / "raw" / "sentinel2_b5_cache")
    parser.add_argument("--preds-cache-dir", type=Path, default=ROOT / "data" / "raw" / "b5_preds_cache")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tables_dir = ROOT / "results" / "tables"

    if args.agg_sensitivity_only:
        df_m, df_b = compute_agg_sensitivity_from_caches(args.s2_cache_dir, args.preds_cache_dir, tables_dir, n_boot=args.n_boot)
        print(f"Saved agg sensitivity tables: models={len(df_m)} rows, bootstrap={len(df_b)} rows ({time.perf_counter()-t0:.1f}s)")
        return

    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_b5_sentinel2_dnbr import (  # noqa: E402
        _rank_months_by_viirs,
        _train_or_load_viirs_only_wf_preds,
        evaluate_dual_scl_tables,
    )
    from run_q1_bulletproofing import BIOME_SLUGS, _fetch_firms_range  # noqa: E402
    from wildfire_gnn.data import load_config  # noqa: E402
    from wildfire_gnn.region2_ingest import build_open_region_dataset  # noqa: E402

    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    cache_dir = args.s2_cache_dir

    agr_all: list[dict[str, Any]] = []
    mod_base_all: list[dict[str, Any]] = []
    mod_ref_all: list[dict[str, Any]] = []
    boot_base_all: list[pd.DataFrame] = []
    boot_ref_all: list[pd.DataFrame] = []

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        print(f"\n================ B5 REFINED v1.3.1 (CACHED DUAL-SCL): {slug} ================", flush=True)
        base, _, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        _, v_df = _fetch_firms_range(list(range(2018, 2025)), raw_dir, reg, include_modis=False)
        viirs_monthly = _rank_months_by_viirs(v_df, "2022-01", "2024-12")

        ep_files = sorted(glob.glob(str(cache_dir / f"s2_dual_{slug}_*.npz")))
        assert ep_files, f"No cached dual-SCL Sentinel-2 npz found for {slug}"

        wf_mask = (base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates <= pd.Timestamp("2024-12-31"))
        wf_dates = base.target_dates[wf_mask]
        wf_y = base.y[wf_mask]

        selected_eps = []
        for ef in ep_files:
            ym = Path(ef).stem.replace(f"s2_dual_{slug}_", "")
            z = np.load(ef, allow_pickle=False)
            s2_d = {k: z[k] for k in z.files}
            if int(s2_d["scl45_s2_valid"].sum()) < int(0.50 * 625):
                continue
            m_start, m_end = _month_bounds(ym)
            mcd_ep = (wf_y[(wf_dates >= m_start) & (wf_dates <= m_end)].sum(axis=0) > 0).astype(np.uint8)
            v_cnt = int(viirs_monthly.get(ym, 0))
            selected_eps.append((ym, s2_d, mcd_ep, v_cnt))
        selected_eps.sort(key=lambda e: e[3], reverse=True)
        selected_eps = selected_eps[:3]
        print(f"  Episodes: {[(e[0], e[3]) for e in selected_eps]}", flush=True)

        ens_preds, d_pool = _train_or_load_viirs_only_wf_preds(cfg, rkey, slug, base, device, tables_dir, raw_dir, v_df=v_df)
        agr_r, mb_r, mr_r, bb_d, br_d = evaluate_dual_scl_tables(rkey, slug, selected_eps, ens_preds, d_pool, n_boot=args.n_boot)
        agr_all.extend(agr_r)
        mod_base_all.extend(mb_r)
        mod_ref_all.extend(mr_r)
        boot_base_all.extend(bb_d)
        boot_ref_all.extend(br_d)

    pd.DataFrame(agr_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_agreement.csv", index=False)
    pd.DataFrame(mod_base_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_models.csv", index=False)
    if boot_base_all:
        pd.concat(boot_base_all, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_bootstrap.csv", index=False)
    pd.DataFrame(mod_ref_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_models.csv", index=False)
    if boot_ref_all:
        pd.concat(boot_ref_all, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_bootstrap.csv", index=False)

    print(f"\nB5_REFINED_V131_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
