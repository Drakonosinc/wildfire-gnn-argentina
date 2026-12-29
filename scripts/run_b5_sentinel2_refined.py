"""Refined B5 evaluation on cached Sentinel-2 L2A dNBR mosaics (0% MODIS inputs or labels).

Evaluates strictly VIIRS-only (zero-MODIS) 5-seed WF 2022-2024 models against
physically meaningful moderate-high burn severity thresholds (Key & Benson, 2006)
from the cached sub-cell dNBR mosaics (zero STAC re-downloads):
  - dnbr_p95 >= 0.35 (balanced ~51% prevalence in R2; F1=0.712 vs MCD64A1)
  - dnbr_p95 >= 0.40 (balanced ~44% prevalence in R2; F1=0.699 vs MCD64A1)
  - dnbr_p95 >= 0.40 in R4 winter marsh episode 2022-08 (where dNBR separates MCD, AUC=0.749)
  - continuous Spearman rho between cumulative VIIRS-only risk and cell dNBR_p95
  - episode-level MCD64A1 agreement baseline (same 3 episodes)
"""

from __future__ import annotations

import glob
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_b5_sentinel2_dnbr import (  # noqa: E402
    _month_bounds,
    _paired_cell_bootstrap,
    _train_viirs_only_wf_preds,
)
from run_q1_bulletproofing import BIOME_SLUGS, CONTRASTS_8  # noqa: E402
from run_reviewer_hardening import holm_bonferroni  # noqa: E402
from wildfire_gnn.data import load_config  # noqa: E402
from wildfire_gnn.region2_ingest import build_open_region_dataset  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    cache_dir = raw_dir / "sentinel2_b5_cache"

    mod_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        print(f"\n================ B5 REFINED (CACHED S2): {slug} ================", flush=True)
        base, _, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        ep_files = sorted(glob.glob(str(cache_dir / f"s2_{slug}_*.npz")))
        assert ep_files, f"No cached Sentinel-2 npz found for {slug}"

        selected_eps = []
        wf_mask = (base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates <= pd.Timestamp("2024-12-31"))
        wf_dates = base.target_dates[wf_mask]
        wf_y = base.y[wf_mask]
        for ef in ep_files:
            ym = Path(ef).stem.replace(f"s2_{slug}_", "")
            z = np.load(ef, allow_pickle=False)
            s2_d = {k: z[k] for k in z.files}
            m_start, m_end = _month_bounds(ym)
            mcd_ep = (wf_y[(wf_dates >= m_start) & (wf_dates <= m_end)].sum(axis=0) > 0).astype(np.uint8)
            selected_eps.append((ym, s2_d, mcd_ep))
        print(f"  Episodes: {[e[0] for e in selected_eps]}", flush=True)

        ens_preds, d_pool = _train_viirs_only_wf_preds(cfg, rkey, slug, base, device, tables_dir, raw_dir)

        # Build pooled arrays + per-episode subsets
        subsets: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = []

        def _pack(sub_name: str, eps: list[tuple[str, dict[str, np.ndarray], np.ndarray]]) -> None:
            pv = np.concatenate([e[1]["s2_valid"] for e in eps]).astype(bool)
            pmcd = np.concatenate([e[2] for e in eps])[pv].astype(np.uint8)
            pp95 = np.concatenate([e[1]["dnbr_p95"] for e in eps])[pv].astype(np.float64)
            ep_p: dict[str, np.ndarray] = {}
            for mname, parr in ens_preds.items():
                plist = []
                for ym, _, _ in eps:
                    ms, me = _month_bounds(ym)
                    em = (d_pool >= ms) & (d_pool <= me)
                    pc = np.clip(parr[em].astype(np.float64), 0.0, 1.0)
                    plist.append((1.0 - np.prod(1.0 - pc, axis=0)).astype(np.float32))
                ep_p[mname] = np.concatenate(plist)[pv]
            subsets.append((sub_name, pmcd, pp95, pv, ep_p))

        _pack("POOLED_3EP", selected_eps)
        if slug == "delta_parana":
            for ep in selected_eps:
                if ep[0] == "2022-08":
                    _pack("EP_2022_08", [ep])

        for sub_name, pmcd, pp95, _, ep_p in subsets:
            t_map = {
                "s2_p95_ge_035": (pp95 >= 0.35).astype(np.uint8),
                "s2_p95_ge_040": (pp95 >= 0.40).astype(np.uint8),
                "mcd_ep": pmcd,
            }
            for mname, pvec in ep_p.items():
                rho, rho_p = spearmanr(pvec, pp95)
                row: dict[str, Any] = {
                    "biome": rkey, "slug": slug, "subset": sub_name,
                    "n_valid_cells": len(pp95), "model": mname,
                    "spearman_dnbr_p95": float(rho), "spearman_p": float(rho_p),
                }
                for tname, yvec in t_map.items():
                    row[f"pos_{tname}"] = int(yvec.sum())
                    row[f"ap_{tname}"] = float(average_precision_score(yvec, pvec)) if yvec.sum() > 0 else np.nan
                    row[f"roc_{tname}"] = float(roc_auc_score(yvec, pvec)) if (0 < yvec.sum() < len(yvec)) else np.nan
                mod_rows.append(row)
                print(
                    f"  [{slug} | {sub_name}] {mname:16s} rho={rho:.3f} | "
                    f"p95>=0.35: AP={row['ap_s2_p95_ge_035']:.4f} ROC={row['roc_s2_p95_ge_035']:.4f} | "
                    f"p95>=0.40: AP={row['ap_s2_p95_ge_040']:.4f} ROC={row['roc_s2_p95_ge_040']:.4f} | "
                    f"MCD: AP={row['ap_mcd_ep']:.4f}",
                    flush=True,
                )

            # Paired cell-level bootstrap (B=10,000, m=8 Holm per subset x target)
            for tname in ("s2_p95_ge_035", "s2_p95_ge_040"):
                yvec = t_map[tname]
                if yvec.sum() == 0 or yvec.sum() == len(yvec):
                    continue
                b_list = []
                for ma, mb in CONTRASTS_8:
                    bt = _paired_cell_bootstrap(yvec, ep_p[ma], ep_p[mb], n_boot=10000, seed=42)
                    b_list.append({
                        "biome": rkey, "slug": slug, "subset": sub_name, "target": tname,
                        "model_a": ma, "model_b": mb, **bt,
                    })
                dfb = pd.DataFrame(b_list)
                dfb["p_holm_ap"] = holm_bonferroni(dfb["p_ap"].to_numpy())
                boot_rows.append(dfb)

        pd.DataFrame(mod_rows).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_models.csv", index=False)
        pd.concat(boot_rows, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_bootstrap.csv", index=False)

    print(f"\nB5_REFINED_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
