"""Fast CPU recompute of B5 dual-SCL tables from cached s2_dual_*.npz and b5_viirs_wf_*.npz.

Falls back to training VIIRS-only WF models only if b5_viirs_wf_*.npz is missing.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_b5_sentinel2_dnbr import (  # noqa: E402
    _month_bounds,
    _rank_months_by_viirs,
    _train_or_load_viirs_only_wf_preds,
    evaluate_dual_scl_tables,
)
from run_q1_bulletproofing import BIOME_SLUGS, _fetch_firms_range  # noqa: E402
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

    agr_all: list[dict[str, Any]] = []
    mod_base_all: list[dict[str, Any]] = []
    mod_ref_all: list[dict[str, Any]] = []
    boot_base_all: list[pd.DataFrame] = []
    boot_ref_all: list[pd.DataFrame] = []

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        print(f"\n================ B5 REFINED v1.3.0 (CACHED DUAL-SCL): {slug} ================", flush=True)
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
        agr_r, mb_r, mr_r, bb_d, br_d = evaluate_dual_scl_tables(rkey, slug, selected_eps, ens_preds, d_pool, n_boot=10000)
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

    print(f"\nB5_REFINED_V13_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
