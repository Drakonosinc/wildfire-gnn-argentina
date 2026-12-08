"""Download Drive data bundles, build aligned FIRMS tensor, and verify dataset integrity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.data import (  # noqa: E402
    build_firms_features,
    download_drive_file,
    extract_zip_if_needed,
    load_config,
    load_gnn_base,
    sha256_file,
)


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    drive_ids = cfg["drive_ids"]

    print("1/4 Downloading gnn_model bundle...")
    gnn_zip = download_drive_file(drive_ids["gnn_model"], raw_dir / "gnn_model_bundle.zip")
    gnn_dir = extract_zip_if_needed(gnn_zip, raw_dir / "gnn_model")

    print("2/4 Downloading MODIS and VIIRS FIRMS historical files...")
    modis_file = download_drive_file(drive_ids["modis_firms"], raw_dir / "firms_modis_raw.dat")
    viirs_file = download_drive_file(drive_ids["viirs_firms"], raw_dir / "firms_viirs_raw.dat")

    print("3/4 Downloading reference Walk-Forward & QA bundles...")
    lgbm_ref_zip = download_drive_file(drive_ids["lgbm_wf_ref_826"], raw_dir / "lgbm_wf_ref_826.zip")
    lgbm_ref_dir = extract_zip_if_needed(lgbm_ref_zip, raw_dir / "lgbm_wf_ref_826")
    gatv2_ref_zip = download_drive_file(drive_ids["gatv2_wf_ref_826c"], raw_dir / "gatv2_wf_ref_826c.zip")
    extract_zip_if_needed(gatv2_ref_zip, raw_dir / "gatv2_wf_ref_826c")
    qa_zip = download_drive_file(drive_ids["mcd64a1_qa_827"], raw_dir / "mcd64a1_qa_827.zip")
    extract_zip_if_needed(qa_zip, raw_dir / "mcd64a1_qa_827")

    print("4/4 Loading base tensors & building aligned (D, N, 10) FIRMS feature tensor...")
    base = load_gnn_base(gnn_dir, cfg)
    X_firms, firms_stats = build_firms_features(modis_file, viirs_file, base.input_dates, cfg)

    if X_firms.shape != (base.X_base.shape[0], base.X_base.shape[1], 10):
        raise ValueError(f"Unexpected X_firms shape: {X_firms.shape}")
    if not np.isfinite(base.X_base).all() or not np.isfinite(X_firms).all():
        raise ValueError("Non-finite values detected in X_base or X_firms.")

    firms_out = proc_dir / "firms_features.npy"
    np.save(firms_out, X_firms, allow_pickle=False)

    manifest = {
        "n_days": int(base.X_base.shape[0]),
        "n_nodes": int(base.X_base.shape[1]),
        "n_edges": int(base.edge_index.shape[1]),
        "input_date_min": str(base.input_dates.min().date()),
        "input_date_max": str(base.input_dates.max().date()),
        "target_date_min": str(base.target_dates.min().date()),
        "target_date_max": str(base.target_dates.max().date()),
        "total_positives": int(base.y.sum()),
        "prevalence": float(base.y.mean()),
        "firms_stats": firms_stats,
        "firms_features_sha256": sha256_file(firms_out),
    }
    manifest_out = proc_dir / "dataset_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== DATASET INTEGRITY SUMMARY ===")
    print(json.dumps(manifest, indent=2))

    # Print reference LightGBM Walk-Forward summary if present
    summary_candidates = list(lgbm_ref_dir.rglob("*summary*.csv"))
    if summary_candidates:
        ref_df = pd.read_csv(summary_candidates[0])
        print("\n=== NOTEBOOK REFERENCE (8.26 LightGBM Summary) ===")
        print(ref_df.to_string(index=False))


if __name__ == "__main__":
    main()
