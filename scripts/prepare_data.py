"""Download and verify the Region 1 pre-aligned data bundle from the GitHub Release configured in configs/experiment.yaml (v1.3.1)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.data import load_config, load_gnn_base, sha256_file  # noqa: E402


def download_release_bundle(url: str, dest: Path, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "wildfire-gnn-prepare-data/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    actual = sha256_file(dest).lower()
    if actual != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract the Region 1 release bundle even if arrays already exist.",
    )
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    rel = cfg["region1_release"]
    bundle_zip = ROOT / "data" / "raw" / "region1_data_bundle.zip"
    gnn_dir = ROOT / "data" / "raw" / "gnn_model"
    firms_out = ROOT / "data" / "processed" / "firms_features.npy"
    x_raw_path = gnn_dir / "X_raw.npy"

    if args.force or not (x_raw_path.is_file() and firms_out.is_file()):
        print(f"1/3 Downloading Region 1 release bundle from:\n    {rel['url']}")
        download_release_bundle(rel["url"], bundle_zip, rel["sha256"])
        print(f"    Verified SHA-256: {rel['sha256']}")

        print("2/3 Extracting Region 1 pre-aligned arrays into project data/ directory...")
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(ROOT)
    else:
        print("1/3 Region 1 arrays already present locally (use --force to re-download).")
        print("2/3 Skipping extraction.")

    print("3/3 Validating shapes, finiteness, and generating dataset_manifest.json...")
    base = load_gnn_base(gnn_dir, cfg)
    x_firms = np.load(firms_out, allow_pickle=False)

    expected_x = (3594, 625, 25)
    expected_f = (3594, 625, 10)
    if base.X_base.shape != expected_x:
        raise ValueError(f"Unexpected X_base shape: {base.X_base.shape} (expected {expected_x})")
    if x_firms.shape != expected_f:
        raise ValueError(f"Unexpected X_firms shape: {x_firms.shape} (expected {expected_f})")
    if not np.isfinite(base.X_base).all() or not np.isfinite(x_firms).all():
        raise ValueError("Non-finite values detected in X_base or X_firms.")

    manifest = {
        "source_release_url": rel["url"],
        "source_bundle_sha256": rel["sha256"],
        "n_days": int(base.X_base.shape[0]),
        "n_nodes": int(base.X_base.shape[1]),
        "n_edges": int(base.edge_index.shape[1]),
        "input_date_min": str(base.input_dates.min().date()),
        "input_date_max": str(base.input_dates.max().date()),
        "target_date_min": str(base.target_dates.min().date()),
        "target_date_max": str(base.target_dates.max().date()),
        "total_positives": int(base.y.sum()),
        "prevalence": float(base.y.mean()),
        "firms_features_sha256": sha256_file(firms_out),
    }
    manifest_out = ROOT / "data" / "processed" / "dataset_manifest.json"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== DATASET INTEGRITY SUMMARY ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
