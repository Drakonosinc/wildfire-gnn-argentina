"""Colab T4 orchestrator for Q1 multi-biome benchmark suite."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", required=True, help="One or more region keys from configs/experiment.yaml")
    parser.add_argument("--thinning-regions", nargs="*", default=[], help="Region keys to run 5-draw thinning controls on")
    parser.add_argument("--out-zip", default="/content/q1_results_bundle.zip")
    args = parser.parse_args()

    work_dir = Path("/content/paper_gnn")
    zip_in = Path("/content/paper_gnn_q1_code.zip")
    zip_out = Path(args.out_zip)

    run(["nvidia-smi"])
    # Preserve cached open-API downloads across consecutive multi-biome runs in the same VM.
    saved_data = None
    if (work_dir / "data").exists():
        saved_data = Path("/content/_saved_data")
        if saved_data.exists():
            shutil.rmtree(saved_data)
        shutil.move(str(work_dir / "data"), str(saved_data))
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_in, "r") as zf:
        zf.extractall(work_dir)
    if saved_data is not None:
        shutil.move(str(saved_data), str(work_dir / "data"))

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch_geometric",
            "lightgbm",
            "xgboost",
            "pyyaml",
            "pystac-client",
            "planetary-computer",
            "rasterio",
            "scipy",
        ]
    )

    thin_set = set(args.thinning_regions)
    for rkey in args.regions:
        cmd = [sys.executable, "-u", "scripts/run_biome_q1_suite.py", "--region", rkey]
        if rkey in thin_set:
            cmd.append("--run-thinning")
        run(cmd, cwd=work_dir)

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        tables_p = work_dir / "results" / "tables"
        if tables_p.exists():
            for f in sorted(tables_p.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(work_dir))

    print(f"\nPackaged Q1 results to {zip_out} ({zip_out.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
