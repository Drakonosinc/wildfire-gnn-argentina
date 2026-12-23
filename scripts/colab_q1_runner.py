"""Colab T4 orchestrator for Q1 multi-biome benchmark suite with live file logging."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


LIVE_LOG = Path("/content/q1_live.log")


def _log(msg: str) -> None:
    print(msg, flush=True)
    with LIVE_LOG.open("a", encoding="utf-8") as lf:
        lf.write(msg + "\n")
        lf.flush()


def run(cmd: list[str], cwd: Path | None = None) -> None:
    _log(f"\n>>> RUN: {' '.join(cmd)}")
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
    with LIVE_LOG.open("a", encoding="utf-8") as lf:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", required=True, help="One or more region keys from configs/experiment.yaml")
    parser.add_argument("--thinning-regions", nargs="*", default=[], help="Region keys to run 5-draw thinning controls on")
    parser.add_argument("--resume", action="store_true", help="Pass --resume to run_biome_q1_suite.py and preserve results/preds and tuning logs")
    parser.add_argument("--out-zip", default="/content/q1_results_bundle.zip")
    args = parser.parse_args()

    LIVE_LOG.write_text("", encoding="utf-8")
    work_dir = Path("/content/paper_gnn")
    zip_in = Path("/content/paper_gnn_q1_code.zip")
    zip_out = Path(args.out_zip)

    run(["nvidia-smi"])
    # Preserve cached open-API downloads (and optional prediction/table caches) across runs in the same VM.
    saved_data = None
    saved_preds = None
    saved_tables = None
    if (work_dir / "data").exists():
        saved_data = Path("/content/_saved_data")
        if saved_data.exists():
            shutil.rmtree(saved_data)
        shutil.move(str(work_dir / "data"), str(saved_data))
    if (work_dir / "results" / "preds").exists():
        saved_preds = Path("/content/_saved_preds")
        if saved_preds.exists():
            shutil.rmtree(saved_preds)
        shutil.move(str(work_dir / "results" / "preds"), str(saved_preds))
    if args.resume and (work_dir / "results" / "tables").exists():
        saved_tables = Path("/content/_saved_tables")
        if saved_tables.exists():
            shutil.rmtree(saved_tables)
        shutil.move(str(work_dir / "results" / "tables"), str(saved_tables))
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_in, "r") as zf:
        zf.extractall(work_dir)
    if saved_data is not None:
        shutil.move(str(saved_data), str(work_dir / "data"))
    if saved_preds is not None:
        (work_dir / "results").mkdir(parents=True, exist_ok=True)
        shutil.move(str(saved_preds), str(work_dir / "results" / "preds"))
    if saved_tables is not None:
        (work_dir / "results").mkdir(parents=True, exist_ok=True)
        shutil.move(str(saved_tables), str(work_dir / "results" / "tables"))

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
        if args.resume:
            cmd.append("--resume")
        run(cmd, cwd=work_dir)

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        tables_p = work_dir / "results" / "tables"
        if tables_p.exists():
            for f in sorted(tables_p.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(work_dir))

    _log(f"\nPackaged Q1 results to {zip_out} ({zip_out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
