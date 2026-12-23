"""Colab T4 runner for Region 1 Q1 add-ons (no gdown; uses uploaded local compact bundle)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


LIVE_LOG = Path("/content/r1_addons_live.log")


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
    LIVE_LOG.write_text("", encoding="utf-8")
    work_dir = Path("/content/paper_gnn")
    code_zip = Path("/content/paper_gnn_q1_code.zip")
    data_zip = Path("/content/region1_data_bundle.zip")
    out_zip = Path("/content/region1_q1_addons_results.zip")

    run(["nvidia-smi"])
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    _log(f"Extracting {code_zip} -> {work_dir}")
    with zipfile.ZipFile(code_zip, "r") as zf:
        zf.extractall(work_dir)

    _log(f"Extracting {data_zip} -> {work_dir}")
    with zipfile.ZipFile(data_zip, "r") as zf:
        zf.extractall(work_dir)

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
            "scipy",
        ]
    )

    try:
        run([sys.executable, "-u", "scripts/run_region1_q1_addons.py"], cwd=work_dir)
    finally:
        tables_dir = work_dir / "results" / "tables"
        csvs = sorted(tables_dir.glob("region1_q1_*.csv")) if tables_dir.exists() else []
        if csvs:
            with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for f in csvs:
                    zf.write(f, f.name)
            _log(f"\nPackaged {len(csvs)} Region 1 Q1 CSVs to {out_zip} ({out_zip.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
