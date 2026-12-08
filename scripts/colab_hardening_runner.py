"""Colab T4 orchestrator for the Q2 hardening suite (UTC cutoffs, spatial CV, Corrientes)."""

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
    work_dir = Path("/content/paper_gnn")
    zip_in = Path("/content/paper_gnn_hardening_code.zip")
    zip_out = Path("/content/paper_gnn_hardening_results.zip")

    run(["nvidia-smi"])
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_in, "r") as zf:
        zf.extractall(work_dir)
    print(f"Extracted {zip_in} -> {work_dir}", flush=True)

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch_geometric",
            "gdown",
            "lightgbm",
            "xgboost",
            "pyyaml",
            "pystac-client",
            "planetary-computer",
            "rasterio",
        ]
    )

    run([sys.executable, "-u", "scripts/prepare_data.py"], cwd=work_dir)
    run([sys.executable, "-u", "scripts/run_q2_hardening.py"], cwd=work_dir)

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("results/tables", "results/figures"):
            p = work_dir / sub
            if p.exists():
                for f in p.rglob("*"):
                    if f.is_file():
                        zf.write(f, f.relative_to(work_dir))
        manifest2 = work_dir / "data" / "processed" / "corrientes_dataset_manifest.json"
        if manifest2.is_file():
            zf.write(manifest2, "results/tables/corrientes_dataset_manifest.json")

    print(f"\nPackaged hardening results to {zip_out} ({zip_out.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
