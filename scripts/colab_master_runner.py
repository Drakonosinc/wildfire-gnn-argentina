"""Master Colab T4 GPU orchestrator executed inside Google Colab via `colab exec`."""

import os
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
    zip_in = Path("/content/paper_gnn_code.zip")
    zip_out = Path("/content/paper_gnn_results.zip")

    run(["nvidia-smi"])

    if work_dir.exists():
        import shutil
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_in, "r") as zf:
        zf.extractall(work_dir)
    print(f"Extracted {zip_in} -> {work_dir}", flush=True)

    # Ensure required ML/GNN dependencies in Colab runtime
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
        ]
    )

    run([sys.executable, "-u", "scripts/prepare_data.py"], cwd=work_dir)
    run([sys.executable, "-u", "scripts/run_tabular_benchmarks.py"], cwd=work_dir)
    run([sys.executable, "-u", "scripts/run_gnn_colab.py"], cwd=work_dir)
    run([sys.executable, "-u", "scripts/analyze_and_plot.py"], cwd=work_dir)

    # Package compact tables, figures, and dataset manifest (skip heavy .npy/.npz)
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("results/tables", "results/figures"):
            p = work_dir / sub
            if p.exists():
                for f in p.rglob("*"):
                    if f.is_file():
                        zf.write(f, f.relative_to(work_dir))
        manifest = work_dir / "data" / "processed" / "dataset_manifest.json"
        if manifest.is_file():
            zf.write(manifest, manifest.relative_to(work_dir))

    print(f"\nPackaged compact results to {zip_out} ({zip_out.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
