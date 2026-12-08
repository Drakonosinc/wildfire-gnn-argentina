"""Targeted Corrientes (Region 2) full_35 GATv2 edge-ablation runner for Q1/Q2 completeness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_q2_hardening import train_and_eval_gnn_general  # noqa: E402
from run_tabular_benchmarks import _run_one_split  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.metrics import (  # noqa: E402
    compute_fold_metrics,
    paired_block_bootstrap,
)
from wildfire_gnn.region2_ingest import build_corrientes_dataset  # noqa: E402


ABLATION_DISPLAY = {
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_nowind:full_35": "GATv2 No-Wind (Full 35)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Corrientes full_35 edge ablation on device={device}", flush=True)

    base2, X_firms2, _ = build_corrientes_dataset(cfg, raw_dir, proc_dir)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    hp = cfg["hyperparameters"]
    ev_cfg = cfg["evaluation"]
    seeds = [42, 123, 2024]
    years = [2022, 2023, 2024]
    n_nodes = 625

    wf_splits2 = {y: get_walkforward_splits(base2.target_dates, y, int(ev_cfg["inner_val_days"]), "2026-01-01") for y in years}
    y_pool2 = np.concatenate([base2.y[wf_splits2[y].eval_days] for y in years], axis=0)
    d_pool2 = pd.DatetimeIndex(np.concatenate([base2.target_dates[wf_splits2[y].eval_days].to_numpy() for y in years]))
    X2_35, n35 = select_regime_features(base2.X_base, X_firms2, "full_35", cfg)

    specs = [
        ("heuristic_firms", "heuristic"),
        ("gatv2_noedge_attr:full_35", "gatv2_noedge_attr"),
        ("gatv2_nowind:full_35", "gatv2_nowind"),
        ("gatv2_full:full_35", "gatv2_full"),
    ]

    preds: dict[str, np.ndarray] = {}
    rows = []
    for mname, kind in specs:
        m_seeds = [42] if kind == "heuristic" else seeds
        sp_list, s_aps = [], []
        for s in m_seeds:
            fp = []
            for y in years:
                sp = wf_splits2[y]
                if kind == "heuristic":
                    pr, _ = _run_one_split(kind, X2_35, X_firms2, n35, firms_names, unscaled_cols, base2.y, sp, hp, s)
                else:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X2_35, base2, sp.train_days, sp.val_days, X2_35, base2, sp.eval_days, n35, cfg, device
                    )
                fp.append(pr)
                print(f"      [Corrientes EdgeAbl] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            s_ap = float(compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))["ap"])
            s_aps.append(s_ap)
            print(f"    [Corrientes EdgeAbl] {mname} seed={s} AP={s_ap:.5f}", flush=True)

        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        preds[mname] = p_ens
        em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
        boot_ci = paired_block_bootstrap(y_pool2, p_ens, preds["heuristic_firms"], d_pool2, k=10, n_boot=1000, block_days=7, seed=42)
        rows.append(
            {
                "model": mname,
                "display_name": ABLATION_DISPLAY[mname],
                "regime": "full_35",
                "n_features": len(n35),
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": boot_ci["ap_a_ci_low"],
                "ap_ci95_high": boot_ci["ap_a_ci_high"],
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
            }
        )
        print(f"  Corrientes EdgeAbl {mname:26s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)

    pd.DataFrame(rows).to_csv(tables_dir / "corrientes_edge_ablation_full35.csv", index=False)

    boot_pairs = [
        ("gatv2_full:full_35", "gatv2_nowind:full_35"),
        ("gatv2_full:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_nowind:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_nowind:full_35", "heuristic_firms"),
        ("gatv2_noedge_attr:full_35", "heuristic_firms"),
    ]
    b_rows = []
    for ma, mb in boot_pairs:
        res = paired_block_bootstrap(y_pool2, preds[ma], preds[mb], d_pool2, k=10, n_boot=1000, block_days=7, seed=42)
        res["model_a"] = ma
        res["model_b"] = mb
        b_rows.append(res)
    pd.DataFrame(b_rows).to_csv(tables_dir / "corrientes_edge_ablation_bootstrap.csv", index=False)
    print("\n=== CORRIENTES FULL_35 EDGE ABLATION COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
