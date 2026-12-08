"""Q2 hardening experiments: clean fig5, UTC cutoffs, 4-quadrant spatial CV, and Corrientes multi-biome."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_gnn_colab import (  # noqa: E402
    _slice_edge_attr,
    build_batched_edge_index,
    set_seed,
)
from run_tabular_benchmarks import _run_one_split  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    FoldSplits,
    WildfireBaseData,
    _read_firms_table,
    build_firms_features_from_frames,
    fit_edge_scaler,
    fit_feature_scaler,
    get_walkforward_splits,
    load_config,
    load_gnn_base,
    select_regime_features,
)
from wildfire_gnn.metrics import (  # noqa: E402
    apply_platt_scaler,
    compute_fold_metrics,
    expected_calibration_error,
    fit_platt_scaler,
    paired_block_bootstrap,
    sigmoid_np,
)
from wildfire_gnn.models_gnn import build_neural_model  # noqa: E402
from wildfire_gnn.region2_ingest import build_corrientes_dataset  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


DISPLAY_NAMES = {
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "logreg_full_35": "Logistic Regression (Full 35)",
    "lightgbm_base_25": "LightGBM (Base 25)",
    "lightgbm_local_32": "LightGBM (Local 32)",
    "lightgbm_full_35": "LightGBM (Full 35)",
    "xgboost_local_32": "XGBoost (Local 32)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "mlp:local_32": "MLP (Local 32)",
    "mlp:full_35": "MLP (Full 35)",
    "gcn:local_32": "GCN (Local 32)",
    "graphsage:local_32": "GraphSAGE (Local 32)",
    "graphsage:full_35": "GraphSAGE (Full 35)",
    "gatv2_nowind:local_32": "GATv2 No-Wind (Local 32)",
    "gatv2_nowind:full_35": "GATv2 No-Wind (Full 35)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_full:local_32": "GATv2 Full (Local 32)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _scale_graph_split(
    X: np.ndarray,
    base: WildfireBaseData,
    days: np.ndarray,
    scale_idx: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    edge_mean: np.ndarray,
    edge_std: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = X[days].copy()
    xs[:, :, scale_idx] = (xs[:, :, scale_idx] - x_mean) / x_std
    w = base.wind_uv[days]
    proj = (
        w[:, base.edge_src_point, 0] * base.dir_east[None, :]
        + w[:, base.edge_src_point, 1] * base.dir_north[None, :]
    )
    stat_dist = np.broadcast_to(base.edge_static[None, :, 0], proj.shape)
    stat_elev = np.broadcast_to(base.edge_static[None, :, 1], proj.shape)
    ea_full = np.stack([stat_dist, proj, stat_elev], axis=-1).astype(np.float32)
    ea_full = (ea_full - edge_mean) / edge_std
    return (
        torch.from_numpy(np.ascontiguousarray(xs, dtype=np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(ea_full, dtype=np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(base.y[days], dtype=np.float32)).to(device),
    )


def _predict_logits_dyn(
    model: torch.nn.Module,
    X_split: torch.Tensor,
    EA_split: torch.Tensor | None,
    edge_index_1: torch.Tensor,
    edge_cache: dict[int, torch.Tensor],
    batch_size: int,
) -> np.ndarray:
    model.eval()
    n_days, n_nodes, n_feats = X_split.shape
    out_chunks = []
    with torch.no_grad():
        for start in range(0, n_days, batch_size):
            end = min(start + batch_size, n_days)
            bs = end - start
            if bs not in edge_cache:
                edge_cache[bs] = build_batched_edge_index(edge_index_1, n_nodes, bs)
            xb = X_split[start:end].reshape(bs * n_nodes, n_feats)
            eab = EA_split[start:end].reshape(bs * edge_index_1.shape[1], EA_split.shape[-1]) if EA_split is not None else None
            logits = model(xb, edge_cache[bs], eab)
            out_chunks.append(logits.view(bs, n_nodes).detach().cpu().numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


def train_and_eval_gnn_general(
    arch: str,
    seed: int,
    X_tr_arr: np.ndarray,
    base_tr: WildfireBaseData,
    train_days: np.ndarray,
    val_days: np.ndarray,
    X_ev_arr: np.ndarray,
    base_ev: WildfireBaseData,
    eval_days: np.ndarray,
    feat_names: list[str],
    cfg: dict,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train GNN on (base_tr, train_days/val_days) and evaluate on (base_ev, eval_days)."""
    hp = cfg["hyperparameters"]["gnn"]
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    scale_idx, x_mean, x_std = fit_feature_scaler(X_tr_arr, train_days, feat_names, unscaled_cols)
    edge_mean, edge_std = fit_edge_scaler(base_tr, train_days)

    X_tr, EA_tr_full, Y_tr = _scale_graph_split(
        X_tr_arr, base_tr, train_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )
    X_va, EA_va_full, Y_va = _scale_graph_split(
        X_tr_arr, base_tr, val_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )
    X_ev, EA_ev_full, _ = _scale_graph_split(
        X_ev_arr, base_ev, eval_days, scale_idx, x_mean, x_std, edge_mean, edge_std, device
    )

    EA_tr = _slice_edge_attr(EA_tr_full, arch)
    EA_va = _slice_edge_attr(EA_va_full, arch)
    EA_ev = _slice_edge_attr(EA_ev_full, arch)
    ei_tr = torch.as_tensor(base_tr.edge_index, dtype=torch.long, device=device)
    ei_ev = torch.as_tensor(base_ev.edge_index, dtype=torch.long, device=device)
    cache_tr: dict[int, torch.Tensor] = {}
    cache_ev: dict[int, torch.Tensor] = {}

    n_nodes_tr = X_tr.shape[1]
    in_channels = X_tr.shape[2]
    bs = 32 if device.type == "cuda" else 8

    set_seed(seed)
    model = build_neural_model(arch, in_channels, hp).to(device)
    pos = int((Y_tr > 0.5).sum().item())
    neg = int(Y_tr.numel() - pos)
    pos_weight_t = torch.tensor((neg / max(1, pos)) * float(hp["pos_weight_scale"]), device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))

    best_val_ap = -1.0
    best_state = None
    patience_left = int(hp["patience"])
    n_tr = X_tr.shape[0]
    y_va_np = Y_va.detach().cpu().numpy().astype(np.uint8).ravel()
    t0 = time.perf_counter()

    for _epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            cur_bs = int(idx.shape[0])
            if cur_bs not in cache_tr:
                cache_tr[cur_bs] = build_batched_edge_index(ei_tr, n_nodes_tr, cur_bs)
            xb = X_tr[idx].reshape(cur_bs * n_nodes_tr, in_channels)
            yb = Y_tr[idx].reshape(cur_bs * n_nodes_tr)
            eab = EA_tr[idx].reshape(cur_bs * ei_tr.shape[1], EA_tr.shape[-1]) if EA_tr is not None else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, cache_tr[cur_bs], eab)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        va_logits = _predict_logits_dyn(model, X_va, EA_va, ei_tr, cache_tr, bs * 2)
        val_ap = float(average_precision_score(y_va_np, sigmoid_np(va_logits).ravel()))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = int(hp["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_logits = _predict_logits_dyn(model, X_va, EA_va, ei_tr, cache_tr, bs * 2)
    ev_logits = _predict_logits_dyn(model, X_ev, EA_ev, ei_ev, cache_ev, bs * 2)
    elapsed = time.perf_counter() - t0
    a_platt, b_platt = fit_platt_scaler(va_logits, y_va_np)
    return apply_platt_scaler(ev_logits, a_platt, b_platt), sigmoid_np(ev_logits), float(elapsed)


# ==============================================================================
# PART A: Clean Fig 5 Regeneration
# ==============================================================================
def _render_fig5_from_curves(curves_df: pd.DataFrame, all_df: pd.DataFrame, figs_dir: Path) -> None:
    """Render Fig 5 (Reliability + Compute Budget) from precomputed curve & summary DataFrames."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax1.plot([0, 0.85], [0, 0.85], "k--", linewidth=1.0, alpha=0.6, label="Perfect Calibration")
    for label, grp in curves_df.groupby("curve_label", sort=False):
        first = grp.iloc[0]
        ax1.plot(
            grp["mean_pred_prob"],
            grp["observed_burn_freq"],
            marker=str(first["marker"]),
            linestyle=str(first["linestyle"]),
            linewidth=1.6,
            color=str(first["color"]),
            label=str(label),
        )
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Burn Frequency")
    ax1.set_title("(a) Reliability Diagram: Raw Weighted vs. Platt-Calibrated")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper left")

    plot_df = all_df[all_df["runtime_sec"] > 0].copy()
    for reg, colr, mk in [("base_25", "#7f8c8d", "^"), ("local_32", "#2980b9", "o"), ("full_35", "#c0392b", "s")]:
        sub = plot_df[plot_df["regime"] == reg]
        ax2.scatter(sub["runtime_sec"], sub["ap_ensemble"], color=colr, marker=mk, s=58, label=reg, alpha=0.9)

    offsets = {
        "xgboost_full_35": (-12, 14),
        "mlp:full_35": (-16, -24),
        "graphsage:local_32": (-2, -48),
        "lightgbm_full_35": (-105, 8),
        "gatv2_full:full_35": (-82, 18),
        "gatv2_full:local_32": (-38, -58),
        "lightgbm_base_25": (10, 4),
    }
    for _, row in plot_df.iterrows():
        mid = row["model_id"]
        if mid in offsets:
            dx, dy = offsets[mid]
            ax2.annotate(
                row["display_name"],
                (row["runtime_sec"], row["ap_ensemble"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.1,
                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.65},
            )
    ax2.set_xscale("log")
    ax2.set_xlim(10.0, float(plot_df["runtime_sec"].max()) * 1.85)
    ax2.set_ylim(0.0, 0.198)
    ax2.set_xlabel("Runtime per Seed Across 3 Folds (s, log scale)")
    ax2.set_ylabel("5-Seed Ensemble Average Precision")
    ax2.set_title("(b) Accuracy vs. Compute Budget")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, title="Feature Regime", loc="lower right")
    _save_fig(fig, figs_dir, "fig5_calibration_and_efficiency")


def regenerate_clean_fig5(
    base1: WildfireBaseData,
    X_firms1: np.ndarray,
    cfg: dict,
    device: torch.device,
    tables_dir: Path,
    figs_dir: Path,
) -> None:
    print("\n=== PART A: Regenerating clean Fig 5 (Reliability + Compute Budget) ===", flush=True)
    years = [2022, 2023, 2024]
    seeds = [42, 123, 2024]
    ev_cfg = cfg["evaluation"]
    hp = cfg["hyperparameters"]
    wf_splits = {y: get_walkforward_splits(base1.target_dates, y, int(ev_cfg["inner_val_days"]), str(ev_cfg["test_start"])) for y in years}
    y_pooled = np.concatenate([base1.y[wf_splits[y].eval_days] for y in years], axis=0)

    X_32, names_32 = select_regime_features(base1.X_base, X_firms1, "local_32", cfg)
    X_35, names_35 = select_regime_features(base1.X_base, X_firms1, "full_35", cfg)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])

    def eval_tab(family: str) -> np.ndarray:
        sp_preds = []
        for s in seeds:
            fp = [
                _run_one_split(family, X_35, X_firms1, names_35, firms_names, unscaled_cols, base1.y, wf_splits[y], hp, s)[0]
                for y in years
            ]
            sp_preds.append(np.concatenate(fp, axis=0))
        return np.mean(np.stack(sp_preds, axis=0), axis=0).astype(np.float32)

    def eval_gnn(arch: str, X_arr: np.ndarray, fnames: list[str]) -> tuple[np.ndarray, np.ndarray]:
        platt_s, raw_s = [], []
        for s in seeds:
            fp, fr = [], []
            for y in years:
                sp = wf_splits[y]
                pp, pr, _ = train_and_eval_gnn_general(
                    arch, s, X_arr, base1, sp.train_days, sp.val_days, X_arr, base1, sp.eval_days, fnames, cfg, device
                )
                fp.append(pp)
                fr.append(pr)
            platt_s.append(np.concatenate(fp, axis=0))
            raw_s.append(np.concatenate(fr, axis=0))
        return np.mean(np.stack(platt_s, axis=0), axis=0), np.mean(np.stack(raw_s, axis=0), axis=0)

    p_lgb = eval_tab("lightgbm")
    p_xgb = eval_tab("xgboost")
    p_sage, _ = eval_gnn("graphsage", X_32, names_32)
    p_gat_platt, p_gat_raw = eval_gnn("gatv2_full", X_35, names_35)

    all_df = pd.read_csv(tables_dir / "all_models_summary.csv")
    bins = np.linspace(0.0, 0.85, 10)
    y_flat = y_pooled.ravel()
    cal_curves = [
        ("LightGBM (Full 35)", p_lgb, "#c0392b", "-", "s"),
        ("XGBoost (Full 35)", p_xgb, "#2980b9", "-", "^"),
        ("GATv2 Full (Full 35, Platt)", p_gat_platt, "#16a085", "-", "o"),
        ("GraphSAGE (Local 32, Platt)", p_sage, "#8e44ad", "-.", "D"),
        ("GATv2 Full (Full 35, Raw Weighted)", p_gat_raw, "#16a085", ":", "x"),
    ]
    curve_rows = []
    for label, p_arr, colr, ls, mk in cal_curves:
        p_flat = np.clip(p_arr.ravel(), 0.0, 1.0)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p_flat >= lo) & (p_flat < hi)
            if mask.sum() >= 20:
                curve_rows.append(
                    {
                        "curve_label": label,
                        "color": colr,
                        "linestyle": ls,
                        "marker": mk,
                        "mean_pred_prob": float(p_flat[mask].mean()),
                        "observed_burn_freq": float(y_flat[mask].mean()),
                    }
                )
    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(tables_dir / "fig5_reliability_curves.csv", index=False)
    _render_fig5_from_curves(curves_df, all_df, figs_dir)


# ==============================================================================
# PART B: Operational UTC Cutoff-Hour Study
# ==============================================================================
def run_utc_cutoff_study(
    base1: WildfireBaseData,
    cfg: dict,
    raw_dir: Path,
    device: torch.device,
    tables_dir: Path,
) -> pd.DataFrame:
    print("\n=== PART B: Operational UTC Cutoff-Hour Study (acq_time) ===", flush=True)
    modis_df = _read_firms_table(raw_dir / "firms_modis_raw.dat", "MODIS")
    viirs_df = _read_firms_table(raw_dir / "firms_viirs_raw.dat", "VIIRS")
    cutoffs = [int(c) for c in cfg["evaluation"]["operational_cutoffs_utc"]]
    years = [2022, 2023, 2024]
    seeds = [42, 123, 2024]
    ev_cfg = cfg["evaluation"]
    hp = cfg["hyperparameters"]
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    wf_splits = {y: get_walkforward_splits(base1.target_dates, y, int(ev_cfg["inner_val_days"]), str(ev_cfg["test_start"])) for y in years}
    y_pooled = np.concatenate([base1.y[wf_splits[y].eval_days] for y in years], axis=0)
    dates_pooled = pd.DatetimeIndex(np.concatenate([base1.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))

    rows = []
    prev_det = None
    prev_cutoff_rows: list[dict] = []
    for cutoff in cutoffs:
        X_f_cut, stats = build_firms_features_from_frames(
            modis_df, viirs_df, base1.input_dates, cfg, max_acq_time_utc=cutoff
        )
        matched = stats["panel_matched_detections"]
        if prev_det is not None and matched == prev_det and prev_cutoff_rows:
            for r in prev_cutoff_rows:
                cloned = dict(r)
                cloned["cutoff_utc"] = cutoff
                rows.append(cloned)
                print(f"  cutoff={cutoff:04d} UTC (det={matched:5d}, identical to prev) | {cloned['model']:20s} | AP={cloned['ap_ensemble']:.5f}", flush=True)
            continue

        X_32, n_32 = select_regime_features(base1.X_base, X_f_cut, "local_32", cfg)
        X_35, n_35 = select_regime_features(base1.X_base, X_f_cut, "full_35", cfg)
        cur_rows: list[dict] = []

        for mname, kind in (
            ("heuristic_firms", "heuristic"),
            ("lightgbm_full_35", "lightgbm"),
            ("xgboost_full_35", "xgboost"),
            ("graphsage:local_32", "graphsage"),
            ("gatv2_full:full_35", "gatv2_full"),
        ):
            m_seeds = [42] if kind == "heuristic" else seeds
            seed_ps, seed_aps = [], []
            for s in m_seeds:
                fp = []
                for y in years:
                    sp = wf_splits[y]
                    if kind in ("heuristic", "lightgbm", "xgboost"):
                        pr, _ = _run_one_split(kind, X_35, X_f_cut, n_35, firms_names, unscaled_cols, base1.y, sp, hp, s)
                    elif kind == "graphsage":
                        pr, _, _ = train_and_eval_gnn_general(
                            "graphsage", s, X_32, base1, sp.train_days, sp.val_days, X_32, base1, sp.eval_days, n_32, cfg, device
                        )
                    else:
                        pr, _, _ = train_and_eval_gnn_general(
                            "gatv2_full", s, X_35, base1, sp.train_days, sp.val_days, X_35, base1, sp.eval_days, n_35, cfg, device
                        )
                    fp.append(pr)
                p_s = np.concatenate(fp, axis=0)
                seed_ps.append(p_s)
                s_ap = float(compute_fold_metrics(y_pooled, p_s, dates_pooled, top_k=(10,))["ap"])
                seed_aps.append(s_ap)
                print(f"    [cutoff={cutoff:04d}] {mname} seed={s} AP={s_ap:.5f}", flush=True)
            p_ens = np.mean(np.stack(seed_ps, axis=0), axis=0).astype(np.float32)
            em = compute_fold_metrics(y_pooled, p_ens, dates_pooled, top_k=(10,))
            row_d = {
                "cutoff_utc": cutoff,
                "detections_matched": matched,
                "active_cell_days": stats["active_cell_days"],
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "ap_mean": float(np.mean(seed_aps)),
                "ap_std": float(np.std(seed_aps, ddof=1)) if len(seed_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "p_at_10_ensemble": float(em["precision_at_10"]),
                "hits_at_10_ensemble": int(em["hits_at_10"]),
            }
            rows.append(row_d)
            cur_rows.append(row_d)
            print(f"  cutoff={cutoff:04d} UTC (det={matched:5d}) | {mname:20s} | AP={em['ap']:.5f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)
        prev_det = matched
        prev_cutoff_rows = cur_rows

    df = pd.DataFrame(rows)
    max_det = df["detections_matched"].max()
    df["detections_retained_pct"] = (df["detections_matched"] / max_det) * 100.0
    df.to_csv(tables_dir / "operational_cutoff_utc.csv", index=False)
    return df


# ==============================================================================
# PART C: Strict Spatio-Temporal 4-Quadrant Block Holdout (with 1-cell buffer)
# ==============================================================================
def _slice_sub_base(base: WildfireBaseData, node_ids: np.ndarray) -> WildfireBaseData:
    n_orig = base.X_base.shape[1]
    remap = np.full(n_orig, -1, dtype=np.int64)
    remap[node_ids] = np.arange(len(node_ids), dtype=np.int64)
    src, dst = base.edge_index[0], base.edge_index[1]
    emask = (remap[src] >= 0) & (remap[dst] >= 0)
    return WildfireBaseData(
        X_base=np.ascontiguousarray(base.X_base[:, node_ids, :]),
        y=np.ascontiguousarray(base.y[:, node_ids]),
        wind_uv=base.wind_uv,
        input_dates=base.input_dates,
        target_dates=base.target_dates,
        edge_index=np.stack([remap[src[emask]], remap[dst[emask]]], axis=0),
        edge_static=np.ascontiguousarray(base.edge_static[emask]),
        edge_src_point=np.ascontiguousarray(base.edge_src_point[emask]),
        dir_east=np.ascontiguousarray(base.dir_east[emask]),
        dir_north=np.ascontiguousarray(base.dir_north[emask]),
        base_feature_names=base.base_feature_names,
        raw_metadata=base.raw_metadata,
    )


def run_spatial_block_holdout(
    base1: WildfireBaseData,
    X_firms1: np.ndarray,
    cfg: dict,
    device: torch.device,
    tables_dir: Path,
) -> pd.DataFrame:
    print("\n=== PART C: Spatio-Temporal 4-Quadrant Block Holdout (with 1-cell buffer) ===", flush=True)
    grid_n = 25
    cids = np.arange(grid_n * grid_n)
    rr, cc = cids // grid_n, cids % grid_n
    quad_id = np.full(grid_n * grid_n, -1, dtype=np.int64)
    quad_id[(rr < 12) & (cc < 12)] = 0
    quad_id[(rr < 12) & (cc > 12)] = 1
    quad_id[(rr > 12) & (cc < 12)] = 2
    quad_id[(rr > 12) & (cc > 12)] = 3

    pre_2022 = np.flatnonzero(base1.target_dates < pd.Timestamp("2022-01-01")).astype(np.int64)
    train_days = pre_2022[:-180]
    val_days = pre_2022[-180:]
    eval_days = np.flatnonzero(
        (base1.target_dates >= pd.Timestamp("2022-01-01")) & (base1.target_dates < pd.Timestamp("2025-01-01"))
    ).astype(np.int64)
    d_eval = base1.target_dates[eval_days]

    X_32, n_32 = select_regime_features(base1.X_base, X_firms1, "local_32", cfg)
    X_35, n_35 = select_regime_features(base1.X_base, X_firms1, "full_35", cfg)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    hp = cfg["hyperparameters"]
    seeds = [42, 123, 2024]

    specs = [
        ("heuristic_firms", "heuristic", "full_35"),
        ("lightgbm_local_32", "lightgbm", "local_32"),
        ("lightgbm_full_35", "lightgbm", "full_35"),
        ("xgboost_full_35", "xgboost", "full_35"),
        ("mlp:local_32", "mlp", "local_32"),
        ("graphsage:local_32", "graphsage", "local_32"),
        ("gatv2_full:local_32", "gatv2_full", "local_32"),
        ("gatv2_full:full_35", "gatv2_full", "full_35"),
    ]

    pooled_probs: dict[str, list[np.ndarray]] = {m: [] for m, _, _ in specs}
    pooled_ys: list[np.ndarray] = []
    rows = []

    for q in range(4):
        ev_nodes = np.flatnonzero(quad_id == q)
        tr_nodes = np.flatnonzero((quad_id >= 0) & (quad_id != q))
        b_tr = _slice_sub_base(base1, tr_nodes)
        b_ev = _slice_sub_base(base1, ev_nodes)
        y_q = b_ev.y[eval_days]
        pooled_ys.append(y_q)
        print(f"  Quadrant Q{q}: train_nodes={len(tr_nodes)}, heldout_nodes={len(ev_nodes)}, eval_pos={int(y_q.sum())}", flush=True)

        for mname, kind, reg in specs:
            X_full = X_32 if reg == "local_32" else X_35
            fnames = n_32 if reg == "local_32" else n_35
            X_tr_sub = X_full[:, tr_nodes, :]
            X_ev_sub = X_full[:, ev_nodes, :]

            if kind == "heuristic":
                p_ens = _run_one_split("heuristic", X_ev_sub, X_firms1[:, ev_nodes, :], fnames, firms_names, unscaled_cols, b_ev.y, FoldSplits(2022, train_days, val_days, eval_days), hp, 42)[0]
            elif kind in ("lightgbm", "xgboost"):
                # Train on train_nodes, early stop on val_days of train_nodes, then predict eval_days on ev_nodes
                sp_list = []
                for s in seeds:
                    # Fit model on b_tr and predict b_ev manually via concatenated [tr_days/val_days from b_tr, eval_days from b_ev]
                    n_ev_d = len(eval_days)
                    # Build synthetic combined arrays along time axis with matching node count?
                    # Since tr_nodes=432 != ev_nodes=144, flatten tr/val & predict ev_sub directly
                    from wildfire_gnn.baselines import _flatten_days
                    X_t, y_t = _flatten_days(X_tr_sub, b_tr.y, train_days)
                    X_v, y_v = _flatten_days(X_tr_sub, b_tr.y, val_days)
                    X_e = np.ascontiguousarray(X_ev_sub[eval_days].reshape(-1, X_ev_sub.shape[-1]), dtype=np.float32)
                    if kind == "lightgbm":
                        import lightgbm as lgb, warnings
                        p_lgb = dict(hp["lightgbm"])
                        clf = lgb.LGBMClassifier(
                            objective="binary", metric="binary_logloss", learning_rate=float(p_lgb["learning_rate"]),
                            num_leaves=int(p_lgb["num_leaves"]), max_depth=int(p_lgb["max_depth"]),
                            min_child_samples=int(p_lgb["min_child_samples"]), subsample=float(p_lgb["subsample"]),
                            subsample_freq=1, colsample_bytree=float(p_lgb["colsample_bytree"]),
                            reg_alpha=float(p_lgb["reg_alpha"]), reg_lambda=float(p_lgb["reg_lambda"]),
                            max_bin=int(p_lgb["max_bin"]), n_estimators=int(p_lgb["n_estimators"]),
                            random_state=s, n_jobs=-1, verbose=-1, force_col_wise=True,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(int(p_lgb["early_stopping_rounds"]), verbose=False)])
                            pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(n_ev_d, len(ev_nodes))
                    else:
                        import xgboost as xgb, warnings
                        p_xgb = dict(hp["xgboost"])
                        clf = xgb.XGBClassifier(
                            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                            device="cuda" if device.type == "cuda" else "cpu",
                            learning_rate=float(p_xgb["learning_rate"]), max_depth=int(p_xgb["max_depth"]),
                            min_child_weight=float(p_xgb["min_child_weight"]), subsample=float(p_xgb["subsample"]),
                            colsample_bytree=float(p_xgb["colsample_bytree"]), reg_alpha=float(p_xgb["reg_alpha"]),
                            reg_lambda=float(p_xgb["reg_lambda"]), max_bin=int(p_xgb["max_bin"]),
                            n_estimators=int(p_xgb["n_estimators"]), early_stopping_rounds=int(p_xgb["early_stopping_rounds"]),
                            random_state=s, n_jobs=-1,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            clf.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
                            pr = clf.predict_proba(X_e)[:, 1].astype(np.float32).reshape(n_ev_d, len(ev_nodes))
                    sp_list.append(pr)
                p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
            else:
                sp_list = []
                for s in seeds:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X_tr_sub, b_tr, train_days, val_days, X_ev_sub, b_ev, eval_days, fnames, cfg, device
                    )
                    sp_list.append(pr)
                p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)

            qm = compute_fold_metrics(y_q, p_ens, d_eval, n_nodes=len(ev_nodes), top_k=(3, 5))
            rows.append(
                {
                    "quadrant": f"Q{q}",
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    "ap": float(qm["ap"]),
                    "roc_auc": float(qm["roc_auc"]),
                    "p_at_3": float(qm["precision_at_3"]),
                    "p_at_5": float(qm["precision_at_5"]),
                    "brier": float(qm["brier"]),
                    "ece_15": float(qm["ece_15"]),
                }
            )
            pooled_probs[mname].append(p_ens)

    # Pooled across all 4 held-out quadrants (axis=1 nodes -> 576 heldout cells across 1096 days)
    y_all_q = np.concatenate(pooled_ys, axis=1)
    for mname, _, _ in specs:
        p_all_q = np.concatenate(pooled_probs[mname], axis=1)
        pm = compute_fold_metrics(y_all_q, p_all_q, d_eval, n_nodes=y_all_q.shape[1], top_k=(5, 10))
        rows.append(
            {
                "quadrant": "POOLED_4Q",
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "ap": float(pm["ap"]),
                "roc_auc": float(pm["roc_auc"]),
                "p_at_3": float(pm["precision_at_5"]),
                "p_at_5": float(pm["precision_at_10"]),
                "brier": float(pm["brier"]),
                "ece_15": float(pm["ece_15"]),
            }
        )
        print(f"  POOLED_4Q | {mname:20s} | AP={pm['ap']:.5f} | ROC={pm['roc_auc']:.4f} | P@10={pm['precision_at_10']*100:.3f}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "spatial_block_holdout.csv", index=False)
    return df


# ==============================================================================
# PART D: Corrientes Multi-Biome (Zero-Shot Transfer + Within-Biome Walk-Forward)
# ==============================================================================
def run_corrientes_experiments(
    base1: WildfireBaseData,
    X_firms1: np.ndarray,
    base2: WildfireBaseData,
    X_firms2: np.ndarray,
    cfg: dict,
    device: torch.device,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    hp = cfg["hyperparameters"]
    ev_cfg = cfg["evaluation"]
    seeds = [42, 123, 2024]
    n_nodes = 625

    # ---- D1: Zero-Shot Cross-Biome Transfer (Cordoba < 2022 -> Corrientes 2022-2024) ----
    print("\n=== PART D1: Zero-Shot Cross-Biome Transfer (Cordoba/San Luis -> Corrientes) ===", flush=True)
    pre_2022_r1 = np.flatnonzero(base1.target_dates < pd.Timestamp("2022-01-01")).astype(np.int64)
    tr_r1, va_r1 = pre_2022_r1[:-180], pre_2022_r1[-180:]
    ev_r2 = np.flatnonzero(base2.target_dates >= pd.Timestamp("2022-01-01")).astype(np.int64)
    y_ev_r2 = base2.y[ev_r2]
    d_ev_r2 = base2.target_dates[ev_r2]

    X1_32, n32 = select_regime_features(base1.X_base, X_firms1, "local_32", cfg)
    X1_35, n35 = select_regime_features(base1.X_base, X_firms1, "full_35", cfg)
    X2_32, _ = select_regime_features(base2.X_base, X_firms2, "local_32", cfg)
    X2_35, _ = select_regime_features(base2.X_base, X_firms2, "full_35", cfg)

    zs_specs = [
        ("heuristic_firms", "heuristic", "full_35"),
        ("logreg_full_35", "logreg", "full_35"),
        ("lightgbm_local_32", "lightgbm", "local_32"),
        ("lightgbm_full_35", "lightgbm", "full_35"),
        ("xgboost_full_35", "xgboost", "full_35"),
        ("mlp:local_32", "mlp", "local_32"),
        ("graphsage:local_32", "graphsage", "local_32"),
        ("gatv2_full:local_32", "gatv2_full", "local_32"),
        ("gatv2_full:full_35", "gatv2_full", "full_35"),
    ]
    zs_rows = []
    for mname, kind, reg in zs_specs:
        X_tr_arr = X1_32 if reg == "local_32" else X1_35
        X_ev_arr = X2_32 if reg == "local_32" else X2_35
        fnames = n32 if reg == "local_32" else n35
        if kind == "heuristic":
            p_ens = _run_one_split("heuristic", X_ev_arr, X_firms2, fnames, firms_names, unscaled_cols, base2.y, FoldSplits(2022, tr_r1, va_r1, ev_r2), hp, 42)[0]
            s_aps = [float(compute_fold_metrics(y_ev_r2, p_ens, d_ev_r2, n_nodes=n_nodes, top_k=(10,))["ap"])]
        elif kind in ("logreg", "lightgbm", "xgboost"):
            # Build concatenated days [tr_r1 + va_r1 from Region 1, ev_r2 from Region 2] for clean tabular evaluation
            X_cat = np.concatenate([X_tr_arr[tr_r1], X_tr_arr[va_r1], X_ev_arr[ev_r2]], axis=0)
            y_cat = np.concatenate([base1.y[tr_r1], base1.y[va_r1], base2.y[ev_r2]], axis=0)
            sp_cat = FoldSplits(
                2022,
                np.arange(0, len(tr_r1), dtype=np.int64),
                np.arange(len(tr_r1), len(tr_r1) + len(va_r1), dtype=np.int64),
                np.arange(len(tr_r1) + len(va_r1), len(X_cat), dtype=np.int64),
            )
            m_seeds = [42] if kind == "logreg" else seeds
            sp_list, s_aps = [], []
            for s in m_seeds:
                pr, _ = _run_one_split(kind, X_cat, X_firms2, fnames, firms_names, unscaled_cols, y_cat, sp_cat, hp, s)
                sp_list.append(pr)
                s_ap = float(compute_fold_metrics(y_ev_r2, pr, d_ev_r2, n_nodes=n_nodes, top_k=(10,))["ap"])
                s_aps.append(s_ap)
                print(f"    [Zero-Shot] {mname} seed={s} AP={s_ap:.5f}", flush=True)
            p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        else:
            sp_list, s_aps = [], []
            for s in seeds:
                pr, _, _ = train_and_eval_gnn_general(
                    kind, s, X_tr_arr, base1, tr_r1, va_r1, X_ev_arr, base2, ev_r2, fnames, cfg, device
                )
                sp_list.append(pr)
                s_ap = float(compute_fold_metrics(y_ev_r2, pr, d_ev_r2, n_nodes=n_nodes, top_k=(10,))["ap"])
                s_aps.append(s_ap)
                print(f"    [Zero-Shot] {mname} seed={s} AP={s_ap:.5f}", flush=True)
            p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)

        em = compute_fold_metrics(y_ev_r2, p_ens, d_ev_r2, n_nodes=n_nodes, top_k=(5, 10, 25))
        zs_rows.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "regime": reg,
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
            }
        )
        print(f"  Zero-Shot {mname:20s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)

    zs_df = pd.DataFrame(zs_rows)
    zs_df.to_csv(tables_dir / "cross_biome_zeroshot_summary.csv", index=False)

    # ---- D2: Within-Biome Walk-Forward on Corrientes (2022-2024) ----
    print("\n=== PART D2: Corrientes Within-Biome Walk-Forward (2022-2024) ===", flush=True)
    years = [2022, 2023, 2024]
    wf_splits2 = {y: get_walkforward_splits(base2.target_dates, y, int(ev_cfg["inner_val_days"]), "2026-01-01") for y in years}
    y_pool2 = np.concatenate([base2.y[wf_splits2[y].eval_days] for y in years], axis=0)
    d_pool2 = pd.DatetimeIndex(np.concatenate([base2.target_dates[wf_splits2[y].eval_days].to_numpy() for y in years]))
    X2_25, n25 = select_regime_features(base2.X_base, X_firms2, "base_25", cfg)

    wf_specs = [
        ("heuristic_firms", "heuristic", "full_35"),
        ("logreg_full_35", "logreg", "full_35"),
        ("lightgbm_base_25", "lightgbm", "base_25"),
        ("lightgbm_local_32", "lightgbm", "local_32"),
        ("lightgbm_full_35", "lightgbm", "full_35"),
        ("xgboost_local_32", "xgboost", "local_32"),
        ("xgboost_full_35", "xgboost", "full_35"),
        ("mlp:local_32", "mlp", "local_32"),
        ("mlp:full_35", "mlp", "full_35"),
        ("gcn:local_32", "gcn", "local_32"),
        ("graphsage:local_32", "graphsage", "local_32"),
        ("graphsage:full_35", "graphsage", "full_35"),
        ("gatv2_nowind:local_32", "gatv2_nowind", "local_32"),
        ("gatv2_full:local_32", "gatv2_full", "local_32"),
        ("gatv2_full:full_35", "gatv2_full", "full_35"),
    ]
    r2_preds: dict[str, np.ndarray] = {}
    wf_rows = []
    for mname, kind, reg in wf_specs:
        X_arr = X2_25 if reg == "base_25" else (X2_32 if reg == "local_32" else X2_35)
        fnames = n25 if reg == "base_25" else (n32 if reg == "local_32" else n35)
        m_seeds = [42] if kind in ("heuristic", "logreg") else seeds
        sp_list, s_aps = [], []
        for s in m_seeds:
            fp = []
            for y in years:
                sp = wf_splits2[y]
                if kind in ("heuristic", "logreg", "lightgbm", "xgboost"):
                    pr, _ = _run_one_split(kind, X_arr, X_firms2, fnames, firms_names, unscaled_cols, base2.y, sp, hp, s)
                else:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X_arr, base2, sp.train_days, sp.val_days, X_arr, base2, sp.eval_days, fnames, cfg, device
                    )
                fp.append(pr)
                print(f"      [Corrientes WF] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            s_ap = float(compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))["ap"])
            s_aps.append(s_ap)
            print(f"    [Corrientes WF] {mname} seed={s} AP={s_ap:.5f}", flush=True)
        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        r2_preds[mname] = p_ens
        em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
        boot_ci = paired_block_bootstrap(y_pool2, p_ens, r2_preds.get("heuristic_firms", p_ens), d_pool2, k=10, n_boot=1000, block_days=7, seed=42)
        wf_rows.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "regime": reg,
                "n_features": len(fnames),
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
        print(f"  Corrientes WF {mname:20s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)

    wf2_df = pd.DataFrame(wf_rows)
    wf2_df.to_csv(tables_dir / "corrientes_walkforward_summary.csv", index=False)

    # Corrientes paired bootstrap
    boot_pairs = [
        ("gatv2_full:local_32", "mlp:local_32"),
        ("graphsage:local_32", "mlp:local_32"),
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("graphsage:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "heuristic_firms"),
        ("lightgbm_full_35", "heuristic_firms"),
        ("xgboost_full_35", "heuristic_firms"),
        ("lightgbm_full_35", "lightgbm_local_32"),
        ("xgboost_full_35", "lightgbm_full_35"),
    ]
    b_rows = []
    for ma, mb in boot_pairs:
        res = paired_block_bootstrap(y_pool2, r2_preds[ma], r2_preds[mb], d_pool2, k=10, n_boot=1000, block_days=7, seed=42)
        res["model_a"] = ma
        res["model_b"] = mb
        b_rows.append(res)
    pd.DataFrame(b_rows).to_csv(tables_dir / "corrientes_paired_bootstrap.csv", index=False)
    return zs_df, wf2_df


# ==============================================================================
# PART E: Figures 7 and 8
# ==============================================================================
def plot_fig7_and_fig8(
    cut_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    zs_df: pd.DataFrame,
    wf2_df: pd.DataFrame,
    figs_dir: Path,
) -> None:
    # ---- Fig 7: Operational UTC Cutoff & 4-Quadrant Spatial Holdout ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    styles = {
        "heuristic_firms": ("#7f8c8d", "--", "o"),
        "lightgbm_full_35": ("#c0392b", "-", "s"),
        "xgboost_full_35": ("#2980b9", "-.", "^"),
        "graphsage:local_32": ("#16a085", "-", "D"),
        "gatv2_full:full_35": ("#8e44ad", ":", "P"),
    }
    x_map = {1200: 0, 1800: 1, 2100: 2, 2359: 3}
    for mod, (colr, ls, mk) in styles.items():
        sub = cut_df[cut_df["model"] == mod].sort_values("cutoff_utc")
        xs = [x_map[int(c)] for c in sub["cutoff_utc"]]
        ax1.plot(xs, sub["ap_ensemble"], color=colr, linestyle=ls, marker=mk, linewidth=1.8, label=DISPLAY_NAMES[mod])
    ax1.set_xticks([0, 1, 2, 3])
    ret_map = cut_df.groupby("cutoff_utc")["detections_retained_pct"].first().to_dict()
    ax1.set_xticklabels([f"{c:04d} UTC\n({ret_map[c]:.0f}% det.)" for c in (1200, 1800, 2100, 2359)])
    ax1.set_xlabel("Same-Day Operational Cutoff Hour (UTC)")
    ax1.set_ylabel("Pooled Average Precision (2022–2024)")
    ax1.set_title("(a) Operational Intra-Day Cutoff Sensitivity")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper left")

    sp_p = spatial_df[spatial_df["quadrant"] == "POOLED_4Q"].sort_values("ap", ascending=True)
    y_sp = np.arange(len(sp_p))
    ax2.barh(y_sp, sp_p["ap"], color="#1b4f72", height=0.65)
    ax2.set_yticks(y_sp)
    ax2.set_yticklabels(sp_p["display_name"])
    ax2.set_xlabel("Pooled Average Precision Across Held-Out Quadrants")
    ax2.set_title("(b) Spatio-Temporal 4-Quadrant Block Holdout")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, val in enumerate(sp_p["ap"]):
        ax2.text(val + 0.002, i, f"{val:.4f}", va="center", fontsize=7.4)
    ax2.set_xlim(0, max(sp_p["ap"]) * 1.18)
    _save_fig(fig, figs_dir, "fig7_operational_cutoff_and_spatial_cv")

    # ---- Fig 8: Corrientes Multi-Biome Generalization ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0))
    wf_s = wf2_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    reg_c = {"base_25": "#7f8c8d", "local_32": "#2980b9", "full_35": "#1b4f72"}
    c_wf = [reg_c.get(r, "#555555") for r in wf_s["regime"]]
    y1 = np.arange(len(wf_s))
    xlo = np.maximum(0.0, wf_s["ap_ensemble"] - wf_s["ap_ci95_low"])
    xhi = np.maximum(0.0, wf_s["ap_ci95_high"] - wf_s["ap_ensemble"])
    ax1.barh(y1, wf_s["ap_ensemble"], xerr=[xlo, xhi], capsize=2.2, color=c_wf, height=0.68, error_kw={"elinewidth": 0.9})
    ax1.set_yticks(y1)
    ax1.set_yticklabels(wf_s["display_name"], fontsize=7.8)
    ax1.set_xlabel("Pooled Average Precision (95% Block-Bootstrap CI)")
    ax1.set_title("(a) Region 2 (Corrientes) Within-Biome Walk-Forward")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (val, hi) in enumerate(zip(wf_s["ap_ensemble"], wf_s["ap_ci95_high"])):
        ax1.text(hi + 0.003, i, f"{val:.4f}", va="center", fontsize=7.1)
    ax1.set_xlim(0, max(wf_s["ap_ci95_high"]) * 1.2)

    zs_s = zs_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    y2 = np.arange(len(zs_s))
    c_zs = [reg_c.get(r, "#555555") for r in zs_s["regime"]]
    ax2.barh(y2, zs_s["ap_ensemble"], color=c_zs, height=0.64)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(zs_s["display_name"], fontsize=7.8)
    ax2.set_xlabel("Zero-Shot Average Precision (Trained in Region 1)")
    ax2.set_title("(b) Cross-Biome Zero-Shot Transfer (Region 1 → Region 2)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, val in enumerate(zs_s["ap_ensemble"]):
        ax2.text(val + 0.003, i, f"{val:.4f}", va="center", fontsize=7.1)
    ax2.set_xlim(0, max(zs_s["ap_ensemble"]) * 1.2)

    fig.legend(
        handles=[
            Patch(facecolor="#7f8c8d", label="Base 25 (Climate + Terrain)"),
            Patch(facecolor="#2980b9", label="Local 32 (+ Own FIRMS)"),
            Patch(facecolor="#1b4f72", label="Full 35 (+ Neighbor FIRMS)"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, 1.03),
    )
    _save_fig(fig, figs_dir, "fig8_multi_biome_generalization")


def main() -> None:
    parser = argparse.ArgumentParser(description="Q2 hardening suite and Figure 5 plotting.")
    parser.add_argument("--fig5-only", action="store_true", help="Regenerate only Fig 5 and fig5_reliability_curves.csv.")
    parser.add_argument(
        "--fig5-from-csv",
        action="store_true",
        help="Re-plot Fig 5 directly from results/tables/fig5_reliability_curves.csv without training.",
    )
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    if args.fig5_from_csv:
        curves_df = pd.read_csv(tables_dir / "fig5_reliability_curves.csv")
        all_df = pd.read_csv(tables_dir / "all_models_summary.csv")
        _render_fig5_from_curves(curves_df, all_df, figs_dir)
        print("Re-plotted fig5_calibration_and_efficiency from CSV.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Q2 hardening suite on device={device}", flush=True)

    base1 = load_gnn_base(raw_dir / "gnn_model", cfg)
    X_firms1 = np.load(proc_dir / "firms_features.npy", allow_pickle=False).astype(np.float32)

    regenerate_clean_fig5(base1, X_firms1, cfg, device, tables_dir, figs_dir)
    if args.fig5_only:
        print("\n=== FIG 5 REGENERATION COMPLETED ===", flush=True)
        return
    cut_df = run_utc_cutoff_study(base1, cfg, raw_dir, device, tables_dir)
    spatial_df = run_spatial_block_holdout(base1, X_firms1, cfg, device, tables_dir)
    base2, X_firms2, _ = build_corrientes_dataset(cfg, raw_dir, proc_dir)
    zs_df, wf2_df = run_corrientes_experiments(base1, X_firms1, base2, X_firms2, cfg, device, tables_dir)
    plot_fig7_and_fig8(cut_df, spatial_df, zs_df, wf2_df, figs_dir)
    print("\n=== Q2 HARDENING SUITE COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
