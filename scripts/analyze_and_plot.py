"""Unified statistical analysis, QA sensitivity, OOT summary, & 6 publication-grade 300-DPI figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.data import load_config  # noqa: E402
from wildfire_gnn.metrics import paired_block_bootstrap, subgroup_decomposition  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 8.0,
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
    "gcn:full_35": "GCN (Full 35)",
    "graphsage:local_32": "GraphSAGE (Local 32)",
    "graphsage:full_35": "GraphSAGE (Full 35)",
    "gatv2_noedge_attr:local_32": "GATv2 Topo-Only (Local 32)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_nowind:local_32": "GATv2 No-Wind (Local 32)",
    "gatv2_nowind:full_35": "GATv2 No-Wind (Full 35)",
    "gatv2_full:local_32": "GATv2 Full (Local 32)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def _load_preds(preds_dir: Path, key: str, raw: bool = False) -> np.ndarray:
    if ":" in key:
        arch, reg = key.split(":")
        suffix = "_raw_ensemble_2022_2024.npz" if raw else "_ensemble_2022_2024.npz"
        p = preds_dir / f"{arch}_{reg}{suffix}"
    else:
        p = preds_dir / f"{key}_2022_2024.npz"
    return np.load(p, allow_pickle=False)["probs"].astype(np.float32)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _compute_qa_sensitivity(
    raw_qa_dir: Path,
    y_pooled: np.ndarray,
    dates_pooled: pd.DatetimeIndex,
    preds: dict[str, np.ndarray],
    tables_dir: Path,
) -> pd.DataFrame:
    qa_files = list(raw_qa_dir.rglob("mcd64a1_negative_audit_cell_month_827.csv.gz"))
    if not qa_files:
        return pd.DataFrame()
    qa_df = pd.read_csv(qa_files[0], usecols=["cell_id", "target_date_month", "observation_quality_class"])
    qa_ok_map = {
        (str(r.target_date_month), int(r.cell_id)): (r.observation_quality_class == "qa_sufficient_for_screening")
        for r in qa_ok_map_iter(qa_df)
    }
    n_days, n_nodes = y_pooled.shape
    months = dates_pooled.strftime("%Y-%m")
    qa_mask = np.ones((n_days, n_nodes), dtype=bool)
    for d_i, m_str in enumerate(months):
        for c_i in range(n_nodes):
            qa_mask[d_i, c_i] = qa_ok_map.get((m_str, c_i), True)

    # Keep all positives plus negatives that pass MCD64A1 QA screening
    keep_mask = (y_pooled == 1) | qa_mask
    y_f = y_pooled[keep_mask]
    y_a = y_pooled.ravel()
    neg_kept_pct = float((keep_mask & (y_pooled == 0)).sum() / max(1, (y_pooled == 0).sum())) * 100.0

    key_models = [
        "heuristic_firms",
        "logreg_full_35",
        "lightgbm_local_32",
        "lightgbm_full_35",
        "xgboost_local_32",
        "xgboost_full_35",
        "mlp:local_32",
        "graphsage:local_32",
        "graphsage:full_35",
        "gatv2_full:local_32",
        "gatv2_full:full_35",
    ]
    rows = []
    for mid in key_models:
        if mid not in preds:
            continue
        p = preds[mid]
        rows.append(
            {
                "model_id": mid,
                "display_name": DISPLAY_NAMES.get(mid, mid),
                "negatives_retained_pct": neg_kept_pct,
                "ap_full": float(average_precision_score(y_a, p.ravel())),
                "ap_qa_filtered": float(average_precision_score(y_f, p[keep_mask])),
                "roc_auc_full": float(roc_auc_score(y_a, p.ravel())),
                "roc_auc_qa_filtered": float(roc_auc_score(y_f, p[keep_mask])),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables_dir / "qa_sensitivity_2022_2024.csv", index=False)
    return out_df


def qa_ok_map_iter(qa_df: pd.DataFrame):
    return qa_df.itertuples(index=False)


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    ev_cfg = cfg["evaluation"]
    tables_dir = ROOT / "results" / "tables"
    preds_dir = ROOT / "results" / "preds"
    figs_dir = ROOT / "results" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    gt = np.load(preds_dir / "eval_ground_truth_2022_2024.npz", allow_pickle=False)
    y_pooled = gt["y_pooled"].astype(np.uint8)
    dates_pooled = pd.DatetimeIndex(pd.to_datetime(gt["target_dates_ns"], unit="ns"))
    own_pooled = gt["own_active"].astype(np.uint8)
    nei_pooled = gt["neighbor_active"].astype(np.uint8)

    tab_df = pd.read_csv(tables_dir / "tabular_walkforward_summary.csv")
    gnn_df = pd.read_csv(tables_dir / "gnn_walkforward_summary.csv")

    all_rows = []
    for _, r in tab_df.iterrows():
        all_rows.append(
            {
                "model_id": r["model"],
                "display_name": DISPLAY_NAMES.get(r["model"], r["model"]),
                "family": r["family"],
                "regime": r["regime"],
                "n_features": int(r["n_features"]),
                "n_params": np.nan,
                "n_seeds": int(r["n_seeds"]),
                "ap_seed_mean": float(r["ap_seed_mean"]),
                "ap_seed_std": float(r["ap_seed_std"]),
                "ap_ensemble": float(r["ap_ensemble"]),
                "roc_auc": float(r["roc_auc_ensemble"]),
                "p_at_5": float(r["p_at_5_ensemble"]),
                "p_at_10": float(r["p_at_10_ensemble"]),
                "p_at_25": float(r["p_at_25_ensemble"]),
                "hits_at_10": int(r["hits_at_10_ensemble"]),
                "recall_at_10": float(r["recall_at_10_ensemble"]),
                "brier_raw": float(r["brier_ensemble"]),
                "ece_raw": float(r["ece_15_ensemble"]),
                "brier_prior": float(r["brier_ensemble"]),
                "ece_prior": float(r["ece_15_ensemble"]),
                "brier_platt": float(r["brier_ensemble"]),
                "ece_platt": float(r["ece_15_ensemble"]),
                "runtime_sec": float(r["mean_sec_per_seed_3folds"]),
            }
        )

    for _, r in gnn_df.iterrows():
        all_rows.append(
            {
                "model_id": r["model"],
                "display_name": DISPLAY_NAMES.get(r["model"], r["model"]),
                "family": r["arch"],
                "regime": r["regime"],
                "n_features": int(r["n_features"]),
                "n_params": int(r["n_params"]),
                "n_seeds": int(r["n_seeds"]),
                "ap_seed_mean": float(r["ap_seed_mean"]),
                "ap_seed_std": float(r["ap_seed_std"]),
                "ap_ensemble": float(r["ap_ensemble"]),
                "roc_auc": float(r["roc_auc_ensemble"]),
                "p_at_5": float(r["p_at_5_ensemble"]),
                "p_at_10": float(r["p_at_10_ensemble"]),
                "p_at_25": float(r["p_at_25_ensemble"]),
                "hits_at_10": int(r["hits_at_10_ensemble"]),
                "recall_at_10": float(r["recall_at_10_ensemble"]),
                "brier_raw": float(r["brier_raw"]),
                "ece_raw": float(r["ece_raw"]),
                "brier_prior": float(r["brier_prior"]),
                "ece_prior": float(r["ece_prior"]),
                "brier_platt": float(r["brier_platt"]),
                "ece_platt": float(r["ece_platt"]),
                "runtime_sec": float(r["mean_sec_per_seed_3folds"]),
            }
        )

    all_df = pd.DataFrame(all_rows)
    preds = {mid: _load_preds(preds_dir, mid) for mid in all_df["model_id"]}

    # Add 95% block-bootstrap CI for AP and P@10 of every model (vs heuristic baseline)
    ci_ap_lo, ci_ap_hi = [], []
    for mid in all_df["model_id"]:
        boot_m = paired_block_bootstrap(
            y_pooled,
            preds[mid],
            preds["heuristic_firms"],
            dates_pooled,
            k=10,
            n_boot=int(ev_cfg["bootstrap_resamples"]),
            block_days=int(ev_cfg["bootstrap_block_days"]),
            seed=int(ev_cfg["bootstrap_seed"]),
        )
        ci_ap_lo.append(boot_m["ap_a_ci_low"])
        ci_ap_hi.append(boot_m["ap_a_ci_high"])
    all_df["ap_ci95_low"] = ci_ap_lo
    all_df["ap_ci95_high"] = ci_ap_hi
    all_df.to_csv(tables_dir / "all_models_summary.csv", index=False)

    # Paired bootstrap comparisons
    pairs = [
        ("gatv2_full:local_32", "mlp:local_32"),
        ("gcn:local_32", "mlp:local_32"),
        ("graphsage:local_32", "mlp:local_32"),
        ("graphsage:local_32", "lightgbm_local_32"),
        ("gatv2_full:local_32", "gatv2_nowind:local_32"),
        ("gatv2_nowind:local_32", "gatv2_noedge_attr:local_32"),
        ("gatv2_full:full_35", "gatv2_nowind:full_35"),
        ("gatv2_nowind:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("graphsage:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "heuristic_firms"),
        ("lightgbm_full_35", "heuristic_firms"),
        ("xgboost_full_35", "heuristic_firms"),
        ("lightgbm_full_35", "lightgbm_local_32"),
        ("xgboost_full_35", "lightgbm_full_35"),
    ]
    boot_rows = []
    for mod_a, mod_b in pairs:
        if mod_a not in preds or mod_b not in preds:
            continue
        res = paired_block_bootstrap(
            y_pooled,
            preds[mod_a],
            preds[mod_b],
            dates_pooled,
            k=10,
            n_boot=int(ev_cfg["bootstrap_resamples"]),
            block_days=int(ev_cfg["bootstrap_block_days"]),
            seed=int(ev_cfg["bootstrap_seed"]),
        )
        res["model_a"] = mod_a
        res["model_b"] = mod_b
        boot_rows.append(res)
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(tables_dir / "all_models_paired_bootstrap.csv", index=False)

    # Subgroup decomposition
    sg_models = [
        "heuristic_firms",
        "lightgbm_local_32",
        "lightgbm_full_35",
        "xgboost_full_35",
        "mlp:local_32",
        "graphsage:local_32",
        "graphsage:full_35",
        "gatv2_full:local_32",
        "gatv2_full:full_35",
    ]
    sg_frames = []
    for mid in sg_models:
        if mid not in preds:
            continue
        sg = subgroup_decomposition(y_pooled, preds[mid], own_pooled, nei_pooled, dates_pooled, k=10)
        sg.insert(0, "model_id", mid)
        sg.insert(1, "display_name", DISPLAY_NAMES.get(mid, mid))
        sg_frames.append(sg)
    sg_df = pd.concat(sg_frames, ignore_index=True)
    sg_df.to_csv(tables_dir / "all_models_subgroups.csv", index=False)

    # Merge latency sensitivity tables
    lat_parts = []
    for name in ("latency_tabular.csv", "latency_gnn.csv"):
        p = tables_dir / name
        if p.is_file():
            lat_parts.append(pd.read_csv(p))
    lag_df = pd.concat(lat_parts, ignore_index=True)
    lag_df.to_csv(tables_dir / "latency_sensitivity.csv", index=False)

    # Merge Frozen OOT 2025-2026 summary
    oot_parts = []
    for name in ("tabular_oot_2025_2026.csv", "gnn_oot_2025_2026.csv"):
        p = tables_dir / name
        if p.is_file():
            oot_parts.append(pd.read_csv(p))
    if oot_parts:
        oot_df = pd.concat(oot_parts, ignore_index=True)
        oot_df["display_name"] = oot_df["model"].map(lambda m: DISPLAY_NAMES.get(m, m))
        oot_df.to_csv(tables_dir / "frozen_oot_2025_2026_summary.csv", index=False)

    # MCD64A1 QA sensitivity
    _compute_qa_sensitivity(ROOT / "data" / "raw" / "mcd64a1_qa_827", y_pooled, dates_pooled, preds, tables_dir)

    # ---- Figure 1: Overall Benchmark Comparison (with 95% block-bootstrap CI) ----
    _plot_fig1(tables_dir, figs_dir)

    # ---- Figure 2: Complete 2x6 Neural & Edge Ablation ----
    _plot_fig2(tables_dir, figs_dir)

    # ---- Figure 3: Subgroup Decomposition ----
    sg_order = [DISPLAY_NAMES[m] for m in sg_models if m in preds]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    piv_hits = sg_df.pivot(index="display_name", columns="subgroup", values="top10_hits").loc[sg_order]
    piv_ap = sg_df.pivot(index="display_name", columns="subgroup", values="conditional_ap").loc[sg_order]
    sg_cols = ["A_own_active", "B_neighbor_only", "C_no_nearby_signal"]
    sg_labels = ["Group A: Own FIRMS Active", "Group B: Neighbor-Only Active", "Group C: Cold (No Nearby FIRMS)"]
    sg_colors = ["#c0392b", "#f39c12", "#2c3e50"]

    bottom = np.zeros(len(piv_hits))
    y_idx = np.arange(len(piv_hits))
    for col, lbl, colr in zip(sg_cols, sg_labels, sg_colors):
        vals = piv_hits[col].to_numpy()
        ax1.barh(y_idx, vals, left=bottom, color=colr, label=lbl, height=0.66)
        bottom += vals
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(piv_hits.index)
    ax1.set_xlabel("Total Top-10 Hits (2022–2024; 10,960 Alerts)")
    ax1.set_title("(a) Origin of Top-10 True Positives")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    bw = 0.26
    for j, (col, lbl, colr) in enumerate(zip(sg_cols, sg_labels, sg_colors)):
        ax2.barh(y_idx + (j - 1) * bw, piv_ap[col].fillna(0.0).to_numpy(), height=bw, color=colr, label=lbl)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Within-Subgroup Conditional AP")
    ax2.set_title("(b) Conditional AP by Thermal Context")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(1.05, 1.15), ncol=3, frameon=False)
    _save_fig(fig, figs_dir, "fig3_subgroup_decomposition")

    # ---- Figure 4: FIRMS Latency Sensitivity (GBDT + GNNs) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    lat_styles = {
        "heuristic_firms": ("#7f8c8d", "--", "o"),
        "lightgbm_full_35": ("#c0392b", "-", "s"),
        "xgboost_full_35": ("#2980b9", "-.", "^"),
        "graphsage:local_32": ("#16a085", "-", "D"),
        "gatv2_full:full_35": ("#8e44ad", ":", "P"),
    }
    for mod, (colr, ls, mk) in lat_styles.items():
        sub = lag_df[lag_df["model"] == mod].sort_values("lag_days")
        if sub.empty:
            continue
        ax1.plot(sub["lag_days"], sub["ap_ensemble"], color=colr, linestyle=ls, marker=mk, linewidth=1.8, label=DISPLAY_NAMES[mod])
        ax2.plot(sub["lag_days"], sub["p_at_10_ensemble"] * 100.0, color=colr, linestyle=ls, marker=mk, linewidth=1.8, label=DISPLAY_NAMES[mod])

    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["t (0d)", "t-1 (1d)", "t-2 (2d)", "t-3 (3d)"])
    ax1.set_xlabel("FIRMS Thermal Information Lag")
    ax1.set_ylabel("Pooled Average Precision")
    ax1.set_title("(a) AP Decay Under Reporting Latency")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["t (0d)", "t-1 (1d)", "t-2 (2d)", "t-3 (3d)"])
    ax2.set_xlabel("FIRMS Thermal Information Lag")
    ax2.set_ylabel("Daily Precision@10 (%)")
    ax2.set_title("(b) Top-10 Precision Under Latency")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
    _save_fig(fig, figs_dir, "fig4_latency_sensitivity")

    # ---- Figure 5: Raw vs. Platt Calibration & Compute-Time Trade-off ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    bins = np.linspace(0.0, 0.85, 10)
    ax1.plot([0, 0.85], [0, 0.85], "k--", linewidth=1.0, alpha=0.6, label="Perfect Calibration")
    y_flat = y_pooled.ravel()

    cal_curves = [
        ("LightGBM (Full 35)", preds["lightgbm_full_35"], "#c0392b", "-", "s"),
        ("XGBoost (Full 35)", preds["xgboost_full_35"], "#2980b9", "-", "^"),
        ("GATv2 Full (Full 35, Platt)", preds["gatv2_full:full_35"], "#16a085", "-", "o"),
        ("GraphSAGE (Local 32, Platt)", preds["graphsage:local_32"], "#8e44ad", "-.", "D"),
        ("GATv2 Full (Full 35, Raw Weighted)", _load_preds(preds_dir, "gatv2_full:full_35", raw=True), "#16a085", ":", "x"),
    ]
    for label, p_arr, colr, ls, mk in cal_curves:
        p_flat = np.clip(p_arr.ravel(), 0.0, 1.0)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p_flat >= lo) & (p_flat < hi)
            if mask.sum() >= 20:
                xs.append(float(p_flat[mask].mean()))
                ys.append(float(y_flat[mask].mean()))
        if xs:
            ax1.plot(xs, ys, marker=mk, linestyle=ls, linewidth=1.6, color=colr, label=label)
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Burn Frequency")
    ax1.set_title("(a) Reliability Diagram: Raw Weighted vs. Platt-Calibrated")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left")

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
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
            )
    ax2.set_xscale("log")
    ax2.set_xlim(10.0, plot_df["runtime_sec"].max() * 1.75)
    ax2.set_ylim(0.0, 0.198)
    ax2.set_xlabel("Runtime per Seed Across 3 Folds (s, log scale)")
    ax2.set_ylabel("Ensemble Average Precision")
    ax2.set_title("(b) Accuracy vs. Compute Budget")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, title="Feature Regime", loc="lower right")
    _save_fig(fig, figs_dir, "fig5_calibration_and_efficiency")

    _plot_fig6(tables_dir, figs_dir)

    print("\n=== V2 ALL MODELS SUMMARY (2022-2024) ===", flush=True)
    print(
        all_df[
            ["model_id", "n_features", "n_seeds", "ap_seed_mean", "ap_seed_std", "ap_ensemble", "p_at_10", "ece_raw", "ece_platt", "runtime_sec"]
        ].to_string(index=False),
        flush=True,
    )


def _plot_fig6(tables_dir: Path, figs_dir: Path) -> None:
    """Plot mechanistic diagnostics (LightGBM Gain + GATv2 attention entropy & wind alignment)."""
    fi_path = tables_dir / "feature_importance_gbdt.csv"
    att_path = tables_dir / "gatv2_attention_diagnostics.csv"
    if not (fi_path.is_file() and att_path.is_file()):
        return

    fi_df = pd.read_csv(fi_path)
    att_df = pd.read_csv(att_path)
    lgb_fi = fi_df[fi_df["model"] == "lightgbm_full_35"].sort_values("gain_share", ascending=False).head(12).iloc[::-1]

    def feat_color(name: str) -> str:
        if "neighbor" in name:
            return "#f39c12"
        if name.startswith("firms_"):
            return "#c0392b"
        if name in ("elevation_m", "slope_deg", "doy_sin", "doy_cos"):
            return "#27ae60"
        return "#2980b9"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax1.barh(np.arange(len(lgb_fi)), lgb_fi["gain_share"] * 100.0, color=[feat_color(f) for f in lgb_fi["feature"]], height=0.68)
    ax1.set_yticks(np.arange(len(lgb_fi)))
    ax1.set_yticklabels(lgb_fi["feature"], fontsize=7.8)
    ax1.set_xlabel("Share of Total Split Gain (%)")
    ax1.set_title("(a) Top-12 LightGBM (Full 35) Feature Importances")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(
        handles=[
            Patch(facecolor="#c0392b", label="Own FIRMS"),
            Patch(facecolor="#f39c12", label="Neighbor FIRMS"),
            Patch(facecolor="#2980b9", label="Meteorology / Lags"),
            Patch(facecolor="#27ae60", label="Terrain / Seasonality"),
        ],
        frameon=False,
        fontsize=7.3,
        loc="lower right",
    )

    att_grp = att_df.groupby("model", as_index=False)[
        ["mean_norm_entropy", "mean_pearson_attn_wind", "mean_spearman_attn_wind"]
    ].mean()
    x_a = np.arange(len(att_grp))
    bw = 0.25
    ax2.bar(x_a - bw, att_grp["mean_norm_entropy"], width=bw, color="#34495e", label="Norm. Entropy H / log(deg)")
    ax2.bar(x_a, att_grp["mean_pearson_attn_wind"], width=bw, color="#2980b9", label="Pearson r(attn, downwind)")
    ax2.bar(x_a + bw, att_grp["mean_spearman_attn_wind"], width=bw, color="#16a085", label="Spearman rho(attn, downwind)")
    ax2.axhline(1.0, color="#7f8c8d", linestyle="--", linewidth=1.0, label="Uniform Attention (H = 1.0)")
    ax2.axhline(0.0, color="#222222", linewidth=0.8)
    ax2.set_xticks(x_a)
    ax2.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in att_grp["model"]])
    ax2.set_ylim(-0.22, 1.36)
    ax2.set_ylabel("Diagnostic Score")
    ax2.set_title("(b) GATv2 Attention Entropy & Wind Alignment")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.2, ncol=2, loc="upper center")
    _save_fig(fig, figs_dir, "fig6_mechanistic_diagnostics")


def _plot_fig1(tables_dir: Path, figs_dir: Path) -> None:
    """Plot Region 1 overall benchmark comparison from all_models_summary.csv."""
    all_df = pd.read_csv(tables_dir / "all_models_summary.csv")
    order_df = all_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    regime_colors = {"base_25": "#7f8c8d", "local_32": "#2980b9", "full_35": "#1b4f72"}
    colors = [regime_colors.get(r, "#555555") for r in order_df["regime"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.4), sharey=True)
    y_pos = np.arange(len(order_df))
    xerr_lo = np.maximum(0.0, order_df["ap_ensemble"] - order_df["ap_ci95_low"])
    xerr_hi = np.maximum(0.0, order_df["ap_ci95_high"] - order_df["ap_ensemble"])
    ax1.barh(
        y_pos,
        order_df["ap_ensemble"],
        xerr=[xerr_lo, xerr_hi],
        capsize=2.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        color=colors,
        height=0.72,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(order_df["display_name"])
    ax1.set_xlabel("Pooled Average Precision (5-Seed Ensemble, 95% Block-Bootstrap CI)")
    ax1.set_title("(a) Ranking Discrimination (AP)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, (val, hi) in enumerate(zip(order_df["ap_ensemble"], order_df["ap_ci95_high"])):
        ax1.text(hi + 0.003, idx, f"{val:.4f}", va="center", fontsize=7.3)
    ax1.set_xlim(0, max(order_df["ap_ci95_high"]) * 1.18)

    ax2.barh(y_pos, order_df["p_at_10"] * 100.0, color=colors, height=0.72)
    ax2.set_xlabel("Daily Precision@10 (%)")
    ax2.set_title("(b) Operational Top-10 Alert Precision")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(order_df["p_at_10"] * 100.0):
        ax2.text(val + 0.06, idx, f"{val:.2f}%", va="center", fontsize=7.3)
    ax2.set_xlim(0, max(order_df["p_at_10"] * 100.0) * 1.18)

    legend_handles = [
        Patch(facecolor=regime_colors["base_25"], label="Base 25 (Climate + Terrain)"),
        Patch(facecolor=regime_colors["local_32"], label="Local 32 (+ Own FIRMS only)"),
        Patch(facecolor=regime_colors["full_35"], label="Full 35 (+ Neighbor FIRMS)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 1.02))
    _save_fig(fig, figs_dir, "fig1_benchmark_comparison")


def _plot_fig2(tables_dir: Path, figs_dir: Path) -> None:
    """Plot 2x6 neural & edge-attribute ablation with clean top legend outside bars."""
    all_df = pd.read_csv(tables_dir / "all_models_summary.csv")
    archs = ["mlp", "gcn", "graphsage", "gatv2_noedge_attr", "gatv2_nowind", "gatv2_full"]
    arch_labels = [
        "MLP\n(No Graph)",
        "GCN\n(Topology)",
        "GraphSAGE\n(Mean Aggr.)",
        "GATv2\n(Topo-Only)",
        "GATv2\n(No Wind)",
        "GATv2\n(Full Edges)",
    ]
    lookup = all_df.set_index("model_id")
    x = np.arange(len(archs))
    w = 0.36

    loc_means = [float(lookup.loc[f"{a}:local_32", "ap_seed_mean"]) for a in archs]
    loc_stds = [float(lookup.loc[f"{a}:local_32", "ap_seed_std"]) for a in archs]
    ful_means = [float(lookup.loc[f"{a}:full_35", "ap_seed_mean"]) for a in archs]
    ful_stds = [float(lookup.loc[f"{a}:full_35", "ap_seed_std"]) for a in archs]

    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    ax.bar(x - w / 2, loc_means, w, yerr=loc_stds, capsize=3.5, color="#2980b9", label="Local 32 (5-seed mean ± std)", error_kw={"elinewidth": 1.1})
    ax.bar(x + w / 2, ful_means, w, yerr=ful_stds, capsize=3.5, color="#1b4f72", label="Full 35 (5-seed mean ± std)", error_kw={"elinewidth": 1.1})
    ax.axhline(float(lookup.loc["lightgbm_local_32", "ap_seed_mean"]), color="#d35400", linestyle="--", linewidth=1.3, label="LightGBM Local 32 (5-seed mean)")
    ax.axhline(float(lookup.loc["lightgbm_full_35", "ap_seed_mean"]), color="#c0392b", linestyle=":", linewidth=1.5, label="LightGBM Full 35 (5-seed mean)")
    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels)
    ax.set_ylim(0.0, 0.192)
    ax.set_ylabel("Single-Seed Average Precision (mean ± std)")
    ax.set_title("2×6 Neural & Edge-Attribute Ablation Across Feature Regimes", pad=36)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8.3)
    _save_fig(fig, figs_dir, "fig2_gnn_ablation")


def _plot_fig8(tables_dir: Path, figs_dir: Path) -> None:
    """Plot Region 2 (Corrientes) within-biome Walk-Forward & cross-biome zero-shot transfer."""
    wf2_df = pd.read_csv(tables_dir / "corrientes_walkforward_summary.csv")
    zs_df = pd.read_csv(tables_dir / "cross_biome_zeroshot_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))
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
    ax2.set_title("(b) Zero-Shot Transfer (R1 → R2)")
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


if __name__ == "__main__":
    if "--fig6-only" in sys.argv:
        _plot_fig6(ROOT / "results" / "tables", ROOT / "results" / "figures")
    elif "--figs-from-csv" in sys.argv:
        _plot_fig1(ROOT / "results" / "tables", ROOT / "results" / "figures")
        _plot_fig2(ROOT / "results" / "tables", ROOT / "results" / "figures")
        _plot_fig6(ROOT / "results" / "tables", ROOT / "results" / "figures")
        _plot_fig8(ROOT / "results" / "tables", ROOT / "results" / "figures")
    else:
        main()
