"""Standalone CSV-driven figure generator enforcing Springer MESE typography (Arial TrueType, >= 8 pt, zero Type 3 fonts)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGS_DIR = ROOT / "results" / "figures"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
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
    "lightgbm_r2_tuned": "LightGBM (Full 35, R2-Tuned)",
    "lightgbm_full_38_2hop": "LightGBM (Full 35 + 2-Hop)",
    "xgboost_local_32": "XGBoost (Local 32)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "xgboost_r2_tuned": "XGBoost (Full 35, R2-Tuned)",
    "xgboost_full_38_2hop": "XGBoost (Full 35 + 2-Hop)",
    "mlp:local_32": "MLP (Local 32)",
    "mlp:full_35": "MLP (Full 35)",
    "gcn:local_32": "GCN (Local 32)",
    "gcn:full_35": "GCN (Full 35)",
    "graphsage:local_32": "GraphSAGE (Local 32)",
    "graphsage:full_35": "GraphSAGE (Full 35)",
    "gatv2_1layer:full_35": "GATv2 1-Layer (Full 35)",
    "gatv2_noedge_attr:local_32": "GATv2 Topo-Only (Local 32)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_dist_only:full_35": "GATv2 Dist-Only [d] (Full 35)",
    "gatv2_elev_only:full_35": "GATv2 Elev-Only [dz] (Full 35)",
    "gatv2_nowind:local_32": "GATv2 No-Wind (Local 32)",
    "gatv2_nowind:full_35": "GATv2 No-Wind (Full 35)",
    "gatv2_full:local_32": "GATv2 Full (Local 32)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig1(tables_dir: Path, figs_dir: Path) -> None:
    """Region 1 overall benchmark comparison (19 model-regime rows)."""
    all_df = pd.read_csv(tables_dir / "all_models_summary.csv")
    order_df = all_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    regime_colors = {"base_25": "#7f8c8d", "local_32": "#2980b9", "full_35": "#1b4f72"}
    colors = [regime_colors.get(r, "#555555") for r in order_df["regime"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 6.6), sharey=True)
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
    ax1.set_yticklabels(order_df["display_name"], fontsize=8.4)
    ax1.set_xlabel("Pooled Average Precision (5-Seed Ensemble, 95% CI)")
    ax1.set_title("(a) Ranking Discrimination (AP)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, (val, hi) in enumerate(zip(order_df["ap_ensemble"], order_df["ap_ci95_high"])):
        ax1.text(hi + 0.003, idx, f"{val:.4f}", va="center", fontsize=8.0)
    ax1.set_xlim(0, max(order_df["ap_ci95_high"]) * 1.22)

    ax2.barh(y_pos, order_df["p_at_10"] * 100.0, color=colors, height=0.72)
    ax2.set_xlabel("Daily Precision@10 (%)")
    ax2.set_title("(b) Operational Top-10 Alert Precision")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(order_df["p_at_10"] * 100.0):
        ax2.text(val + 0.07, idx, f"{val:.2f}%", va="center", fontsize=8.0)
    ax2.set_xlim(0, max(order_df["p_at_10"] * 100.0) * 1.20)

    legend_handles = [
        Patch(facecolor=regime_colors["base_25"], label="Base 25 (Climate + Terrain)"),
        Patch(facecolor=regime_colors["local_32"], label="Local 32 (+ Own FIRMS only)"),
        Patch(facecolor=regime_colors["full_35"], label="Full 35 (+ Neighbor FIRMS)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.56, 1.03))
    _save_fig(fig, figs_dir, "fig1_benchmark_comparison")


def plot_fig2(tables_dir: Path, figs_dir: Path) -> None:
    """2x6 neural & edge-attribute ablation across feature regimes in Region 1."""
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

    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    ax.bar(x - w / 2, loc_means, w, yerr=loc_stds, capsize=3.5, color="#2980b9", label="Local 32 (5-seed mean ± std)", error_kw={"elinewidth": 1.1})
    ax.bar(x + w / 2, ful_means, w, yerr=ful_stds, capsize=3.5, color="#1b4f72", label="Full 35 (5-seed mean ± std)", error_kw={"elinewidth": 1.1})
    ax.axhline(float(lookup.loc["lightgbm_local_32", "ap_seed_mean"]), color="#d35400", linestyle="--", linewidth=1.4, label="LightGBM Local 32 (5-seed mean)")
    ax.axhline(float(lookup.loc["lightgbm_full_35", "ap_seed_mean"]), color="#c0392b", linestyle=":", linewidth=1.6, label="LightGBM Full 35 (5-seed mean)")
    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels)
    ax.set_ylim(0.0, 0.194)
    ax.set_ylabel("Single-Seed Average Precision (mean ± std)")
    ax.set_title("2×6 Neural & Edge-Attribute Ablation Across Feature Regimes", pad=38)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    _save_fig(fig, figs_dir, "fig2_gnn_ablation")


def plot_fig3(tables_dir: Path, figs_dir: Path) -> None:
    """Subgroup decomposition by day-t FIRMS context with explicit Group C annotations."""
    sg_df = pd.read_csv(tables_dir / "all_models_subgroups.csv")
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
    sg_order = [DISPLAY_NAMES[m] for m in sg_models if m in set(sg_df["model_id"])]
    piv_hits = sg_df.pivot(index="display_name", columns="subgroup", values="top10_hits").loc[sg_order]
    piv_ap = sg_df.pivot(index="display_name", columns="subgroup", values="conditional_ap").loc[sg_order]

    sg_cols = ["A_own_active", "B_neighbor_only", "C_no_nearby_signal"]
    sg_labels = ["Group A: Own FIRMS Active", "Group B: Neighbor-Only Active", "Group C: Cold (No Nearby FIRMS)"]
    sg_colors = ["#c0392b", "#f39c12", "#2c3e50"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    bottom = np.zeros(len(piv_hits))
    y_idx = np.arange(len(piv_hits))
    for col, lbl, colr in zip(sg_cols, sg_labels, sg_colors):
        vals = piv_hits[col].to_numpy()
        ax1.barh(y_idx, vals, left=bottom, color=colr, label=lbl, height=0.66)
        bottom += vals

    # Annotate Group C hit count cleanly to the right of stacked bar
    c_hits = piv_hits["C_no_nearby_signal"].to_numpy()
    for i, (tot, ch) in enumerate(zip(bottom, c_hits)):
        ax1.text(tot + 6.0, i, f"{int(tot)} (C={int(ch)})", va="center", fontsize=8.0)
    ax1.set_xlim(0, max(bottom) * 1.24)
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(piv_hits.index, fontsize=8.5)
    ax1.set_xlabel("Total Top-10 Hits (2022–2024; 10,960 Alerts)")
    ax1.set_title("(a) Origin of Top-10 True Positives")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    bw = 0.27
    offsets = [-bw, 0.0, bw]
    for j, (col, lbl, colr) in enumerate(zip(sg_cols, sg_labels, sg_colors)):
        vals = piv_ap[col].fillna(0.0).to_numpy()
        ys = y_idx + offsets[j]
        ax2.barh(ys, vals, height=bw, color=colr, label=lbl)
        if col == "C_no_nearby_signal":
            for yi, v in zip(ys, vals):
                ax2.text(v + 0.012, yi, f"C: {v:.4f}", va="center", fontsize=8.0, color="#2c3e50", fontweight="bold")
        elif col == "B_neighbor_only":
            for yi, v in zip(ys, vals):
                ax2.text(v + 0.012, yi, f"B: {v:.3f}", va="center", fontsize=8.0, color="#b9770e")

    ax2.set_xlim(0, 0.80)
    ax2.set_xlabel("Within-Subgroup Conditional AP")
    ax2.set_title("(b) Conditional AP by Thermal Context")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for c, l in zip(sg_colors, sg_labels)],
        loc="upper center",
        bbox_to_anchor=(0.56, 1.04),
        ncol=3,
        frameon=False,
    )
    _save_fig(fig, figs_dir, "fig3_subgroup_decomposition")


def plot_fig4(tables_dir: Path, figs_dir: Path) -> None:
    """FIRMS latency sensitivity (0-3 days) in Region 1 (Online Resource Fig. S1)."""
    lag_df = pd.read_csv(tables_dir / "latency_sensitivity.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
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
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)
    _save_fig(fig, figs_dir, "fig4_latency_sensitivity")


def plot_fig5(tables_dir: Path, figs_dir: Path) -> None:
    """Reliability diagram + compute budget scatter (Main Text Fig. 4)."""
    curves_df = pd.read_csv(tables_dir / "fig5_reliability_curves.csv")
    all_df = pd.read_csv(tables_dir / "all_models_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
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
    ax1.set_title("(a) Reliability: Raw Weighted vs. Platt-Calibrated")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left")

    plot_df = all_df[all_df["runtime_sec"] > 0].copy()
    for reg, colr, mk in [("base_25", "#7f8c8d", "^"), ("local_32", "#2980b9", "o"), ("full_35", "#c0392b", "s")]:
        sub = plot_df[plot_df["regime"] == reg]
        ax2.scatter(sub["runtime_sec"], sub["ap_ensemble"], color=colr, marker=mk, s=62, label=reg, alpha=0.9)

    offsets = {
        "xgboost_full_35": (-10, 14),
        "mlp:full_35": (-14, -26),
        "graphsage:local_32": (4, -46),
        "lightgbm_full_35": (-118, 8),
        "gatv2_full:full_35": (-100, 18),
        "gatv2_full:local_32": (-46, -56),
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
                fontsize=8.0,
                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7},
            )
    ax2.set_xscale("log")
    ax2.set_xlim(10.0, float(plot_df["runtime_sec"].max()) * 2.0)
    ax2.set_ylim(0.0, 0.202)
    ax2.set_xlabel("Runtime per Seed Across 3 Folds (s, log scale)")
    ax2.set_ylabel("5-Seed Ensemble Average Precision")
    ax2.set_title("(b) Accuracy vs. Compute Budget")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, title="Feature Regime", loc="lower right", fontsize=8.0)
    _save_fig(fig, figs_dir, "fig5_calibration_and_efficiency")


def plot_fig6(tables_dir: Path, figs_dir: Path) -> None:
    """Mechanistic diagnostics: LightGBM gain + GATv2 attention entropy & wind alignment (Main Text Fig. 5)."""
    fi_df = pd.read_csv(tables_dir / "feature_importance_gbdt.csv")
    att_df = pd.read_csv(tables_dir / "gatv2_attention_diagnostics.csv")
    lgb_fi = fi_df[fi_df["model"] == "lightgbm_full_35"].sort_values("gain_share", ascending=False).head(12).iloc[::-1]

    def feat_color(name: str) -> str:
        if "neighbor" in name:
            return "#f39c12"
        if name.startswith("firms_"):
            return "#c0392b"
        if name in ("elevation_m", "slope_deg", "doy_sin", "doy_cos"):
            return "#27ae60"
        return "#2980b9"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax1.barh(np.arange(len(lgb_fi)), lgb_fi["gain_share"] * 100.0, color=[feat_color(f) for f in lgb_fi["feature"]], height=0.68)
    ax1.set_yticks(np.arange(len(lgb_fi)))
    ax1.set_yticklabels(lgb_fi["feature"], fontsize=8.2)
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
        fontsize=8.0,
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
    ax2.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in att_grp["model"]], fontsize=8.5)
    ax2.set_ylim(-0.22, 1.40)
    ax2.set_ylabel("Diagnostic Score")
    ax2.set_title("(b) GATv2 Attention Entropy & Wind Alignment")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper center")
    _save_fig(fig, figs_dir, "fig6_mechanistic_diagnostics")


def plot_fig7(tables_dir: Path, figs_dir: Path) -> None:
    """UTC cutoffs + 4-quadrant spatial holdout (Online Resource Fig. S2)."""
    cut_df = pd.read_csv(tables_dir / "operational_cutoff_utc.csv")
    spatial_df = pd.read_csv(tables_dir / "spatial_block_holdout.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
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
    ax1.set_xticklabels([f"{c:04d} UTC\n({ret_map[c]:.0f}% det.)" for c in (1200, 1800, 2100, 2359)], fontsize=8.3)
    ax1.set_xlabel("Same-Day Operational Cutoff Hour (UTC)")
    ax1.set_ylabel("Pooled Average Precision (2022–2024)")
    ax1.set_title("(a) Operational Intra-Day Cutoff Sensitivity")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left")

    sp_p = spatial_df[spatial_df["quadrant"] == "POOLED_4Q"].sort_values("ap", ascending=True)
    y_sp = np.arange(len(sp_p))
    sp_colors = ["#7f8c8d" if m == "heuristic_firms" else "#1b4f72" for m in sp_p["model"]]
    ax2.barh(y_sp, sp_p["ap"], color=sp_colors, height=0.65)
    ax2.set_yticks(y_sp)
    ax2.set_yticklabels(sp_p["display_name"], fontsize=8.3)
    ax2.set_xlabel("Pooled Average Precision Across Held-Out Quadrants")
    ax2.set_title("(b) Spatio-Temporal 4-Quadrant Block Holdout")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, val in enumerate(sp_p["ap"]):
        ax2.text(val + 0.002, i, f"{val:.4f}", va="center", fontsize=8.0)
    ax2.set_xlim(0, max(sp_p["ap"]) * 1.22)
    _save_fig(fig, figs_dir, "fig7_operational_cutoff_and_spatial_cv")


def plot_fig8(tables_dir: Path, figs_dir: Path) -> None:
    """Corrientes multi-biome Walk-Forward (all 24 unified rows) & Zero-Shot transfer (Main Text Fig. 6)."""
    wf2_df = pd.read_csv(tables_dir / "corrientes_walkforward_summary.csv")
    zs_df = pd.read_csv(tables_dir / "cross_biome_zeroshot_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 7.2))
    wf_s = wf2_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    reg_c = {
        "base_25": "#7f8c8d",
        "local_32": "#2980b9",
        "full_35": "#1b4f72",
        "full_38": "#117864",
    }
    c_wf = [
        "#6c3483" if m in ("lightgbm_r2_tuned", "xgboost_r2_tuned") else reg_c.get(r, "#555555")
        for m, r in zip(wf_s["model"], wf_s["regime"])
    ]
    y1 = np.arange(len(wf_s))
    xlo = np.maximum(0.0, wf_s["ap_ensemble"] - wf_s["ap_ci95_low"])
    xhi = np.maximum(0.0, wf_s["ap_ci95_high"] - wf_s["ap_ensemble"])
    ax1.barh(y1, wf_s["ap_ensemble"], xerr=[xlo, xhi], capsize=2.2, color=c_wf, height=0.70, error_kw={"elinewidth": 0.9})
    r2_overrides = {
        "lightgbm_full_35": "LightGBM (Full 35, R1 HPs)",
        "xgboost_full_35": "XGBoost (Full 35, R1 HPs)",
        "gatv2_nowind:full_35": "GATv2 No-Wind [d, dz] (Full 35)",
    }
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r2_overrides.get(m, DISPLAY_NAMES.get(m, d)) for m, d in zip(wf_s["model"], wf_s["display_name"])], fontsize=8.1)
    ax1.set_xlabel("Pooled Average Precision (95% CI)")
    ax1.set_title("(a) Region 2 (Corrientes) Within-Biome Walk-Forward")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (val, hi) in enumerate(zip(wf_s["ap_ensemble"], wf_s["ap_ci95_high"])):
        ax1.text(hi + 0.003, i, f"{val:.4f}", va="center", fontsize=8.0)
    ax1.set_xlim(0, max(wf_s["ap_ci95_high"]) * 1.24)

    zs_s = zs_df.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    y2 = np.arange(len(zs_s))
    c_zs = [reg_c.get(r, "#555555") for r in zs_s["regime"]]
    ax2.barh(y2, zs_s["ap_ensemble"], color=c_zs, height=0.64)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(zs_s["display_name"], fontsize=8.4)
    ax2.set_xlabel("Zero-Shot Average Precision (Trained in Region 1)")
    ax2.set_title("(b) Zero-Shot Transfer (R1 → R2)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, val in enumerate(zs_s["ap_ensemble"]):
        ax2.text(val + 0.003, i, f"{val:.4f}", va="center", fontsize=8.0)
    ax2.set_xlim(0, max(zs_s["ap_ensemble"]) * 1.24)

    fig.legend(
        handles=[
            Patch(facecolor="#7f8c8d", label="Base 25 (Climate + Terrain)"),
            Patch(facecolor="#2980b9", label="Local 32 (+ Own FIRMS)"),
            Patch(facecolor="#1b4f72", label="Full 35 (+ 1-Hop FIRMS)"),
            Patch(facecolor="#117864", label="Full 38 (+ 2-Hop Ring)"),
            Patch(facecolor="#6c3483", label="Full 35 (R2-Tuned GBDT)"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.54, 1.05),
    )
    _save_fig(fig, figs_dir, "fig8_multi_biome_generalization")


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1(TABLES_DIR, FIGS_DIR)
    plot_fig2(TABLES_DIR, FIGS_DIR)
    plot_fig3(TABLES_DIR, FIGS_DIR)
    plot_fig4(TABLES_DIR, FIGS_DIR)
    plot_fig5(TABLES_DIR, FIGS_DIR)
    plot_fig6(TABLES_DIR, FIGS_DIR)
    plot_fig7(TABLES_DIR, FIGS_DIR)
    plot_fig8(TABLES_DIR, FIGS_DIR)
    print("Re-plotted all 8 MESE-compliant figures into results/figures/", flush=True)


if __name__ == "__main__":
    main()
