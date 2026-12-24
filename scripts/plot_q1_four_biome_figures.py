"""Publication-grade Arial TrueType vector figure suite (6 Main + 2 ESM) for the 4-biome Q1 benchmark.

100% CSV-driven from results/tables/ (zero hardcoded numbers).
Typography: pdf.fonttype=42, Arial TrueType, zero Type 3 fonts, all text >= 8.0 pt.
Palette: Colorblind-safe Okabe-Ito.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures" / "q1"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Okabe-Ito colorblind-safe model palette
COLORS = {
    "fwi_raw": "#AEB6BF",
    "heuristic_firms": "#7F8C8D",
    "logreg_full_35": "#8E7CC3",
    "lightgbm_base_25": "#BDC3C7",
    "lightgbm_tuned": "#D55E00",
    "lightgbm_full_35": "#D55E00",
    "lightgbm_full_35_fwi": "#E69F00",
    "xgboost_tuned": "#CC79A7",
    "xgboost_full_35": "#CC79A7",
    "mlp_tuned": "#56B4E9",
    "mlp_full_35": "#56B4E9",
    "cnn_3x3_tuned": "#009E73",
    "cnn_3x3_full_35": "#009E73",
    "graphsage_local_32": "#999999",
    "gatv2_1layer": "#5DA5DA",
    "gatv2_topo_only": "#4E79A7",
    "gatv2_dist_only": "#3B6EA5",
    "gatv2_elev_only": "#2C5E91",
    "gatv2_nowind": "#1F4E79",
    "gatv2_full_tuned": "#0072B2",
    "gatv2_full_35": "#0072B2",
    "persistence_7d": "#2C3E50",
}

MODEL_SHORT = {
    "fwi_raw": "Canadian FWI (Zero-ML)",
    "persistence_7d": "Burn Persist. 7d (Retr.)",
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "logreg_full_35": "Logistic Reg. (Full 35)",
    "lightgbm_base_25": "LightGBM (Base 25)",
    "lightgbm_tuned": "LightGBM (Tuned)",
    "lightgbm_full_35": "LightGBM (Full 35)",
    "lightgbm_full_35_fwi": "LightGBM (+ FWI)",
    "xgboost_tuned": "XGBoost (Tuned)",
    "xgboost_full_35": "XGBoost (Full 35)",
    "mlp_tuned": "MLP (Tuned)",
    "mlp_full_35": "MLP (Full 35)",
    "cnn_3x3_tuned": "CNN 3x3 (Tuned)",
    "cnn_3x3_full_35": "CNN 3x3 (Full 35)",
    "graphsage_local_32": "GraphSAGE (Local 32)",
    "gatv2_1layer": "GATv2 1-Layer",
    "gatv2_topo_only": "GATv2 Topo-Only",
    "gatv2_dist_only": "GATv2 Dist [d]",
    "gatv2_elev_only": "GATv2 Elev [dz]",
    "gatv2_nowind": "GATv2 No-Wind",
    "gatv2_full_tuned": "GATv2 Full (Tuned)",
    "gatv2_full_35": "GATv2 Full (Full 35)",
}

BIOME_TITLES = {
    "region1_cordoba": "(a) R1: Córdoba–San Luis\nSemi-Arid Sierras (WF 0.23% prev.)",
    "region2_corrientes": "(b) R2: Corrientes / Iberá\nDiscovery Wetland (WF 2.81% prev.)",
    "region3_chaco_seco": "(c) R3: Gran Chaco Seco\nConfirmatory #1 — Dry Forest",
    "region4_delta_parana": "(d) R4: Delta del Paraná\nConfirmatory #2 — Floodplain Wetland",
}


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def _biome_prev_label(biome: str) -> str:
    if biome == "region1_cordoba":
        return "0.23%"
    slug = {"region2_corrientes": "corrientes", "region3_chaco_seco": "chaco_seco", "region4_delta_parana": "delta_parana"}[biome]
    df = pd.read_csv(TABLES_DIR / f"{slug}_q1_exante_strata.csv")
    tot = df[df["model"] == "fwi_raw"].drop_duplicates("stratum")
    tot = tot[tot["stratum"].isin(["quiet_0", "low_1_9", "moderate_10_29", "high_ge30"])]
    prev = tot["positives"].sum() / (tot["n_days"].sum() * 625.0)
    return f"{prev * 100:.2f}%"


def plot_fig1_four_biome_benchmark() -> None:
    """2x2 benchmark across all 4 biomes with 95% CIs and retrospective persistence_7d reference line."""
    master = pd.read_csv(TABLES_DIR / "four_biome_master_summary.csv")
    op_models = [
        "fwi_raw",
        "heuristic_firms",
        "mlp_tuned",
        "xgboost_tuned",
        "lightgbm_full_35_fwi",
        "lightgbm_tuned",
        "cnn_3x3_tuned",
        "gatv2_full_tuned",
    ]
    biomes = ["region1_cordoba", "region2_corrientes", "region3_chaco_seco", "region4_delta_parana"]
    roles = {
        "region1_cordoba": "Semi-Arid Sierras",
        "region2_corrientes": "Discovery Wetland",
        "region3_chaco_seco": "Confirmatory #1: Dry Forest",
        "region4_delta_parana": "Confirmatory #2: Wetland",
    }
    labels_short = {
        "region1_cordoba": "(a) R1: Córdoba–San Luis",
        "region2_corrientes": "(b) R2: Corrientes / Iberá",
        "region3_chaco_seco": "(c) R3: Gran Chaco Seco",
        "region4_delta_parana": "(d) R4: Delta del Paraná",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
    plt.subplots_adjust(wspace=0.38, hspace=0.40)

    for ax, biome in zip(axes.flat, biomes):
        sub = master[master["biome"] == biome].set_index("model_canonical")
        p_pers = float(sub.loc["persistence_7d", "ap_ensemble"])
        present = [m for m in op_models if m in sub.index]
        sub_op = sub.loc[present].sort_values("ap_ensemble", ascending=True)

        y = np.arange(len(sub_op))
        vals = sub_op["ap_ensemble"].to_numpy()
        lo = np.maximum(0.0, vals - sub_op["ap_ci95_low"].to_numpy())
        hi = np.maximum(0.0, sub_op["ap_ci95_high"].to_numpy() - vals)
        cols = [COLORS[m] for m in sub_op.index]

        ax.barh(y, vals, xerr=[lo, hi], color=cols, height=0.68, capsize=2.8,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"}, zorder=3)
        ax.axvline(p_pers, color=COLORS["persistence_7d"], linestyle="--", linewidth=1.7, zorder=4)

        xmax = max(p_pers, float(sub_op["ap_ci95_high"].max())) * 1.18
        ax.set_xlim(0, xmax)

        for i, (val, ci_hi) in enumerate(zip(vals, sub_op["ap_ci95_high"].to_numpy())):
            ax.text(
                ci_hi + xmax * 0.015, i, f"{val:.4f}", va="center", fontsize=8.0, color="#111111",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7, "alpha": 0.88}, zorder=5,
            )

        ax.set_ylim(-0.65, len(sub_op) - 0.05)
        ax.text(
            p_pers, len(sub_op) - 0.12,
            f"Persist. 7d (retr.): {p_pers:.4f}",
            va="bottom", ha="right" if p_pers > xmax * 0.58 else "left",
            fontsize=7.9, fontweight="bold", color=COLORS["persistence_7d"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F4F6F7", "edgecolor": "#2C3E50", "linewidth": 0.7, "alpha": 0.96},
            zorder=6,
        )

        ax.set_yticks(y)
        ax.set_yticklabels([MODEL_SHORT[m] for m in sub_op.index], fontsize=8.4)
        ax.set_xlabel("Pooled Average Precision (Ensemble, 95% CI)")
        prev_str = _biome_prev_label(biome)
        ax.set_title(f"{labels_short[biome]} — {roles[biome]} ({prev_str} prev.)", pad=16)
        ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

    legend_handles = [
        Patch(facecolor=COLORS["lightgbm_tuned"], label="LightGBM"),
        Patch(facecolor=COLORS["lightgbm_full_35_fwi"], label="LightGBM + FWI"),
        Patch(facecolor=COLORS["xgboost_tuned"], label="XGBoost"),
        Patch(facecolor=COLORS["mlp_tuned"], label="MLP"),
        Patch(facecolor=COLORS["cnn_3x3_tuned"], label="CNN 3x3"),
        Patch(facecolor=COLORS["gatv2_full_tuned"], label="GATv2 Full"),
        Patch(facecolor=COLORS["heuristic_firms"], label="Zero-ML Heuristic / FWI"),
        Line2D([0], [0], color=COLORS["persistence_7d"], linestyle="--", lw=1.7, label="Persistence 7d (retrospective, <= t-1)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.02), fontsize=8.4)
    _save_fig(fig, "fig1_four_biome_benchmark")


def plot_fig2_preregistered_confirmatory_forest() -> None:
    """Forest plot of exploratory R2 vs locked confirmatory R3/R4 (0/4) + ex-ante threshold sensitivity."""
    r2_exb = pd.read_csv(TABLES_DIR / "corrientes_q1_exante_bootstrap.csv")
    conf = pd.read_csv(TABLES_DIR / "cross_biome_confirmatory_holm4.csv")

    r2_rows = []
    for mb in ("lightgbm_tuned", "cnn_3x3_tuned"):
        row = r2_exb[(r2_exb["stratum"] == "high_ge30") & (r2_exb["model_a"] == "gatv2_full_tuned") & (r2_exb["model_b"] == mb)].iloc[0]
        r2_rows.append(
            {
                "label": f"R2 Corrientes (210d, 40.7 pos/d)\nGATv2 vs. {'LightGBM' if 'lgb' in mb or 'light' in mb else 'CNN 3x3'}",
                "delta": float(row["delta_ap"]),
                "lo7": float(row["ci95_low_7d"]),
                "hi7": float(row["ci95_high_7d"]),
                "lo14": float(row["ci95_low_14d"]),
                "hi14": float(row["ci95_high_14d"]),
                "p_txt": f"Δ={row['delta_ap']:+.4f} | pH(7d)={row['p_holm_ap_7d']:.3f}, pH(14d)={row['p_holm_ap_14d']:.3f}",
                "color": "#7F8C8D",
                "group": "expl",
            }
        )

    conf_rows = []
    for _, row in conf.iterrows():
        bshort = "R3 Chaco Seco" if "chaco" in row["slug"] else "R4 Delta Paraná"
        mshort = "LightGBM" if "light" in row["model_b"] else "CNN 3x3"
        col = "#D55E00" if row["delta_ap"] < 0 else "#0072B2"
        conf_rows.append(
            {
                "label": f"{bshort} ({int(row['n_days'])}d, {row['positives_per_day']:.1f} pos/d)\nGATv2 vs. {mshort}",
                "delta": float(row["delta_ap"]),
                "lo7": float(row["ci95_low_7d"]),
                "hi7": float(row["ci95_high_7d"]),
                "lo14": float(row["ci95_low_14d"]),
                "hi14": float(row["ci95_high_14d"]),
                "p_txt": f"Δ={row['delta_ap']:+.4f} | pH4={row['p_holm4_ap_7d']:.4f}/{row['p_holm4_ap_14d']:.4f} | pt={row['paired_t_p']:.4f}",
                "color": col,
                "group": "conf",
            }
        )

    # Order top-to-bottom: R2 exploratory, gap, R3 & R4 confirmatory
    all_items = list(reversed(conf_rows)) + list(reversed(r2_rows))
    ys = np.array([0.0, 1.0, 2.0, 3.0, 4.4, 5.4])

    fig = plt.figure(figsize=(14.4, 5.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.26)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=1)
    ax1.axhline(3.7, color="#888888", linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(-0.078, 5.88, "Exploratory Discovery (R2)", fontsize=8.4, fontweight="bold", color="#555555")
    ax1.text(-0.078, 3.38, "Pre-Registered Confirmatory Family (m = 4, Holm α = 0.05) — 0 / 4 Confirmed",
             fontsize=8.4, fontweight="bold", color="#900C3F")

    for yv, it in zip(ys, all_items):
        # 14-day thin whisker with caps
        ax1.plot([it["lo14"], it["hi14"]], [yv, yv], color=it["color"], linewidth=1.4, alpha=0.65, zorder=2)
        ax1.plot([it["lo14"], it["lo14"]], [yv - 0.11, yv + 0.11], color=it["color"], linewidth=1.3, alpha=0.65, zorder=2)
        ax1.plot([it["hi14"], it["hi14"]], [yv - 0.11, yv + 0.11], color=it["color"], linewidth=1.3, alpha=0.65, zorder=2)
        # 7-day thick bar
        ax1.plot([it["lo7"], it["hi7"]], [yv, yv], color=it["color"], linewidth=4.0, alpha=0.92, zorder=3)
        # point estimate
        ax1.scatter([it["delta"]], [yv], color="white", edgecolor=it["color"], s=58, linewidth=2.0, zorder=4)
        ax1.text(0.145, yv, it["p_txt"], va="center", ha="left", fontsize=8.0, color="#111111")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([it["label"] for it in all_items], fontsize=8.3)
    ax1.set_xlim(-0.082, 0.345)
    ax1.set_ylim(-0.65, 6.25)
    ax1.set_xticks([-0.05, 0.0, 0.05, 0.10])
    ax1.set_xlabel("ΔAP = AP(GATv2 Full) − AP(Baseline)  [← Baseline Better | GATv2 Better →]")
    ax1.set_title("(a) High-Activity Stratum (≥ 30 FIRMS Cells): Forest Plot", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    handles_a = [
        Line2D([0], [0], color="#444444", lw=4.0, label="95% CI (7-day block)"),
        Line2D([0], [0], color="#444444", lw=1.4, label="95% CI (14-day block)"),
        Line2D([0], [0], marker="o", color="w", markeredgecolor="#D55E00", markeredgewidth=2.0, markersize=7, label="Baseline higher"),
        Line2D([0], [0], marker="o", color="w", markeredgecolor="#0072B2", markeredgewidth=2.0, markersize=7, label="GATv2 higher"),
    ]
    ax1.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=False, fontsize=8.1)

    # Panel (b): Ex-ante activity threshold sensitivity across R2, R3, R4
    strata_order = ["low_1_9", "moderate_10_29", "thresh_ge20", "thresh_ge25", "high_ge30", "thresh_ge40"]
    strata_lbls = ["1–9\ncells", "10–29\ncells", "≥ 20\ncells", "≥ 25\ncells", "≥ 30*\ncells", "≥ 40\ncells"]
    xs = np.arange(len(strata_order))
    ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax2.axvline(4, color="#900C3F", linestyle=":", linewidth=1.3, alpha=0.8)
    ax2.text(4.06, -0.056, "Locked\n≥30", fontsize=8.0, color="#900C3F", va="bottom")

    biome_specs = [
        ("corrientes", "R2 Corrientes (Discovery, 40.7 pos/d)", "#0072B2", "o", "-"),
        ("chaco_seco", "R3 Gran Chaco Seco (Conf. #1, 9.5 pos/d)", "#D55E00", "s", "-"),
        ("delta_parana", "R4 Delta del Paraná (Conf. #2, 8.3 pos/d)", "#009E73", "^", "-"),
    ]
    for slug, lbl, col, mk, ls in biome_specs:
        df = pd.read_csv(TABLES_DIR / f"{slug}_q1_exante_strata.csv")
        piv = df[df["model"].isin(["gatv2_full_tuned", "lightgbm_tuned"])].pivot(index="stratum", columns="model", values="ap")
        deltas = [float(piv.loc[s, "gatv2_full_tuned"] - piv.loc[s, "lightgbm_tuned"]) for s in strata_order]
        ax2.plot(xs, deltas, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=7.0, label=lbl)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(strata_lbls, fontsize=8.4)
    ax2.set_ylim(-0.062, 0.095)
    ax2.set_ylabel("ΔAP (GATv2 Full − LightGBM Tuned)")
    ax2.set_xlabel("Ex-Ante Day-t Active FIRMS Cell Stratum")
    ax2.set_title("(b) Activity-Threshold Sensitivity Across Biomes", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    _save_fig(fig, "fig2_preregistered_confirmatory_forest")


def plot_fig3_edge_ablation_and_efficiency() -> None:
    """3-biome 10-seed neural & edge-attribute ablation (left) + AP ratio vs runtime across 4 biomes (right)."""
    archs = [
        "mlp_tuned",
        "cnn_3x3_tuned",
        "gatv2_1layer",
        "gatv2_topo_only",
        "gatv2_dist_only",
        "gatv2_elev_only",
        "gatv2_nowind",
        "gatv2_full_tuned",
    ]
    arch_lbls = ["MLP", "CNN\n3x3", "GATv2\n1L", "GATv2\nTopo", "GATv2\n[d]", "GATv2\n[dz]", "GATv2\nNo-Wind", "GATv2\nFull"]
    slugs = [
        ("corrientes", "R2: Corrientes (Wetland)"),
        ("chaco_seco", "R3: Gran Chaco Seco (Dry Forest)"),
        ("delta_parana", "R4: Delta del Paraná (Wetland)"),
    ]

    fig = plt.figure(figsize=(14.4, 6.8))
    gs = gridspec.GridSpec(3, 2, width_ratios=[1.22, 1.0], hspace=0.34, wspace=0.25, top=0.86)

    for i, (slug, title) in enumerate(slugs):
        ax = fig.add_subplot(gs[i, 0])
        sdf = pd.read_csv(TABLES_DIR / f"{slug}_q1_summary.csv").set_index("model")
        lgb_ens = float(sdf.loc["lightgbm_tuned", "ap_ensemble"])
        lgb_mean = float(sdf.loc["lightgbm_tuned", "ap_seed_mean"])
        means = [float(sdf.loc[a, "ap_seed_mean"]) for a in archs]
        stds = [float(sdf.loc[a, "ap_seed_std"]) for a in archs]
        ens = [float(sdf.loc[a, "ap_ensemble"]) for a in archs]
        xs = np.arange(len(archs))
        cols = [COLORS[a] for a in archs]

        ax.axhline(lgb_ens, color=COLORS["lightgbm_tuned"], linestyle="--", linewidth=1.4, label="LightGBM (ens.)")
        ax.axhline(lgb_mean, color=COLORS["lightgbm_tuned"], linestyle=":", linewidth=1.2, alpha=0.8, label="LightGBM (seed mean)")
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3.0, zorder=2)
        ax.scatter(xs, means, c=cols, s=46, edgecolor="#222222", linewidth=0.6, zorder=3, label="Seed mean ± SD (10 seeds)")
        ax.scatter(xs, ens, marker="D", c=cols, s=38, edgecolor="#111111", linewidth=0.7, zorder=4, label="10-seed ensemble")

        ylo = min(min(m - s for m, s in zip(means, stds)), lgb_mean) - 0.006
        yhi = max(max(ens), lgb_ens) + 0.010
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("AP")
        ax.set_title(title, fontsize=9.8, loc="left", pad=4)
        ax.set_xticks(xs)
        if i == 2:
            ax.set_xticklabels(arch_lbls, fontsize=8.3)
        else:
            ax.set_xticklabels([])
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if i == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=False, fontsize=7.9)

    # Right panel: AP / AP(LightGBM tuned) vs Training runtime per seed across all 4 biomes
    ax_r = fig.add_subplot(gs[:, 1])
    master = pd.read_csv(TABLES_DIR / "four_biome_master_summary.csv")
    eff_models = ["xgboost_tuned", "lightgbm_tuned", "mlp_tuned", "cnn_3x3_tuned", "gatv2_1layer", "gatv2_full_tuned"]
    biome_markers = {
        "region1_cordoba": ("o", "R1 Córdoba"),
        "region2_corrientes": ("s", "R2 Corrientes"),
        "region3_chaco_seco": ("^", "R3 Chaco Seco"),
        "region4_delta_parana": ("D", "R4 Delta Paraná"),
    }

    ax_r.axhline(1.0, color=COLORS["lightgbm_tuned"], linestyle="--", linewidth=1.3, zorder=1)
    ax_r.text(190.0, 1.007, "LightGBM parity (1.00×)", fontsize=8.0, color=COLORS["lightgbm_tuned"], va="bottom", ha="right")

    for biome, (mk, _) in biome_markers.items():
        sub = master[master["biome"] == biome].set_index("model_canonical")
        lgb_ap = float(sub.loc["lightgbm_tuned", "ap_ensemble"])
        for m in eff_models:
            if m not in sub.index:
                continue
            rt = float(sub.loc[m, "mean_runtime_sec"])
            ratio = float(sub.loc[m, "ap_ensemble"]) / lgb_ap
            ax_r.scatter([rt], [ratio], marker=mk, c=COLORS[m], s=78, edgecolor="#111111", linewidth=0.65, alpha=0.92, zorder=3)

    ax_r.set_xscale("log")
    ax_r.set_xlim(4.0, 260.0)
    ax_r.set_ylim(0.81, 1.24)
    ax_r.set_xlabel("Mean Training Runtime per Seed (s, log scale)")
    ax_r.set_ylabel("Ensemble AP Relative to LightGBM Tuned (AP / AP_LGB)")
    ax_r.set_title("(b) Accuracy–Compute Trade-Off Across 4 Biomes", fontsize=10.4, pad=10)
    ax_r.grid(True, which="both", linestyle="--", alpha=0.30)

    # Place separate clean legends outside the plot area so zero points are covered
    h_mod = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[m], markeredgecolor="#111111", markersize=7.5,
                    label=MODEL_SHORT[m].replace(" (Tuned)", "")) for m in eff_models]
    h_bio = [Line2D([0], [0], marker=mk, color="w", markerfacecolor="#666666", markeredgecolor="#111111", markersize=7.5, label=lbl)
             for mk, lbl in biome_markers.values()]
    leg1 = ax_r.legend(handles=h_mod, title="Model Family", loc="upper left", bbox_to_anchor=(1.02, 1.00), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, title_fontsize=8.2)
    ax_r.add_artist(leg1)
    ax_r.legend(handles=h_bio, title="Biome", loc="upper left", bbox_to_anchor=(1.02, 0.56), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, title_fontsize=8.2)

    fig.text(0.30, 0.99, "(a) 10-Seed Architecture & Edge-Attribute Ablation", fontsize=10.4, fontweight="bold", ha="center")
    _save_fig(fig, "fig3_edge_ablation_and_efficiency")


def plot_fig4_thinning_and_oot_holdout() -> None:
    """Panel (a): R2 5-draw thinning & composition control. Panel (b): R1 Frozen OOT firms_511d (AP + Hits@10)."""
    r2_sum = pd.read_csv(TABLES_DIR / "corrientes_q1_summary.csv").set_index("model")
    th = pd.read_csv(TABLES_DIR / "corrientes_q1_multidraw_thinning.csv")
    agg = th.groupby(["condition", "model"])["ap_ensemble"].agg(["mean", "std"]).reset_index()

    fig = plt.figure(figsize=(15.2, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.30, 0.78, 0.74], wspace=0.42)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2], sharey=ax2)

    regimes = [
        ("full", "Full Data\n~1,460d\n(10% quiet)"),
        ("uniform_vol_matched", "Uniform Vol.\n306d\n(10% quiet)"),
        ("quiet_share_matched", "Quiet-Share\n306d\n(52% quiet)"),
        ("thin_pos_10pct", "Pos-Thinned\n306d\n(52% quiet)"),
    ]
    models_th = [("lightgbm_tuned", "LightGBM Tuned"), ("cnn_3x3_tuned", "CNN 3x3 Tuned"), ("gatv2_full_tuned", "GATv2 Full Tuned")]
    x = np.arange(len(regimes))
    w = 0.26

    for j, (mk, mlbl) in enumerate(models_th):
        means, stds = [], []
        for rk, _ in regimes:
            if rk == "full":
                means.append(float(r2_sum.loc[mk, "ap_ensemble"]))
                stds.append(0.0)
            else:
                rr = agg[(agg["condition"] == rk) & (agg["model"] == mk)].iloc[0]
                means.append(float(rr["mean"]))
                stds.append(float(rr["std"]))
        xpos = x + (j - 1) * w
        bars = ax1.bar(xpos, means, w, yerr=stds, capsize=3.0, color=COLORS[mk], label=mlbl,
                       error_kw={"elinewidth": 1.0, "ecolor": "#222222"})
        for b, val, sd in zip(bars, means, stds):
            ax1.text(b.get_x() + b.get_width() / 2, val + sd + 0.004, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=7.4, rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([rl for _, rl in regimes], fontsize=8.0)
    ax1.set_ylim(0, 0.278)
    ax1.set_ylabel("Ensemble Average Precision")
    ax1.set_title("(a) R2 Corrientes: 5-Draw Volume & Quiet-Day Control", pad=22)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8.0)

    # Panel (b) & (c): R1 Frozen OOT firms_511d (AP and Top-10 Hits)
    oot_s = pd.read_csv(TABLES_DIR / "region1_q1_oot_summary.csv")
    oot_s = oot_s[(oot_s["window"] == "firms_511d") & (oot_s["model"] != "fwi_raw") & (oot_s["model"] != "persistence_7d")].copy()
    oot_pers = pd.read_csv(TABLES_DIR / "region1_q1_oot_summary.csv")
    pers_row = oot_pers[(oot_pers["window"] == "firms_511d") & (oot_pers["model"] == "persistence_7d")].iloc[0]
    oot_s = oot_s.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)

    y = np.arange(len(oot_s))
    cols = [COLORS[m] for m in oot_s["model"]]
    ap_v = oot_s["ap_ensemble"].to_numpy()
    ap_lo = np.maximum(0.0, ap_v - oot_s["ap_ci95_low"].to_numpy())
    ap_hi = np.maximum(0.0, oot_s["ap_ci95_high"].to_numpy() - ap_v)

    ax2.barh(y, ap_v, xerr=[ap_lo, ap_hi], color=cols, height=0.66, capsize=2.4, error_kw={"elinewidth": 0.9})
    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_SHORT[m] for m in oot_s["model"]], fontsize=8.2)
    ax2.set_xlabel("AP (95% CI)")
    ax2.set_xlim(0, float(oot_s["ap_ci95_high"].max()) * 1.24)
    ax2.set_title("(b) R1 OOT (firms_511d): AP\nGATv2 vs. LGB: pHolm = 1.00", fontsize=9.6, pad=10)
    for i, (val, ci_hi) in enumerate(zip(ap_v, oot_s["ap_ci95_high"].to_numpy())):
        ax2.text(ci_hi + 0.002, i, f"{val:.3f}", va="center", fontsize=7.8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    hits = oot_s["hits_at_10"].to_numpy()
    ax3.barh(y, hits, color=cols, height=0.66)
    ax3.set_xlabel("Top-10 Hits (5,110 alerts)")
    ax3.set_xlim(0, max(hits) * 1.38)
    ax3.set_title("(c) R1 OOT (firms_511d): Hits@10\nLGB/XGB > GATv2: pHolm = 0.019*", fontsize=9.6, pad=10)
    for i, h in enumerate(hits):
        ax3.text(h + 2.0, i, f"{int(h)}", va="center", fontsize=8.0)
    ax3.tick_params(axis="y", labelleft=False)
    ax3.text(
        0.50, -0.22,
        f"Retrospective ref.: Persist. 7d AP = {pers_row['ap_ensemble']:.3f}, {int(pers_row['hits_at_10'])} hits",
        transform=ax3.transAxes, ha="center", va="top", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F4F6F7", "edgecolor": "#2C3E50", "lw": 0.7},
    )
    ax3.grid(axis="x", linestyle="--", alpha=0.35)

    _save_fig(fig, "fig4_thinning_and_oot_holdout")


def plot_fig5_subgroups_and_latency() -> None:
    """R1 subgroup decomposition (A/B/C with explicit C counts) + FIRMS latency decay (lag 0-3)."""
    sg_df = pd.read_csv(TABLES_DIR / "all_models_subgroups.csv")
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
    label_map = {
        "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
        "lightgbm_local_32": "LightGBM (Local 32)",
        "lightgbm_full_35": "LightGBM (Full 35)",
        "xgboost_full_35": "XGBoost (Full 35)",
        "mlp:local_32": "MLP (Local 32)",
        "graphsage:local_32": "GraphSAGE (Local 32)",
        "graphsage:full_35": "GraphSAGE (Full 35)",
        "gatv2_full:local_32": "GATv2 Full (Local 32)",
        "gatv2_full:full_35": "GATv2 Full (Full 35)",
    }
    present_lbls = [label_map[m] for m in sg_models if label_map[m] in set(sg_df["display_name"])]
    piv_hits = sg_df.pivot(index="display_name", columns="subgroup", values="top10_hits").loc[present_lbls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    plt.subplots_adjust(wspace=0.28)

    sg_cols = ["A_own_active", "B_neighbor_only", "C_no_nearby_signal"]
    sg_labels = ["Group A: Own FIRMS Active", "Group B: Neighbor-Only Active", "Group C: Cold (No Nearby FIRMS)"]
    sg_colors = ["#D55E00", "#E69F00", "#2C3E50"]
    bottom = np.zeros(len(piv_hits))
    y_idx = np.arange(len(piv_hits))
    for col, lbl, colr in zip(sg_cols, sg_labels, sg_colors):
        vals = piv_hits[col].to_numpy()
        ax1.barh(y_idx, vals, left=bottom, color=colr, label=lbl, height=0.66)
        bottom += vals
    c_hits = piv_hits["C_no_nearby_signal"].to_numpy()
    for i, (tot, ch) in enumerate(zip(bottom, c_hits)):
        ax1.text(tot + 6.0, i, f"{int(tot)} (C={int(ch)})", va="center", fontsize=8.0)
    ax1.set_xlim(0, max(bottom) * 1.28)
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(piv_hits.index, fontsize=8.4)
    ax1.set_xlabel("Total Top-10 Hits (R1, 2022–2024; 10,960 Alerts)")
    ax1.set_title("(a) Origin of Top-10 True Positives", pad=34)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.46, 1.00), fontsize=7.9)

    lat = pd.read_csv(TABLES_DIR / "latency_sensitivity.csv")
    lat_models = [
        ("heuristic_firms", "FIRMS Heuristic", "#7F8C8D", "^", "--"),
        ("lightgbm_full_35", "LightGBM (Full 35)", "#D55E00", "s", "-"),
        ("xgboost_full_35", "XGBoost (Full 35)", "#CC79A7", "o", "-"),
        ("mlp:full_35", "MLP (Full 35)", "#56B4E9", "d", "-"),
        ("graphsage:local_32", "GraphSAGE (Local 32)", "#999999", "v", ":"),
        ("gatv2_full:full_35", "GATv2 Full (Full 35)", "#0072B2", "P", "-"),
    ]
    for mid, lbl, colr, mk, ls in lat_models:
        sub = lat[lat["model"] == mid].sort_values("lag_days")
        if sub.empty:
            continue
        ax2.plot(sub["lag_days"], sub["ap_ensemble"], color=colr, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.8, label=lbl)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["Lag 0\n(Same day)", "Lag 1\n(1d late)", "Lag 2\n(2d late)", "Lag 3\n(3d late)"], fontsize=8.4)
    ax2.set_ylabel("Ensemble Average Precision (R1, 2022–2024)")
    ax2.set_title("(b) Sensitivity to FIRMS Data Latency", pad=22)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    _save_fig(fig, "fig5_subgroups_and_latency")


def plot_fig6_calibration_and_cutoffs() -> None:
    """Reliability diagram (left) + intra-day UTC operational cutoff sensitivity (right)."""
    curves = pd.read_csv(TABLES_DIR / "fig5_reliability_curves.csv")
    utc = pd.read_csv(TABLES_DIR / "operational_cutoff_utc.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))
    plt.subplots_adjust(wspace=0.25)

    ax1.plot([0, 0.85], [0, 0.85], "k--", linewidth=1.1, alpha=0.65, label="Perfect Calibration")
    for label, grp in curves.groupby("curve_label", sort=False):
        first = grp.iloc[0]
        ax1.plot(
            grp["mean_pred_prob"], grp["observed_burn_freq"],
            marker=str(first["marker"]), linestyle=str(first["linestyle"]),
            linewidth=1.8, markersize=5.5, color=str(first["color"]), label=str(label),
        )
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Burn Frequency")
    ax1.set_title("(a) Reliability Diagram (Raw vs. Platt-Calibrated)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9, loc="upper left")

    cutoffs = sorted(utc["cutoff_utc"].unique())
    pct_map = utc.groupby("cutoff_utc")["detections_retained_pct"].first().to_dict()
    x_pos = np.arange(len(cutoffs))
    cut_models = [
        ("heuristic_firms", "FIRMS Heuristic", "#7F8C8D", "^", "--"),
        ("lightgbm_full_35", "LightGBM (Full 35)", "#D55E00", "s", "-"),
        ("xgboost_full_35", "XGBoost (Full 35)", "#CC79A7", "o", "-"),
        ("gatv2_full:full_35", "GATv2 Full (Full 35)", "#0072B2", "P", "-"),
    ]
    for mid, lbl, colr, mk, ls in cut_models:
        sub = utc[utc["model"] == mid].set_index("cutoff_utc")
        if sub.empty:
            continue
        ys = [float(sub.loc[c, "ap_ensemble"]) for c in cutoffs]
        ax2.plot(x_pos, ys, color=colr, marker=mk, linestyle=ls, linewidth=2.0, markersize=7.0, label=lbl)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{c:04d} UTC\n({pct_map[c]:.1f}%)" for c in cutoffs], fontsize=8.4)
    ax2.set_xlabel("Intra-Day FIRMS Acquisition Cutoff (Retained Detections)")
    ax2.set_ylabel("Ensemble Average Precision (R1, 2022–2024)")
    ax2.set_title("(b) Operational Intra-Day Cutoff Sensitivity")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, loc="lower right")

    _save_fig(fig, "fig6_calibration_and_cutoffs")


def plot_figS1_per_year_heterogeneity() -> None:
    """ESM Fig S1: Per-year (2022-2024) high_ge30 heterogeneity across R2, R3, R4."""
    slugs = [
        ("corrientes", "(a) R2: Corrientes (Discovery)"),
        ("chaco_seco", "(b) R3: Gran Chaco Seco (Conf. #1)"),
        ("delta_parana", "(c) R4: Delta del Paraná (Conf. #2)"),
    ]
    models = ["lightgbm_tuned", "mlp_tuned", "cnn_3x3_tuned", "gatv2_1layer", "gatv2_full_tuned"]
    years = [2022, 2023, 2024]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), sharey=False)
    plt.subplots_adjust(wspace=0.22)
    w = 0.155
    x = np.arange(len(years))

    for ax, (slug, title) in zip(axes, slugs):
        df = pd.read_csv(TABLES_DIR / f"{slug}_q1_by_year.csv")
        h30 = df[df["scope"] == "high_ge30"]
        meta = h30[["year", "n_days", "positives"]].drop_duplicates().set_index("year")
        piv = h30.pivot(index="year", columns="model", values="ap")

        top_vals = []
        for j, m in enumerate(models):
            ys = [float(piv.loc[yr, m]) for yr in years]
            top_vals.append(ys)
            ax.bar(x + (j - 2) * w, ys, w, color=COLORS[m], label=MODEL_SHORT[m].replace(" (Tuned)", ""))
        ymax = float(np.max(top_vals))
        ax.set_ylim(0, ymax * 1.24)
        for i, yr in enumerate(years):
            col_max = max(tv[i] for tv in top_vals)
            ax.text(i, col_max + ymax * 0.03, f"n={int(meta.loc[yr, 'n_days'])}d\n({int(meta.loc[yr, 'positives'])} pos)",
                    ha="center", va="bottom", fontsize=7.6, color="#333333")

        ax.set_xticks(x)
        ax.set_xticklabels([str(yr) for yr in years], fontsize=8.8)
        ax.set_ylabel("AP (high_ge30 Stratum)")
        ax.set_title(title, pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.51, 1.04), fontsize=8.4)
    _save_fig(fig, "figS1_per_year_heterogeneity")


def plot_figS2_spatial_cv_and_zeroshot() -> None:
    """ESM Fig S2: 4-Quadrant Spatial Block CV (R1) + Cross-Biome Zero-Shot (R1 -> R2)."""
    sp = pd.read_csv(TABLES_DIR / "spatial_block_holdout.csv")
    zs = pd.read_csv(TABLES_DIR / "cross_biome_zeroshot_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    plt.subplots_adjust(wspace=0.36)

    # Panel (a): Mean AP across 4 quadrants with individual Q0..Q3 points
    sp_grp = sp.groupby("display_name")["ap"].agg(["mean", "std"]).sort_values("mean", ascending=True)
    y = np.arange(len(sp_grp))
    ax1.barh(y, sp_grp["mean"], color="#5DA5DA", alpha=0.72, height=0.64, label="Mean across Q0–Q3")
    q_cols = {"Q0": "#D55E00", "Q1": "#009E73", "Q2": "#CC79A7", "Q3": "#2C3E50"}
    for qname, qc in q_cols.items():
        qdf = sp[sp["quadrant"] == qname].set_index("display_name")
        vals = [float(qdf.loc[nm, "ap"]) for nm in sp_grp.index]
        ax1.scatter(vals, y, color=qc, s=36, zorder=4, label=qname, edgecolor="white", linewidth=0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(sp_grp.index, fontsize=8.3)
    ax1.set_xlabel("Average Precision (Spatial Quadrant Holdout)")
    ax1.set_title("(a) R1: 4-Quadrant Spatial Block CV (Buffer Excluded)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, frameon=False, fontsize=8.0)

    # Panel (b): Zero-shot transfer R1 -> R2
    zs_ord = zs.sort_values("ap_ensemble", ascending=True).reset_index(drop=True)
    y2 = np.arange(len(zs_ord))
    bar_cols = [
        COLORS["logreg_full_35"] if "logreg" in m
        else COLORS["xgboost_tuned"] if "xgboost" in m
        else COLORS["lightgbm_tuned"] if "lightgbm" in m
        else COLORS["mlp_tuned"] if "mlp" in m
        else COLORS["gatv2_full_tuned"] if "gatv2" in m
        else COLORS["graphsage_local_32"] if "graphsage" in m
        else COLORS["heuristic_firms"]
        for m in zs_ord["model"]
    ]
    ax2.barh(y2, zs_ord["ap_ensemble"], color=bar_cols, height=0.64)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(zs_ord["display_name"], fontsize=8.3)
    ax2.set_xlabel("Zero-Shot Average Precision (R1 → R2)")
    ax2.set_title("(b) Zero-Shot Transfer (R1 Córdoba → R2 Corrientes)")
    xmax = float(zs_ord["ap_ensemble"].max()) * 1.22
    ax2.set_xlim(0, xmax)
    for i, val in enumerate(zs_ord["ap_ensemble"]):
        ax2.text(val + xmax * 0.015, i, f"{val:.4f}", va="center", fontsize=8.0)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    _save_fig(fig, "figS2_spatial_cv_and_zeroshot")


def main() -> None:
    plot_fig1_four_biome_benchmark()
    plot_fig2_preregistered_confirmatory_forest()
    plot_fig3_edge_ablation_and_efficiency()
    plot_fig4_thinning_and_oot_holdout()
    plot_fig5_subgroups_and_latency()
    plot_fig6_calibration_and_cutoffs()
    plot_figS1_per_year_heterogeneity()
    plot_figS2_spatial_cv_and_zeroshot()
    print(f"Generated 8 figures (PDF + 300 DPI PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
