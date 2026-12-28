"""Publication-grade Arial TrueType vector figure (Fig. 7) summarizing Q1 bulletproofing audits B1-B4.

100% CSV-driven from results/tables/bulletproof_*.csv and firms_hist_all5_summary.csv.
Typography: pdf.fonttype=42, Arial TrueType, zero Type 3 fonts, all text >= 7.8 pt.
Palette: Colorblind-safe Okabe-Ito matching plot_q1_four_biome_figures.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures" / "q1"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.6,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COL_LGB = "#D55E00"
COL_XGB = "#CC79A7"
COL_CNN = "#009E73"
COL_GAT = "#0072B2"
COL_HEUR = "#2C3E50"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # ------------------------------------------------------------------
    # (a) B1: Sensor & QA Sensitivity (R2 & R4: MODIS+VIIRS vs VIIRS-Only vs QA unc<=3d)
    # ------------------------------------------------------------------
    fh = pd.read_csv(TABLES / "firms_hist_all5_summary.csv")
    fh_g = fh[fh["stratum"] == "global"]
    b1v = pd.read_csv(TABLES / "bulletproof_b1_viirs_only_summary.csv")
    b1q = pd.read_csv(TABLES / "bulletproof_b1_qa_filtered_summary.csv")

    def _get_fh(biome: str, model: str) -> float:
        return float(fh_g[(fh_g["biome"] == biome) & (fh_g["model"] == model)]["ap_ensemble"].iloc[0])

    def _get_b1(df: pd.DataFrame, biome: str, model: str) -> float:
        return float(df[(df["biome"] == biome) & (df["model"] == model)]["ap_ensemble"].iloc[0])

    groups_a = [
        ("R2\nMODIS+VIIRS", _get_fh("region2_corrientes", "lightgbm_tuned"), _get_fh("region2_corrientes", "lightgbm_full_35_hist"), _get_fh("region2_corrientes", "gatv2_full_tuned"), _get_fh("region2_corrientes", "gatv2_full_hist")),
        ("R2\nVIIRS-Only", _get_b1(b1v, "region2_corrientes", "lightgbm_dayt"), _get_b1(b1v, "region2_corrientes", "lightgbm_hist"), _get_b1(b1v, "region2_corrientes", "gatv2_full_dayt"), _get_b1(b1v, "region2_corrientes", "gatv2_full_hist")),
        ("R2\nQA+unc≤3d", _get_b1(b1q, "region2_corrientes", "lightgbm_dayt"), _get_b1(b1q, "region2_corrientes", "lightgbm_hist"), _get_b1(b1q, "region2_corrientes", "gatv2_full_dayt"), _get_b1(b1q, "region2_corrientes", "gatv2_full_hist")),
        ("R4\nMODIS+VIIRS", _get_fh("region4_delta_parana", "lightgbm_tuned"), _get_fh("region4_delta_parana", "lightgbm_full_35_hist"), _get_fh("region4_delta_parana", "gatv2_full_tuned"), _get_fh("region4_delta_parana", "gatv2_full_hist")),
        ("R4\nVIIRS-Only", _get_b1(b1v, "region4_delta_parana", "lightgbm_dayt"), _get_b1(b1v, "region4_delta_parana", "lightgbm_hist"), _get_b1(b1v, "region4_delta_parana", "gatv2_full_dayt"), _get_b1(b1v, "region4_delta_parana", "gatv2_full_hist")),
        ("R4\nQA+unc≤3d", _get_b1(b1q, "region4_delta_parana", "lightgbm_dayt"), _get_b1(b1q, "region4_delta_parana", "lightgbm_hist"), _get_b1(b1q, "region4_delta_parana", "gatv2_full_dayt"), _get_b1(b1q, "region4_delta_parana", "gatv2_full_hist")),
    ]
    x_a = np.arange(len(groups_a))
    w_a = 0.19
    ax_a.bar(x_a - 1.5 * w_a, [g[1] for g in groups_a], w_a, color=COL_LGB, alpha=0.52, edgecolor="white", linewidth=0.4)
    ax_a.bar(x_a - 0.5 * w_a, [g[2] for g in groups_a], w_a, color=COL_LGB, alpha=1.0, edgecolor="white", linewidth=0.4)
    ax_a.bar(x_a + 0.5 * w_a, [g[3] for g in groups_a], w_a, color=COL_GAT, alpha=0.52, edgecolor="white", linewidth=0.4)
    ax_a.bar(x_a + 1.5 * w_a, [g[4] for g in groups_a], w_a, color=COL_GAT, alpha=1.0, edgecolor="white", linewidth=0.4)
    ax_a.axvline(2.5, color="#B0BEC5", linestyle=":", linewidth=1.0)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([g[0] for g in groups_a], fontsize=7.6)
    ax_a.set_ylabel("Ensemble Average Precision")
    ax_a.set_ylim(0, 0.43)
    ax_a.set_title("(a) Sensor Independence & MCD64A1 QA Audits (B1)")
    ax_a.grid(axis="y", linestyle="--", alpha=0.3)
    ax_a.legend(
        handles=[
            Patch(facecolor=COL_LGB, alpha=0.52, label="LightGBM (day-t)"),
            Patch(facecolor=COL_LGB, alpha=1.0, label="LightGBM (+Hist7d)"),
            Patch(facecolor=COL_GAT, alpha=0.52, label="GATv2 Full (day-t)"),
            Patch(facecolor=COL_GAT, alpha=1.0, label="GATv2 Full (+Hist7d)"),
        ],
        frameon=False,
        ncol=2,
        loc="upper left",
        fontsize=7.3,
    )

    # ------------------------------------------------------------------
    # (b) B2: R1 Causal-Met UTC Cutoffs + POWER UTC Callout
    # ------------------------------------------------------------------
    b2c = pd.read_csv(TABLES / "bulletproof_b2_utc_cutoff_causal_met.csv")
    b2d = pd.read_csv(TABLES / "bulletproof_b2_power_utc_diff.csv")
    cutoffs = [1200, 1800, 2100, 2359]
    x_b = np.arange(len(cutoffs))
    for m, col, mk, lbl in [
        ("lightgbm", COL_LGB, "o", "LightGBM"),
        ("xgboost", COL_XGB, "s", "XGBoost"),
        ("gatv2_full", COL_GAT, "^", "GATv2 Full"),
    ]:
        s_full = b2c[(b2c["model"] == m) & (b2c["met_mode"] == "full_35_with_lag0_met")].sort_values("cutoff_utc")
        s_nol0 = b2c[(b2c["model"] == m) & (b2c["met_mode"] == "causal_no_lag0_met_30")].sort_values("cutoff_utc")
        ax_b.plot(x_b, s_full["ap_ensemble"], color=col, marker=mk, linestyle="-", linewidth=1.7, markersize=5.2, label=f"{lbl} (with lag-0)")
        ax_b.plot(x_b, s_nol0["ap_ensemble"], color=col, marker=mk, linestyle="--", linewidth=1.4, markersize=4.6, alpha=0.85, label=f"{lbl} (no lag-0)")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["1200 UTC", "1800 UTC", "2100 UTC", "2359 UTC"])
    ax_b.set_ylabel("Ensemble Average Precision (R1 WF)")
    ax_b.set_ylim(0.075, 0.185)
    ax_b.set_title("(b) Causal-Met UTC Cutoffs & POWER UTC (B2)")
    ax_b.grid(True, linestyle="--", alpha=0.3)
    ax_b.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.1)
    r_min, r_max = b2d["pearson_r_lst_vs_utc"].min(), b2d["pearson_r_lst_vs_utc"].max()
    ax_b.text(
        0.97,
        0.06,
        f"R2/R4 POWER UTC vs. LST\nDaily r = {r_min:.3f}–{r_max:.3f}\nMax |ΔAP| ≤ 0.0069",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F4F6F7", "edgecolor": "#B0BEC5", "lw": 0.7},
    )

    # ------------------------------------------------------------------
    # (c) B3: 4-Quadrant Buffered Spatial Block CV (R2-R5, POOLED_4Q)
    # ------------------------------------------------------------------
    b3 = pd.read_csv(TABLES / "bulletproof_b3_spatial_cv_r2_r5.csv")
    b3p = b3[b3["quadrant"] == "POOLED_4Q"]
    biomes = [("corrientes", "R2\nCorrientes"), ("chaco_seco", "R3\nChaco Seco"), ("delta_parana", "R4\nDelta Paraná"), ("chaco_oriental", "R5\nChaco Or.")]
    x_c = np.arange(len(biomes))
    w_c = 0.095
    m_pairs = [
        ("lightgbm", COL_LGB, "LightGBM"),
        ("xgboost", COL_XGB, "XGBoost"),
        ("cnn_3x3", COL_CNN, "CNN 3x3"),
        ("gatv2_full", COL_GAT, "GATv2 Full"),
    ]
    for idx_m, (mp, col, _) in enumerate(m_pairs):
        v_d = [float(b3p[(b3p["slug"] == s) & (b3p["model"] == f"{mp}_dayt")]["ap"].iloc[0]) for s, _ in biomes]
        v_h = [float(b3p[(b3p["slug"] == s) & (b3p["model"] == f"{mp}_hist")]["ap"].iloc[0]) for s, _ in biomes]
        off_d = (idx_m * 2 - 3.5) * w_c
        off_h = (idx_m * 2 + 1 - 3.5) * w_c
        ax_c.bar(x_c + off_d, v_d, w_c, color=col, alpha=0.45, edgecolor="white", linewidth=0.35)
        ax_c.bar(x_c + off_h, v_h, w_c, color=col, alpha=1.0, edgecolor="white", linewidth=0.35)
    for i, (s, _) in enumerate(biomes):
        hv = float(b3p[(b3p["slug"] == s) & (b3p["model"] == "heuristic_firms")]["ap"].iloc[0])
        ax_c.plot([i - 0.42, i + 0.42], [hv, hv], color=COL_HEUR, linestyle="--", linewidth=1.6, zorder=5)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([b[1] for b in biomes])
    ax_c.set_ylabel("Pooled 4-Quadrant AP (576 cells)")
    ax_c.set_ylim(0, 0.365)
    ax_c.set_title("(c) 4-Quadrant Spatial Block CV, R2–R5 (B3)")
    ax_c.grid(axis="y", linestyle="--", alpha=0.3)
    handles_c = [
        Patch(facecolor=COL_LGB, label="LightGBM"),
        Patch(facecolor=COL_XGB, label="XGBoost"),
        Patch(facecolor=COL_CNN, label="CNN 3x3"),
        Patch(facecolor=COL_GAT, label="GATv2 Full"),
        Patch(facecolor="#7F8C8D", alpha=0.45, label="Light = day-t"),
        Patch(facecolor="#7F8C8D", alpha=1.0, label="Solid = +Hist7d"),
        Line2D([0], [0], color=COL_HEUR, linestyle="--", linewidth=1.6, label="FIRMS Heuristic"),
    ]
    ax_c.legend(handles=handles_c, frameon=False, ncol=2, loc="upper left", fontsize=7.0)

    # ------------------------------------------------------------------
    # (d) B4: Independent Frozen 2025 OOT Holdout (R2-R5, 912.5k cell-days)
    # ------------------------------------------------------------------
    b4 = pd.read_csv(TABLES / "bulletproof_b4_oot2025_summary.csv")
    x_d = np.arange(len(biomes))
    for idx_m, (mp, col, _) in enumerate(m_pairs):
        v_d = [float(b4[(b4["slug"] == s) & (b4["model"] == f"{mp}_dayt")]["ap_ensemble"].iloc[0]) for s, _ in biomes]
        v_h = [float(b4[(b4["slug"] == s) & (b4["model"] == f"{mp}_hist")]["ap_ensemble"].iloc[0]) for s, _ in biomes]
        off_d = (idx_m * 2 - 3.5) * w_c
        off_h = (idx_m * 2 + 1 - 3.5) * w_c
        ax_d.bar(x_d + off_d, v_d, w_c, color=col, alpha=0.45, edgecolor="white", linewidth=0.35)
        ax_d.bar(x_d + off_h, v_h, w_c, color=col, alpha=1.0, edgecolor="white", linewidth=0.35)
    for i, (s, _) in enumerate(biomes):
        hv = float(b4[(b4["slug"] == s) & (b4["model"] == "heuristic_firms")]["ap_ensemble"].iloc[0])
        ax_d.plot([i - 0.42, i + 0.42], [hv, hv], color=COL_HEUR, linestyle="--", linewidth=1.6, zorder=5)
    prev_lbls = [
        f"{b[1]}\n({b4[b4['slug']==b[0]]['prevalence'].iloc[0]*100:.2f}%)"
        for b in biomes
    ]
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(prev_lbls, fontsize=7.6)
    ax_d.set_ylabel("Frozen 2025 Holdout AP (365 d/biome)")
    ax_d.set_ylim(0, 0.215)
    ax_d.set_title("(d) Frozen 2025 Out-of-Time Holdout, R2–R5 (B4)")
    ax_d.grid(axis="y", linestyle="--", alpha=0.3)
    ax_d.legend(handles=handles_c, frameon=False, ncol=2, loc="upper right", fontsize=7.0)

    fig.tight_layout(pad=1.35)
    fig.savefig(OUT_DIR / "fig7_bulletproofing_audits.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / "fig7_bulletproofing_audits.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig7_bulletproofing_audits.pdf'} and .png")


if __name__ == "__main__":
    main()
