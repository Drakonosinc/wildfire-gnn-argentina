"""Generate anonymized main_blinded.tex + CSV-driven ESM_1.tex with exact Table S1..S16 alignment."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
TABLES = ROOT / "results" / "tables"


def build_main_blinded() -> None:
    text = (MS / "main.tex").read_text(encoding="utf-8")

    text = re.sub(
        r"\\hypersetup\{.*?\n\}",
        lambda _: "\\hypersetup{\n  pdftitle={},\n  pdfauthor={},\n  pdfsubject={},\n  pdfkeywords={}\n}",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\author\{.*?\n\}",
        lambda _: "\\author{Anonymous Author(s)}",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\section\*\{Software and data availability\}.*?(?=\\section\*\{CRediT authorship contribution statement\})",
        lambda _: (
            "\\section*{Software and data availability}\n"
            r"\noindent\textbf{Software name:} \texttt{wildfire\_gnn}. "
            r"\textbf{Developer and contact:} Anonymous Author(s) (redacted for double-anonymous review). "
            r"\textbf{Year first available:} 2026. "
            r"\textbf{Availability and license:} MIT License (free and open source). "
            r"\textbf{Repository:} anonymized archive redacted during double-anonymous review; public repository and Release \texttt{v1.3.1} released upon acceptance."
            "\n\n"
        ),
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\section\*\{CRediT authorship contribution statement\}.*?(?=\\section\*\{Declaration of competing interest\})",
        lambda _: "",
        text,
        flags=re.S,
    )
    text = text.replace(r"(\texttt{commit 25d233c})", r"(version-controlled lockfile)")
    text = text.replace(r"\texttt{preregistration\_r3\_r4.yaml} (commit \texttt{25d233c})", r"\texttt{preregistration\_r3\_r4.yaml} (version-controlled)")
    text = re.sub(
        r"\\texttt\{region1\\_data\\_bundle\.zip\} from GitHub Release \\texttt\{v[0-9.]+\} \(\\texttt\{prepare\\_data\.py\}\)",
        lambda _: r"\texttt{region1\_\allowbreak data\_\allowbreak bundle.zip} via \texttt{prepare\_\allowbreak data.py}",
        text,
    )
    (MS / "main_blinded.tex").write_text(text, encoding="utf-8")
    print("Wrote manuscript/main_blinded.tex")


def _esc(s: str) -> str:
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def build_esm1() -> None:
    lines: list[str] = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[margin=1.7cm]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}",
        r"\usepackage[labelfont=bf,labelsep=space]{caption}",
        r"\renewcommand{\figurename}{Fig.}",
        r"\renewcommand{\thefigure}{S\arabic{figure}}",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\hypersetup{pdftitle={},pdfauthor={},pdfsubject={},pdfkeywords={}}",
        r"\setlength{\parskip}{0.38em}",
        r"\setlength{\parindent}{0pt}",
        r"\begin{document}",
        r"\begin{center}",
        r"{\Large \textbf{Supplementary Material}}\\[0.45em]",
        r"{\large A Hypothesis-Locked Multi-Biome Protocol for Fairly Benchmarking Graph Neural Networks, Convolutional Grids, and Gradient-Boosted Trees in Daily Wildfire Forecasting}",
        r"\end{center}",
        r"\vspace{0.4em}",
    ]

    # Section S1 -> Table S1
    scr = pd.read_csv(TABLES / "region3_biome_screening.csv")
    lines += [
        r"\section*{Section S1: Candidate Biome Screening Matrix (Table S1)}",
        r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}\toprule",
        r"Candidate & Active Cells (\%) & Total Det. & WF $\ge$20d & WF $\ge$30d & WF $\ge$40d & Max-Yr Share & D30 (22/23/24) \\ \midrule",
    ]
    for _, r in scr.iterrows():
        mshare = f"{r['wf_max_year_share']*100:.1f}\\%" if pd.notna(r["wf_max_year_share"]) else "---"
        d30 = f"{int(r['d30_2022'])}/{int(r['d30_2023'])}/{int(r['d30_2024'])}"
        lbl = _esc(r["label"])
        if r["candidate_id"] in ("chaco_seco", "delta_parana"):
            lbl = r"\textbf{" + lbl + r"}"
        elif r["candidate_id"] == "chaco_oriental":
            lbl = r"\textit{" + lbl + r" (R5 stress)}"
        lines.append(
            f"{lbl} & {int(r['active_cells_of_625'])} ({r['active_cell_pct']:.1f}\\%) & {int(r['total_detections_2018_2024']):,} & "
            f"{int(r['wf_days_ge20'])} & {int(r['wf_days_ge30'])} & {int(r['wf_days_ge40'])} & {mshare} & {d30} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{FIRMS-only screening matrix (2018--2024) selecting Gran Chaco Seco (R3) and Delta del Paran\'a (R4) as confirmatory biomes, retaining Corrientes (R2) frozen, and documenting Chaco Oriental (R5) as an exploratory high-density stress test. Note: pre-alignment FIRMS screening counts differ slightly from Table~1 lag-aligned panels due to 8-day meteorological warm-up and STAC boundary alignment (R2: 244,081/209 vs.\ 243,319/210; R3: 136,590/117 vs.\ 136,427/117; R4: 187,478/170 vs.\ 187,196/171; R5: 319,619/262 vs.\ 319,379/263).}\end{table}"]

    # Section S2 -> Tables S2..S5 (Global 20-contrast bootstraps for R2..R5)
    lines.append(r"\section*{Section S2: Complete Global Bootstraps and 10-Seed Tests (Tables S2--S5)}")
    for slug, bname in [
        ("corrientes", "R2: Corrientes"),
        ("chaco_seco", "R3: Gran Chaco Seco"),
        ("delta_parana", "R4: Delta del Paran\\'a"),
        ("chaco_oriental", "R5: Chaco Oriental (stress test)"),
    ]:
        df = pd.read_csv(TABLES / f"{slug}_q1_bootstrap_b10000.csv")
        lines += [
            r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}\toprule",
            r"Model A & Model B & $\Delta$AP & 95\% CI (7d) & $p_{7\mathrm{d}}$ & $p_{\mathrm{Holm,7d}}$ & $p_{14\mathrm{d}}$ & $p_{\mathrm{Holm,14d}}$ & $p_t$ (10s) & $p_{\mathrm{Wilcox}}$ \\ \midrule",
        ]
        for _, r in df.iterrows():
            pt = f"{r['paired_t_p']:.4f}" if pd.notna(r["paired_t_p"]) else "---"
            pw = f"{r['wilcoxon_p']:.4f}" if pd.notna(r["wilcoxon_p"]) else "---"
            lines.append(
                f"{_esc(r['model_a'])} & {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & [{r['ci95_low_7d']:+.3f},{r['ci95_high_7d']:+.3f}] & "
                f"{r['p_ap_7d']:.4f} & {r['p_holm_ap_7d']:.4f} & {r['p_ap_14d']:.4f} & {r['p_holm_ap_14d']:.4f} & {pt} & {pw} \\\\"
            )
        lines += [rf"\bottomrule\end{{tabular}}}}\caption{{Global 20-contrast paired inference ($B=10{{,}}000$) for {bname} (walk-forward 2022--2024; 1,096 days).}}\end{{table}}"]

    # Section S3 -> Tables S6..S9 (Ex-ante strata for R2..R5)
    lines.append(r"\section*{Section S3: Ex-Ante Day-$t$ Activity Strata and Threshold Sensitivity (Tables S6--S9)}")
    for slug, bname in [
        ("corrientes", "R2: Corrientes"),
        ("chaco_seco", "R3: Gran Chaco Seco"),
        ("delta_parana", "R4: Delta del Paran\\'a"),
        ("chaco_oriental", "R5: Chaco Oriental"),
    ]:
        df = pd.read_csv(TABLES / f"{slug}_q1_exante_strata.csv")
        piv = df.pivot(index="stratum", columns="model", values="ap")
        meta = df[["stratum", "n_days", "positives"]].drop_duplicates().set_index("stratum")
        order = [s for s in ["quiet_0", "low_1_9", "moderate_10_29", "thresh_ge20", "thresh_ge25", "high_ge30", "thresh_ge40"] if s in piv.index]
        lines += [
            r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccccccc@{}}\toprule",
            r"Stratum & Days & Pos. & Persist.\ 7d & Heuristic & LightGBM & CNN $3\times3$ & GATv2 Full & $\Delta$(GAT$-$LGB) \\ \midrule",
        ]
        for st in order:
            dgl = float(piv.loc[st, "gatv2_full_tuned"] - piv.loc[st, "lightgbm_tuned"])
            lines.append(
                f"{_esc(st)} & {int(meta.loc[st,'n_days'])} & {int(meta.loc[st,'positives']):,} & "
                f"{piv.loc[st,'persistence_7d']:.4f} & {piv.loc[st,'heuristic_firms']:.4f} & {piv.loc[st,'lightgbm_tuned']:.4f} & "
                f"{piv.loc[st,'cnn_3x3_tuned']:.4f} & {piv.loc[st,'gatv2_full_tuned']:.4f} & {dgl:+.4f} \\\\"
            )
        lines += [rf"\bottomrule\end{{tabular}}}}\caption{{Ex-ante day-$t$ FIRMS activity stratification and threshold sensitivity for {bname}.}}\end{{table}}"]

    # Section S4 -> Table S10 (12 biome-years) + Fig S1
    lines.append(r"\section*{Section S4: Per-Year \texttt{high\_ge30} Heterogeneity Across 12 Biome-Years (Table S10, Fig.\ S1)}")
    dens = pd.read_csv(TABLES / "cross_biome_density_correlation.csv")
    lines += [
        r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}\toprule",
        r"Biome & Year & Days & Pos. & Pos./day & LightGBM & CNN $3\times3$ & GATv2 Full & $\Delta$(GAT$-$LGB) \\ \midrule",
    ]
    for _, r in dens.iterrows():
        lines.append(
            f"{_esc(r['slug'])} & {int(r['year'])} & {int(r['n_days'])} & {int(r['positives']):,} & {r['pos_per_day']:.1f} & "
            f"{r['ap_lgb']:.4f} & {r['ap_cnn']:.4f} & {r['ap_gatv2']:.4f} & {r['delta_gat_lgb']:+.4f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Annual \texttt{high\_ge30} AP breakdown across all 12 biome-years (R2--R5 $\times$ 2022--2024). All 12: Spearman $\rho=0.259$ ($p=0.417$); excl.\ R2-2022 ($n=11$): $\rho=0.036$ ($p=0.915$).}\end{table}"]
    lines += [
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=\textwidth]{../results/figures/q1/figS1_per_year_heterogeneity.pdf}",
        r"\caption{Per-year (2022--2024) \texttt{high\_ge30} AP across R2--R5 (a--d) and burn density versus $\Delta$AP (GATv2 Full minus LightGBM Tuned) across all 12 biome-years (e)}\end{figure}",
    ]

    # Section S5 -> Table S11 (R1 OOT)
    lines.append(r"\section*{Section S5: Region 1 Frozen 2025--2026 Holdout Bootstrap (Table S11)}")
    oot_b = pd.read_csv(TABLES / "region1_q1_oot_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccc@{}}\toprule",
        r"Window & Model A & Model B & $\Delta$AP & $p_{\mathrm{Holm,7d}}$ & $p_{\mathrm{Holm,14d}}$ & Hits$_A$ & Hits$_B$ & $p_{\mathrm{Holm,P10,7d}}$ & $p_{\mathrm{Holm,P10,14d}}$ \\ \midrule",
    ]
    for _, r in oot_b.iterrows():
        lines.append(
            f"{_esc(r['window'])} & {_esc(r['model_a'])} & {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
            f"{r['p_holm_ap_7d']:.4f} & {r['p_holm_ap_14d']:.4f} & {int(r['hits_at_10_a'])} & {int(r['hits_at_10_b'])} & "
            f"{r['p_holm_p10_7d']:.4f} & {r['p_holm_p10_14d']:.4f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Region~1 frozen out-of-time holdout paired bootstrap ($B=10{,}000$) comparing full 540-day and FIRMS-covered 511-day windows.}\end{table}"]

    # Section S6 -> Table S12 (5-Biome full_35_hist bootstrap)
    lines.append(r"\section*{Section S6: Five-Biome Operational 7-Day FIRMS History Bootstrap (Table S12)}")
    fhb = pd.read_csv(TABLES / "firms_hist_all5_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllcccccc@{}}\toprule",
        r"Biome & Model A & Model B & $\Delta$AP & $p_{7\mathrm{d}}$ & $p_{\mathrm{Holm,7d}}$ & $p_{14\mathrm{d}}$ & $p_{\mathrm{Holm,14d}}$ & $p_t$ (shared) \\ \midrule",
    ]
    for _, r in fhb.iterrows():
        pt = f"{r['paired_t_p']:.2e}" if pd.notna(r["paired_t_p"]) else "---"
        lines.append(
            f"{_esc(r['slug'])} & {_esc(r['model_a'])} & {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
            f"{r['p_ap_7d']:.4f} & {r['p_holm_ap_7d']:.4f} & {r['p_ap_14d']:.4f} & {r['p_holm_ap_14d']:.4f} & {pt} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Per-biome 12-contrast paired bootstrap ($m=12$ per biome; 60 contrasts total across 5 biomes; $B=10{,}000$, BLAS-vectorized exact circular moving blocks) for the exploratory operational 7-day FIRMS history experiment (\texttt{full\_35\_hist}). All 20 \texttt{hist} vs.\ \texttt{full\_35} lifts attain the per-biome Holm floor $p_{\mathrm{Holm}}=0.0012$ ($\le0.006$ under global $m=60$ Holm correction); persistence contrasts in R1 and R4 are non-significant ($p_{\mathrm{Holm}}=0.21$--$1.00$).}\end{table}"]

    # Section S7 -> Tables S13..S16 + Fig S2
    lines.append(r"\section*{Section S7: Calibration, Seed Instability, Spatial CV, and Zero-Shot Transfer (Tables S13--S16, Fig.\ S2)}")

    # Table S13: Full 5-biome ROC-AUC / Brier / ECE (+ raw pre-Platt Brier/ECE for R1)
    m5 = pd.read_csv(TABLES / "five_biome_master_summary.csv")
    am = pd.read_csv(TABLES / "all_models_summary.csv")
    raw_map = {
        "heuristic_firms": "heuristic_firms",
        "lightgbm_tuned": "lightgbm_full_35",
        "xgboost_tuned": "xgboost_full_35",
        "mlp_tuned": "mlp:full_35",
        "gatv2_full_tuned": "gatv2_full:full_35",
    }
    am_idx = am.set_index("model_id")
    key_m = ["fwi_raw", "heuristic_firms", "lightgbm_tuned", "xgboost_tuned", "mlp_tuned", "cnn_3x3_tuned", "gatv2_full_tuned", "persistence_7d"]
    sub_m5 = m5[m5["model_canonical"].isin(key_m)].copy()
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccc@{}}\toprule",
        r"Biome & Model & AP (Ens.) & ROC-AUC & P@10 (\%) & Brier$_{\mathrm{raw}}$ & ECE$_{\mathrm{raw}}$ & Brier & ECE$_{15}$ \\ \midrule",
    ]
    for _, r in sub_m5.iterrows():
        b_raw_s, e_raw_s = "---", "---"
        if r["biome"] == "region1_cordoba" and r["model_canonical"] in raw_map:
            mid = raw_map[r["model_canonical"]]
            if mid in am_idx.index:
                b_raw_s = f"{am_idx.loc[mid, 'brier_raw']:.5f}"
                e_raw_s = f"{am_idx.loc[mid, 'ece_raw']:.5f}"
                if r["model_canonical"] == "gatv2_full_tuned":
                    e_raw_s += r"$^{\dagger}$"
        lines.append(
            f"{_esc(r['biome'])} & {_esc(r['model_canonical'])} & {r['ap_ensemble']:.4f} & {r['roc_auc']:.4f} & "
            f"{r['p_at_10']*100:.2f} & {b_raw_s} & {e_raw_s} & {r['brier']:.5f} & {r['ece_15']:.5f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Ensemble discrimination and probability calibration metrics (ROC-AUC, Brier score, and 15-bin ECE; Platt-calibrated for neural models) across all five biomes (WF 2022--2024). Region~1 pre-Platt raw values (\texttt{Brier}$_{\mathrm{raw}}$, \texttt{ECE}$_{\mathrm{raw}}$) come from \texttt{all\_models\_summary.csv}; $^{\dagger}$indicates the canonical \texttt{batch\_size=16} GATv2 Full run (AP $=0.1671$, raw ECE $0.11708 \to$ Platt ECE $0.00028$).}\end{table}"]

    # Table S14: 120-Triplet 3-seed instability
    trip = pd.read_csv(TABLES / "seed_triplet_instability.csv")
    lines += [
        r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}\toprule",
        r"Biome & 10-Seed Diff & SD (Full) & SD (Topo) & Triplet Min & Triplet Max & $\% \ge +0.005$ & $\% \le -0.005$ \\ \midrule",
    ]
    for _, r in trip.iterrows():
        lines.append(
            f"{_esc(r['slug'])} & {r['full_10seed_mean_diff']:+.4f} & {r['full_10seed_sd_full']:.4f} & {r['full_10seed_sd_topo']:.4f} & "
            f"{r['triplet_min']:+.4f} & {r['triplet_max']:+.4f} & {r['pct_ge_pos_005']:.1f}\\% & {r['pct_le_neg_005']:.1f}\\% \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Exhaustive $\binom{10}{3}=120$ 3-seed triplet instability audit of $\mathrm{AP}(\text{GATv2 Full}) - \mathrm{AP}(\text{GATv2 Topo-Only})$ across R2--R5.}\end{table}"]

    # Table S15: 4-Quadrant Spatial Block CV (R1)
    sp = pd.read_csv(TABLES / "spatial_block_holdout.csv")
    sp_piv = sp.pivot(index="display_name", columns="quadrant", values="ap")
    sp_piv["Mean"] = sp_piv.mean(axis=1)
    sp_piv = sp_piv.sort_values("Mean", ascending=False)
    lines += [
        r"\begin{table}[H]\centering\begin{tabular}{@{}lccccc@{}}\toprule",
        r"Model (R1) & Q0 & Q1 & Q2 & Q3 & Mean \\ \midrule",
    ]
    for nm, r in sp_piv.iterrows():
        lines.append(f"{_esc(nm)} & {r['Q0']:.4f} & {r['Q1']:.4f} & {r['Q2']:.4f} & {r['Q3']:.4f} & {r['Mean']:.4f} \\\\")
    lines += [r"\bottomrule\end{tabular}\caption{Region~1 4-quadrant spatial block cross-validation AP (49-node central cross-buffer excluded; 144 nodes per quadrant).}\end{table}"]

    # Table S16: Zero-Shot R1 -> R2
    zs = pd.read_csv(TABLES / "cross_biome_zeroshot_summary.csv").sort_values("ap_ensemble", ascending=False)
    lines += [
        r"\begin{table}[H]\centering\begin{tabular}{@{}lccc@{}}\toprule",
        r"Model (Trained on R1 $\to$ Evaluated on R2) & AP (Ens.) & ROC-AUC & P@10 (\%) \\ \midrule",
    ]
    for _, r in zs.iterrows():
        lines.append(f"{_esc(r['display_name'])} & {r['ap_ensemble']:.4f} & {r['roc_auc']:.4f} & {r['p_at_10']*100:.2f} \\\\")
    lines += [r"\bottomrule\end{tabular}\caption{Zero-shot cross-biome transfer (models trained strictly on R1 C\'ordoba--San Luis and evaluated on R2 Corrientes).}\end{table}"]

    lines += [
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=\textwidth]{../results/figures/q1/figS2_spatial_cv_and_zeroshot.pdf}",
        r"\caption{Region~1 4-quadrant spatial block CV (a) and cross-biome zero-shot transfer from R1 C\'ordoba--San Luis to R2 Corrientes (b)}\end{figure}",
    ]

    # Section S8 -> Tables S17..S25 + Fig. S3 (Bulletproofing Audits B1-B5)
    lines.append(r"\section*{Section S8: Data Quality, Sensor Independence, Temporal Alignment, Spatial CV, Frozen 2025 OOT, and Sentinel-2 L2A dNBR Audits (Tables S17--S25, Fig.~S3)}")

    # Table S17: B1a v2 pixel-joint MCD64A1 QA/Uncertainty (bits 0-3 + <=1d, <=2d, <=3d)
    qa_a = pd.read_csv(TABLES / "bulletproof_b1_mcd64a1_qa_audit.csv")
    qa_b = pd.read_csv(TABLES / "bulletproof_b1_qa_filtered_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc|ccccc@{}}\toprule",
        r"Biome & Burned CD & QA-Valid & Invalid & $\le 1\mathrm{d}$ & $\le 2\mathrm{d}$ & $\le 3\mathrm{d}$ & $>5\mathrm{d}$ & Px Total & Px Valid & Px Inv. & Bit-2 & Bit-3 \\ \midrule",
    ]
    for _, r in qa_a.iterrows():
        lines.append(
            f"{_esc(r['slug'])} & {int(r['total_burned_cell_days']):,} & {int(r['qa_valid_burned']):,} & {int(r['qa_invalid_burned'])} & "
            f"{int(r['unc_le_1d']):,} & {int(r['unc_le_2d']):,} & {int(r['unc_le_3d']):,} & {int(r['unc_gt_5d']):,} & "
            f"{int(r['total_burned_pixels']):,} & {int(r['qa_valid_pixels']):,} & {int(r['qa_invalid_pixels'])} & "
            f"{int(r['qa_bit2_shortened_period_pixels'])} & {int(r['qa_bit3_relabelled_pixels']):,} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\\[0.5em]\resizebox{\textwidth}{!}{%",
              r"\begin{tabular}{@{}llllcccc@{}}\toprule",
              r"Threshold & Biome & Model A & Model B & $\Delta$AP & $p_{\mathrm{Holm,7d}}$ & $p_{\mathrm{Holm,14d}}$ & $p_t$ (5s) \\ \midrule"]
    for _, r in qa_b.iterrows():
        pt = f"{r['paired_t_p']:.4f}" if pd.notna(r["paired_t_p"]) else "---"
        lines.append(
            f"{_esc(r['tag'].replace('qa_valid_',''))} & {_esc(r['biome'])} & {_esc(r['model_a'])} & {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
            f"{r['p_holm_ap_7d']:.4f} & {r['p_holm_ap_14d']:.4f} & {pt} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B1a (v2 joint pixel-level aggregation): MODIS MCD64A1 \texttt{QA} bits 0--3 and \texttt{Burn\_Date\_Uncertainty} counts (top: cell-days and 500\,m pixels; Bit-2 = shortened period, Bit-3 = contextual relabelling) and multi-threshold ($\le 1\mathrm{d}$, $\le 2\mathrm{d}$, $\le 3\mathrm{d}$) paired $B=10{,}000$ bootstrap (bottom; 5 shared seeds, WF 2022--2024). Top-panel counts span the raw 2018-01-01--2024-12-31 calendar window ($2{,}557$ days), whereas Table~1 and the bottom-panel models use the lag-aligned 2018-01-09--2024-12-31 panel ($2{,}549$ days after the 8-day meteorological lag warm-up, accounting for $+133$ R2 and $+27$ R4 warm-up cell-days).}\end{table}"]

    # Table S18: B1b VIIRS-Only (zero-MODIS)
    vo_s = pd.read_csv(TABLES / "bulletproof_b1_viirs_only_summary.csv")
    vo_b = pd.read_csv(TABLES / "bulletproof_b1_viirs_only_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccc|lllccc@{}}\toprule",
        r"Biome & Model & AP & ROC & P@10\% & & Biome & Contrast & $\Delta$AP & $p_{\mathrm{Holm,7d}}$ & $p_{\mathrm{Holm,14d}}$ & $p_t$ \\ \midrule",
    ]
    vo_s_sub = vo_s[vo_s["model"] != "persistence_7d"].reset_index(drop=True)
    vo_b_sub = vo_b.reset_index(drop=True)
    n_rows = max(len(vo_s_sub), len(vo_b_sub))
    for i in range(n_rows):
        left = " &  &  &  &  & "
        right = " &  &  &  &  & "
        if i < len(vo_s_sub):
            r = vo_s_sub.iloc[i]
            left = f"{_esc(r['biome'])} & {_esc(r['model'])} & {r['ap_ensemble']:.4f} & {r['roc_auc']:.4f} & {r['p_at_10']*100:.2f} & "
        if i < len(vo_b_sub):
            r = vo_b_sub.iloc[i]
            pt = f"{r['paired_t_p']:.4f}" if pd.notna(r["paired_t_p"]) else "---"
            right = f"{_esc(r['biome'])} & {_esc(r['model_a'])} vs.\\ {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & {r['p_holm_ap_7d']:.4f} & {r['p_holm_ap_14d']:.4f} & {pt}"
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B1b: Strictly VIIRS-only (zero-MODIS) predictors across R1, R2, and R4 (5 shared seeds, WF 2022--2024; $B=10{,}000$).}\end{table}"]

    # Table S19: B2a NASA POWER UTC vs LST
    p_diff = pd.read_csv(TABLES / "bulletproof_b2_power_utc_diff.csv")
    p_sum = pd.read_csv(TABLES / "bulletproof_b2_power_utc_summary.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcc|llccc@{}}\toprule",
        r"Biome & Variable & $r$ (LST vs.\ UTC) & MAE & Biome & Model (POWER UTC) & AP & ROC & P@10\% \\ \midrule",
    ]
    n_rows = max(len(p_diff), len(p_sum))
    for i in range(n_rows):
        left = " &  &  & "
        right = " &  &  &  & "
        if i < len(p_diff):
            r = p_diff.iloc[i]
            left = f"{_esc(r['slug'])} & {_esc(r['variable'])} & {r['pearson_r_lst_vs_utc']:.4f} & {r['mae_lst_vs_utc']:.4f}"
        if i < len(p_sum):
            r = p_sum.iloc[i]
            right = f"{_esc(r['biome'])} & {_esc(r['model'])} & {r['ap_ensemble']:.4f} & {r['roc_auc']:.4f} & {r['p_at_10']*100:.2f}"
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B2a: NASA POWER daily \texttt{time-standard=UTC} vs.\ LST agreement (left) and retrained ensemble AP/ROC/P@10 under UTC-aligned meteorology (right; 5 shared seeds, WF 2022--2024).}\end{table}"]

    # Table S20: B2b R1 Causal-Met UTC Cutoff Control
    b2c = pd.read_csv(TABLES / "bulletproof_b2_utc_cutoff_causal_met.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\begin{tabular}{@{}lclcccc@{}}\toprule",
        r"Cutoff (UTC) & Det. & Met.\ Mode & Model & AP (Ens.) & ROC-AUC & Hits@10 \\ \midrule",
    ]
    for _, r in b2c.iterrows():
        lines.append(
            f"{int(r['cutoff_utc']):04d} & {int(r['detections_matched']):,} & {_esc(r['met_mode'])} & {_esc(r['model'])} & "
            f"{r['ap_ensemble']:.4f} & {r['roc_auc']:.4f} & {int(r['hits_at_10'])} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}\caption{Audit B2b: Region~1 intra-day UTC FIRMS cutoff control comparing \texttt{full\_35} (with day-$t$ \texttt{lag-0} weather) against strictly causal 30-feature models dropping day-$t$ \texttt{lag-0} meteorology (3 shared seeds, WF 2022--2024).}\end{table}"]

    # Table S21: B3 4-Quadrant Spatial Block CV (R2-R5)
    b3 = pd.read_csv(TABLES / "bulletproof_b3_spatial_cv_r2_r5.csv")
    b3p = b3[b3["quadrant"] == "POOLED_4Q"]
    piv_b3 = b3p.pivot(index="slug", columns="model", values="ap").loc[["corrientes", "chaco_seco", "delta_parana", "chaco_oriental"]]
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccccc@{}}\toprule",
        r"Biome & Heuristic & LGB day-$t$ & LGB +Hist7d & XGB day-$t$ & XGB +Hist7d & CNN day-$t$ & CNN +Hist7d & GAT day-$t$ & GAT +Hist7d \\ \midrule",
    ]
    for sl, r in piv_b3.iterrows():
        lines.append(
            f"{_esc(sl)} & {r['heuristic_firms']:.4f} & {r['lightgbm_dayt']:.4f} & {r['lightgbm_hist']:.4f} & "
            f"{r['xgboost_dayt']:.4f} & {r['xgboost_hist']:.4f} & {r['cnn_3x3_dayt']:.4f} & {r['cnn_3x3_hist']:.4f} & "
            f"{r['gatv2_full_dayt']:.4f} & {r['gatv2_full_hist']:.4f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B3: 4-quadrant buffered spatial block CV (\texttt{POOLED\_4Q}, 576 unseen-quadrant cells $\times$ 1,096 days; 49-cell central buffer excluded; 3 shared seeds).}\end{table}"]

    # Table S22: B4 Exploratory Frozen 2025 OOT Global (R2-R5, m=8 & m=32 Holm + 95% CIs)
    b4s = pd.read_csv(TABLES / "bulletproof_b4_oot2025_summary.csv")
    b4b = pd.read_csv(TABLES / "bulletproof_b4_oot2025_bootstrap.csv")
    slug_order = ["corrientes", "chaco_seco", "delta_parana", "chaco_oriental"]
    pos_map = b4s.groupby("slug")["positives"].first().to_dict()
    mod_order = ["fwi_raw", "heuristic_firms", "persistence_7d", "lightgbm_dayt", "lightgbm_hist",
                 "xgboost_dayt", "xgboost_hist", "cnn_3x3_dayt", "cnn_3x3_hist", "gatv2_full_dayt", "gatv2_full_hist"]
    b4_idx = b4s.set_index(["model", "slug"])
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l|ccc|ccc|ccc|ccc@{}}\toprule",
        (
            r"Model & "
            + f"\\multicolumn{{3}}{{c|}}{{R2 Corrientes ({int(pos_map['corrientes']):,} pos.)}} & "
            + f"\\multicolumn{{3}}{{c|}}{{R3 Chaco Seco ({int(pos_map['chaco_seco']):,} pos.)}} & "
            + f"\\multicolumn{{3}}{{c|}}{{R4 Delta ({int(pos_map['delta_parana']):,} pos.)}} & "
            + f"\\multicolumn{{3}}{{c}}{{R5 Chaco Or.\\ ({int(pos_map['chaco_oriental']):,} pos.)}} \\\\"
        ),
        r" & AP & ROC & Hits & AP & ROC & Hits & AP & ROC & Hits & AP & ROC & Hits \\ \midrule",
    ]
    for m in mod_order:
        cells = [_esc(m)]
        for sl in slug_order:
            r = b4_idx.loc[(m, sl)]
            cells += [f"{r['ap_ensemble']:.4f}", f"{r['roc_auc']:.4f}", f"{int(r['hits_at_10'])}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}}\\[0.5em]\resizebox{\textwidth}{!}{%",
              r"\begin{tabular}{@{}llcccccc@{}}\toprule",
              r"Biome & Contrast & $\Delta$AP & 95\% CI (7d) & $p_{\mathrm{Holm8}}$ (7d/14d) & $p_{\mathrm{Holm32}}$ (7d/14d) & $p_{\mathrm{P10,7d}}$ & $p_t$ \\ \midrule"]
    for _, r in b4b.iterrows():
        pt = f"{r['paired_t_p']:.4f}" if pd.notna(r["paired_t_p"]) else "---"
        lines.append(
            f"{_esc(r['slug'])} & {_esc(r['model_a'])} vs.\\ {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
            f"[{r['ci95_low_7d']:+.4f}, {r['ci95_high_7d']:+.4f}] & {r['p_holm_ap_7d']:.4f}/{r['p_holm_ap_14d']:.4f} & "
            f"{r['p_holm_global32_ap_7d']:.4f}/{r['p_holm_global32_ap_14d']:.4f} & {r['p_p10_7d']:.4f} & {pt} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B4: Exploratory frozen 2025 out-of-time holdout across R2--R5 (365 days/biome; $912{,}500$ new cell-days; 5 shared seeds; $B=10{,}000$ whole-day circular block bootstrap), showing pivoted model metrics (top) and both per-biome ($m=8$) and global cross-biome ($m=32$) Holm--Bonferroni corrections (bottom).}\end{table}"]

    # Table S23: B4 high_ge30 2025 Stratum + Full-Calendar B=10,000 Bootstrap
    b4h = pd.read_csv(TABLES / "bulletproof_b4_oot2025_high30.csv")
    b4hb = pd.read_csv(TABLES / "bulletproof_b4_oot2025_high30_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lclcc|llcccccc@{}}\toprule",
        r"Biome (d/pos) & Model & AP & Hits & & Biome & Contrast & $\Delta$AP & 95\% CI (7d) & $p_{\mathrm{Holm8}}$ & $p_{\mathrm{Holm32}}$ (7d/14d) & Valid (7d/14d) & $p_{\mathrm{P10}}$ \\ \midrule",
    ]
    b4h_r = b4h.reset_index(drop=True)
    b4hb_r = b4hb.reset_index(drop=True)
    n_rows = max(len(b4h_r), len(b4hb_r))
    for i in range(n_rows):
        left = " &  &  &  & "
        right = " &  &  &  &  &  &  & "
        if i < len(b4h_r):
            r = b4h_r.iloc[i]
            left = f"{_esc(r['slug'])} ({int(r['n_days'])}/{int(r['positives'])}) & {_esc(r['model'])} & {r['ap_ensemble']:.4f} & {int(r['hits_at_10'])} & "
        if i < len(b4hb_r):
            r = b4hb_r.iloc[i]
            right = (
                f"{_esc(r['slug'])} & {_esc(r['model_a'])} vs.\\ {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
                f"[{r['ci95_low_7d']:+.3f},{r['ci95_high_7d']:+.3f}] & {r['p_holm_ap_7d']:.4f} & "
                f"{r['p_holm_global32_ap_7d']:.4f}/{r['p_holm_global32_ap_14d']:.4f} & "
                f"{int(r['n_valid_boot_7d'])}/{int(r['n_valid_boot_14d'])} & {r['p_p10_7d']:.4f}"
            )
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B4 \texttt{high\_ge30} stratum ($\ge 30$ active FIRMS cells on day $t$) in the exploratory frozen 2025 holdout across R2--R5 using \textbf{full-calendar circular block bootstrapping} ($B=10{,}000$; 7d and 14d contiguous calendar blocks with stratum masking applied inside each block to prevent calendar compression). Valid replicates reflect draws containing $\ge1$ stratum positive; note small sample sizes in R3 (41~days, 56~positives) and R4 (50~days, 14~positives).}\end{table}"]

    # Table S24: B4 2025 QA v2 Pixel Audit & QA-Harmonized Evaluation (R2-R5 + R2/R4 QA-TrEv)
    qa25_a = pd.read_csv(TABLES / "bulletproof_b4_oot2025_qa_audit.csv")
    qa25_b = pd.read_csv(TABLES / "bulletproof_b4_oot2025_qa_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc|ccccc@{}}\toprule",
        r"Biome (2025) & Burned CD & QA-Valid & Invalid & $\le 1\mathrm{d}$ & $\le 2\mathrm{d}$ & $\le 3\mathrm{d}$ & $>5\mathrm{d}$ & Px Total & Px Valid & Px Inv. & Bit-2 & Bit-3 \\ \midrule",
    ]
    for _, r in qa25_a.iterrows():
        lines.append(
            f"{_esc(r['slug'])} & {int(r['total_burned_cell_days']):,} & {int(r['qa_valid_burned']):,} & {int(r['qa_invalid_burned'])} & "
            f"{int(r['unc_le_1d']):,} & {int(r['unc_le_2d']):,} & {int(r['unc_le_3d']):,} & {int(r['unc_gt_5d']):,} & "
            f"{int(r['total_burned_pixels']):,} & {int(r['qa_valid_pixels']):,} & {int(r['qa_invalid_pixels'])} & "
            f"{int(r['qa_bit2_shortened_period_pixels'])} & {int(r['qa_bit3_relabelled_pixels']):,} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\\[0.5em]\resizebox{\textwidth}{!}{%",
              r"\begin{tabular}{@{}lllcccc@{}}\toprule",
              r"Protocol & Biome & Contrast & $\Delta$AP & 95\% CI (7d) & $p_{\mathrm{Holm,loc}}$ (7d/14d) & $p_{\mathrm{Holm,glob}}$ (7d/14d) \\ \midrule"]
    for _, r in qa25_b.iterrows():
        lines.append(
            f"{_esc(r['tag'].replace('_unc_le3d',''))} & {_esc(r['slug'])} & {_esc(r['model_a'])} vs.\\ {_esc(r['model_b'])} & "
            f"{r['delta_ap']:+.4f} & [{r['ci95_low_7d']:+.4f},{r['ci95_high_7d']:+.4f}] & "
            f"{r['p_holm_ap_7d']:.4f}/{r['p_holm_ap_14d']:.4f} & {r['p_holm_global32_ap_7d']:.4f}/{r['p_holm_global32_ap_14d']:.4f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Audit B4 QA harmonization: 2025 pixel-level joint MCD64A1 \texttt{QA} bits 0--3 and uncertainty audit across R2--R5 (top) and paired $B=10{,}000$ bootstrap for QA-evaluated 2025 targets (\texttt{qa\_eval\_only}, $m_{\mathrm{glob}}=32$) and end-to-end QA-retrained R2/R4 pipelines (\texttt{qa\_train\_and\_eval}, $m_{\mathrm{glob}}=16$; bottom).}\end{table}"]

    # Table S25 + Fig. S3: B5 v1.3.1 External Optical Evaluation (Ex-Ante VIIRS + Dual SCL + 5x5 Spatial Blocks)
    b5_a = pd.read_csv(TABLES / "bulletproof_b5_sentinel2_agreement.csv")
    b5_m = pd.read_csv(TABLES / "bulletproof_b5_sentinel2_refined_models.csv")
    b5_b = pd.read_csv(TABLES / "bulletproof_b5_sentinel2_refined_bootstrap.csv")
    lines += [
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccccccc@{}}\toprule",
        r"Biome & SCL & Episode & VIIRS & Valid & MCD & $\mathrm{S2}_{0.15}$ & $\mathrm{S2}_{0.35}$ & $\mathrm{F1}_{0.35}$ & AUC($\mathrm{p95}$) & Med.\ B & Med.\ U & MW $p$ \\ \midrule",
    ]
    for _, r in b5_a.iterrows():
        scl_lbl = r"\{4,5\}" if r["scl_mode"] == "scl45" else r"\{4,5,7\}"
        lines.append(
            f"{_esc(r['slug'])} & {scl_lbl} & {_esc(r['episode'])} & {int(r['viirs_detections']):,} & {int(r['n_valid_cells'])} & "
            f"{int(r['mcd_burned_cells'])} & {int(r['s2_burned_015'])} & {int(r['s2_burned_p95_035'])} & {r['f1_035']:.3f} & "
            f"{r['roc_auc_dnbr_p95_vs_mcd']:.3f} & {r['median_dnbr_p95_burned']:.3f} & {r['median_dnbr_p95_unburned']:.3f} & {r['mannwhitney_p']:.2e} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\\[0.5em]\resizebox{\textwidth}{!}{%",
              r"\begin{tabular}{@{}lllccccc|llcc@{}}\toprule",
              r"Biome & Subset & Model & $\rho$ & $\mathrm{AP}_{0.35}$ & $\mathrm{ROC}_{0.35}$ & $\mathrm{AP}_{0.40}$ & $\mathrm{AP}_{\mathrm{MCD}}$ & Target & Contrast & $\Delta$AP [95\% CI] & $p_{\mathrm{Holm}}$ \\ \midrule"]
    b5_m_show = b5_m[(b5_m["scl_mode"] == "scl45") & (b5_m["subset"].isin(["POOLED_3EP", "EP_2022_08", "EP_2023_01"]))].reset_index(drop=True)
    b5_b_r2 = b5_b[(b5_b["scl_mode"] == "scl45") & (b5_b["slug"] == "corrientes") & (b5_b["subset"] == "POOLED_3EP") & (b5_b["target"] == "s2_p95_ge_035")]
    b5_b_r4a = b5_b[(b5_b["scl_mode"] == "scl45") & (b5_b["slug"] == "delta_parana") & (b5_b["subset"] == "EP_2022_08") & (b5_b["target"] == "s2_p95_ge_040")]
    b5_b_r4b = b5_b[(b5_b["scl_mode"] == "scl45") & (b5_b["slug"] == "delta_parana") & (b5_b["subset"] == "EP_2023_01") & (b5_b["target"] == "s2_p95_ge_040")]
    b5_b_show = pd.concat([b5_b_r2, b5_b_r4a, b5_b_r4b], ignore_index=True)
    n_rows = max(len(b5_m_show), len(b5_b_show))
    for i in range(n_rows):
        left = " &  &  &  &  &  &  & "
        right = " &  &  & "
        if i < len(b5_m_show):
            r = b5_m_show.iloc[i]
            left = (
                f"{_esc(r['slug'])} & {_esc(r['subset'])} & {_esc(r['model'])} & {r['spearman_dnbr_p95']:.3f} & "
                f"{r['ap_s2_p95_ge_035']:.4f} & {r['roc_s2_p95_ge_035']:.4f} & {r['ap_s2_p95_ge_040']:.4f} & {r['ap_mcd_ep']:.4f}"
            )
        if i < len(b5_b_show):
            r = b5_b_show.iloc[i]
            tgt_s = f"{_esc(r['slug'][:2].upper())}:{_esc(r['subset'].replace('POOLED_3EP','P3').replace('EP_',''))}:{_esc(r['target'].replace('s2_p95_ge_',''))}"
            right = (
                f"{tgt_s} & {_esc(r['model_a'])} vs.\\ {_esc(r['model_b'])} & "
                f"{r['delta_ap']:+.4f} [{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] & {r['p_holm_ap']:.4f}"
            )
        lines.append(f"{left} & {right} \\\\")
    lines += [
        r"\bottomrule\end{tabular}}\caption{Audit B5 (v1.3.1): Exploratory external optical evaluation using uncalibrated Sentinel-2 L2A $\mathrm{dNBR}_{\mathrm{p95}}$ spectral-change targets across \textbf{ex-ante VIIRS-selected} top-3 months (2022--2024; zero MCD64A1 selection bias; deterministic cloud-cover/ID scene ordering). Top: Dual Scene Classification Layer comparison (\texttt{SCL}~$\{4,5\}$ strict vs.\ $\{4,5,7\}$ including unclassified/low-probability cloud) against MCD64A1; $\mathrm{S2}_{0.15}$/$\mathrm{S2}_{0.35}$ = cells with $\mathrm{dNBR}_{\mathrm{p95}}\ge 0.15/0.35$, $\mathrm{F1}_{0.35}$ = F1 vs.\ MCD64A1 at $\ge 0.35$, Med.\ B / Med.\ U = median $\mathrm{dNBR}_{\mathrm{p95}}$ in MCD64A1-burned / unburned cells, and MW $p$ = one-sided Mann--Whitney $p$. Bottom: 5-seed VIIRS-only models (trained on MCD64A1) evaluated externally under strict \texttt{SCL}~$\{4,5\}$ using \textbf{$5\times 5$ spatial macro-block cluster bootstrap} ($25$ blocks shared across pooled episodes; $B=10{,}000$; $m=8$ Holm; handles spatial/repeated-location correlation but cannot separately estimate region-wide monthly shocks from 3 episodes); $\mathrm{AP}_{\mathrm{MCD}}$ = episode AP vs.\ MCD64A1. Sensitivity checks: \texttt{SCL}~$\{4,5,7\}$ matches within $|\Delta\mathrm{AP}|\le 0.0026$ (R2) and $\le 0.0075$ (R4); replacing $1-\prod_t(1-p_t)$ with the peak daily risk score $\max_t p_t$ (not an equivalent monthly cumulative probability; \texttt{bulletproof\_b5\_sentinel2\_agg\_sensitivity\_*.csv}) preserves R2 \texttt{+Hist7d} lifts for LGB/XGB/CNN ($p_{\mathrm{Holm}}=0.0008$), renders GATv2+\texttt{hist} vs.\ LGB+\texttt{hist} non-significant ($p_{\mathrm{Holm}}=0.134$), and keeps CNN+\texttt{hist} $\approx$ GATv2+\texttt{hist} ($p_{\mathrm{Holm}}=0.691$).}\end{table}",
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=0.73\textwidth]{../results/figures/q1/figS3_sentinel2_dnbr_validation.pdf}",
        r"\caption{Audit B5: External Sentinel-2 L2A $\mathrm{dNBR}_{\mathrm{p95}}$ evaluation across ex-ante VIIRS-selected episodes in R2 Corrientes and R4 Delta del Paran\'a. (a) Cell median $\mathrm{dNBR}_{\mathrm{p95}}$ burned vs.\ unburned separation (\texttt{SCL}~$\{4,5\}$) with ROC-AUC shown for both \texttt{SCL}~$\{4,5\}/\{4,5,7\}$. (b) Episode-level AP of VIIRS-only models (trained on MCD64A1) evaluated externally against Sentinel-2 $\mathrm{dNBR}_{\mathrm{p95}}$ targets ($\ge 0.35$ and $\ge 0.40$) under strict \texttt{SCL}~$\{4,5\}$ with $5\times 5$ spatial-block cluster bootstrap annotations}\end{figure}",
    ]

    lines.append(r"\end{document}")

    (MS / "ESM_1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote manuscript/ESM_1.tex")


if __name__ == "__main__":
    build_main_blinded()
    build_esm1()
