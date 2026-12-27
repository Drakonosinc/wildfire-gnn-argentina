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
        r"\\noindent\\textbf\{Author Contributions:\}.*?\n\n",
        lambda _: "",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\noindent\\textbf\{Software and Data Availability:\}.*?(?=\n\n\\noindent\\textbf\{Use of Generative AI:\})",
        lambda _: (
            r"\noindent\textbf{Software and Data Availability:} "
            r"\textit{Software name:} \texttt{wildfire\_gnn}. "
            r"\textit{Developer and contact:} Anonymous Author(s) (redacted for double-anonymous review). "
            r"\textit{Year first available:} 2026. "
            r"\textit{Hardware and software requirements:} Python~3.11--3.13; CPU-only for tabular benchmarks, diagnostics, and 9 \texttt{pytest} unit tests; optional CUDA GPU with PyTorch/PyTorch Geometric (\texttt{[gnn]} extra) and optional \texttt{[ingest]} extra for raw R2--R5 ingestion. "
            r"\textit{License and cost:} MIT License (free and open source). "
            r"\textit{Repository:} an anonymized archive is provided as Online Resource~2 (\texttt{ESM\_2.zip}) for double-anonymous peer review; the public repository and Zenodo DOI will be released upon acceptance. "
            r"\textit{Data availability:} All raw datasets are publicly accessible via NASA FIRMS annual country CSV archives (verified accessible without API key or login), Microsoft Planetary Computer STAC (\texttt{modis-64A1-061}, \texttt{nasadem}), and NASA POWER. Regions~2--5 build end-to-end from credential-free open endpoints; Region~1 Drive mirror IDs are redacted in \texttt{ESM\_2.zip} to avoid exposing account metadata."
        ),
        text,
        flags=re.S,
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
        r"{\Large \textbf{Online Resource 1 (Electronic Supplementary Material)}}\\[0.45em]",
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
    lines += [r"\bottomrule\end{tabular}}\caption{FIRMS-only screening matrix (2018--2024) selecting Gran Chaco Seco (R3) and Delta del Paran\'a (R4) as confirmatory biomes, retaining Corrientes (R2) frozen, and documenting Chaco Oriental (R5) as an exploratory high-density stress test.}\end{table}"]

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
    lines += [r"\bottomrule\end{tabular}}\caption{Annual \texttt{high\_ge30} AP breakdown across all 12 biome-years (R2--R5 $\times$ 2022--2024). All 12: Spearman $\rho=0.259$ ($p=0.417$); excl.\ R2-2022 ($n=11$): $\rho=0.036$ ($p=0.916$).}\end{table}"]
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
        r"\end{document}",
    ]

    (MS / "ESM_1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote manuscript/ESM_1.tex")


if __name__ == "__main__":
    build_main_blinded()
    build_esm1()
