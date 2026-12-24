"""Generate anonymized main_blinded.tex + CSV-driven ESM_1.tex from exact results/tables/."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
TABLES = ROOT / "results" / "tables"


def build_main_blinded() -> None:
    text = (MS / "main.tex").read_text(encoding="utf-8")

    # Strip PDF author/title metadata (match full multi-line block)
    text = re.sub(
        r"\\hypersetup\{.*?\n\}",
        lambda _: "\\hypersetup{\n  pdftitle={},\n  pdfauthor={},\n  pdfsubject={},\n  pdfkeywords={}\n}",
        text,
        flags=re.S,
    )
    # Replace author block
    text = re.sub(
        r"\\author\{.*?\n\}",
        lambda _: "\\author{Anonymous Author(s)}",
        text,
        flags=re.S,
    )
    # Strip Author Contributions line
    text = re.sub(
        r"\\noindent\\textbf\{Author Contributions:\}.*?\n\n",
        lambda _: "",
        text,
        flags=re.S,
    )
    # Anonymize Data and Code Availability URL
    text = text.replace(
        r"\href{https://github.com/Drakonosinc/wildfire-gnn-argentina}{https://github.com/Drakonosinc/wildfire-gnn-argentina} (archive and compact Region~1 arrays prepared for public Zenodo release upon publication)",
        "an anonymized archive provided as Online Resource~2 (\\texttt{ESM\\_2.zip}) for double-anonymous peer review; the public repository and Zenodo DOI will be released upon acceptance",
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
        r"\usepackage[margin=1.8cm]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{longtable}",
        r"\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}",
        r"\usepackage[labelfont=bf,labelsep=space]{caption}",
        r"\renewcommand{\figurename}{Fig.}",
        r"\renewcommand{\thefigure}{S\arabic{figure}}",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\hypersetup{pdftitle={},pdfauthor={},pdfsubject={},pdfkeywords={}}",
        r"\setlength{\parskip}{0.4em}",
        r"\setlength{\parindent}{0pt}",
        r"\begin{document}",
        r"\begin{center}",
        r"{\Large \textbf{Online Resource 1 (Electronic Supplementary Material)}}\\[0.5em]",
        r"{\large A Pre-Registered Multi-Biome Protocol for Fairly Benchmarking Graph Neural Networks, Convolutional Grids, and Gradient-Boosted Trees in Daily Wildfire Forecasting}",
        r"\end{center}",
        r"\vspace{0.6em}",
    ]

    # Table S1: 6-biome screening matrix
    scr = pd.read_csv(TABLES / "region3_biome_screening.csv")
    lines += [
        r"\section*{Table S1: Candidate Biome Screening Matrix (2018--2024)}",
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
        lines.append(
            f"{lbl} & {int(r['active_cells_of_625'])} ({r['active_cell_pct']:.1f}\\%) & {int(r['total_detections_2018_2024']):,} & "
            f"{int(r['wf_days_ge20'])} & {int(r['wf_days_ge30'])} & {int(r['wf_days_ge40'])} & {mshare} & {d30} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Pre-registered FIRMS-only screening matrix selecting Gran Chaco Seco (R3) and Delta del Paran\'a (R4) relative to reference R2 Corrientes.}\end{table}"]

    # Table S2: Complete 20-contrast global bootstrap for R2, R3, R4
    lines.append(r"\section*{Table S2: Complete Global Bootstrap (B=10,000) and 10-Seed Paired Tests}")
    for slug, bname in [("corrientes", "R2: Corrientes"), ("chaco_seco", "R3: Gran Chaco Seco"), ("delta_parana", "R4: Delta del Paran\\'a")]:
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
        lines += [rf"\bottomrule\end{{tabular}}}}\caption{{Global 20-contrast paired inference for {bname} (walk-forward 2022--2024; 1,096 days).}}\end{{table}}"]

    # Table S3: Ex-ante activity-threshold sensitivity
    lines.append(r"\section*{Table S3: Ex-Ante Activity-Threshold Sensitivity (R2, R3, R4)}")
    key_m = ["persistence_7d", "lightgbm_tuned", "mlp_tuned", "cnn_3x3_tuned", "gatv2_1layer", "gatv2_topo_only", "gatv2_full_tuned"]
    order_s = ["quiet_0", "low_1_9", "moderate_10_29", "thresh_ge20", "thresh_ge25", "high_ge30", "thresh_ge40"]
    for slug, bname in [("corrientes", "R2: Corrientes"), ("chaco_seco", "R3: Gran Chaco Seco"), ("delta_parana", "R4: Delta del Paran\\'a")]:
        df = pd.read_csv(TABLES / f"{slug}_q1_exante_strata.csv")
        piv = df[df["model"].isin(key_m)].pivot_table(index=["stratum", "n_days", "positives"], columns="model", values="ap").reset_index()
        piv["_ord"] = piv["stratum"].apply(lambda x: order_s.index(x))
        piv = piv.sort_values("_ord").drop(columns=["_ord"])
        lines += [
            r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lrr" + "c" * len(key_m) + r"@{}}\toprule",
            r"Stratum & Days & Pos. & Persist.\ 7d & LGB & MLP & CNN 3$\times$3 & GATv2 1L & GATv2 Topo & GATv2 Full \\ \midrule",
        ]
        for _, r in piv.iterrows():
            vals = " & ".join(f"{r[m]:.4f}" for m in key_m)
            lines.append(f"{_esc(r['stratum'])} & {int(r['n_days'])} & {int(r['positives'])} & {vals} \\\\")
        lines += [rf"\bottomrule\end{{tabular}}}}\caption{{Ex-ante day-$t$ FIRMS activity stratification (AP) for {bname}.}}\end{{table}}"]

    # Fig S1 + Table S4
    lines += [
        r"\section*{Fig. S1 and Table S4: Per-Year Heterogeneity (\texttt{high\_ge30})}",
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=\textwidth]{../results/figures/q1/figS1_per_year_heterogeneity.pdf}",
        r"\caption{Calendar-year (2022--2024) Average Precision on \texttt{high\_ge30} days across R2, R3, and R4}",
        r"\end{figure}",
    ]
    rows_s4 = []
    for slug, bname in [("corrientes", "R2 Corrientes"), ("chaco_seco", "R3 Chaco Seco"), ("delta_parana", "R4 Delta Paran\\'a")]:
        df = pd.read_csv(TABLES / f"{slug}_q1_by_year.csv")
        h = df[df["scope"] == "high_ge30"]
        for yr in (2022, 2023, 2024):
            hy = h[h["year"] == yr].set_index("model")
            nd = int(hy.iloc[0]["n_days"])
            pos = int(hy.iloc[0]["positives"])
            rows_s4.append(
                f"{bname} & {yr} & {nd} & {pos} & {hy.loc['lightgbm_tuned','ap']:.4f} & "
                f"{hy.loc['mlp_tuned','ap']:.4f} & {hy.loc['cnn_3x3_tuned','ap']:.4f} & "
                f"{hy.loc['gatv2_1layer','ap']:.4f} & {hy.loc['gatv2_full_tuned','ap']:.4f} \\\\"
            )
    lines += [
        r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}\toprule",
        r"Biome & Year & Days & Pos. & LightGBM & MLP & CNN 3$\times$3 & GATv2 1L & GATv2 Full \\ \midrule",
        *rows_s4,
        r"\bottomrule\end{tabular}}\caption{Annual \texttt{high\_ge30} AP breakdown (2022--2024) across R2, R3, and R4.}\end{table}",
    ]

    # Table S5: Region 1 OOT Bootstrap (full_540d & firms_511d)
    ootb = pd.read_csv(TABLES / "region1_q1_oot_bootstrap.csv")
    lines += [
        r"\section*{Table S5: Region 1 Frozen OOT (2025--2026) Paired Bootstrap (B=10,000)}",
        r"\begin{table}[H]\centering\scriptsize\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccc@{}}\toprule",
        r"Window & Model A & Model B & $\Delta$AP & $p_{\mathrm{AP,7d}}$ & $p_{\mathrm{Holm,AP}}$ & Hits A/B & $\Delta$P@10 (pp) & $p_{\mathrm{P10,7d}}$ & $p_{\mathrm{Holm,P10}}$ \\ \midrule",
    ]
    for _, r in ootb.iterrows():
        lines.append(
            f"{_esc(r['window'])} & {_esc(r['model_a'])} & {_esc(r['model_b'])} & {r['delta_ap']:+.4f} & "
            f"{r['p_ap_7d']:.4f} & {r['p_holm_ap_7d']:.4f} & {int(r['hits_at_10_a'])}/{int(r['hits_at_10_b'])} & "
            f"{r['delta_p10']*100:+.2f} & {r['p_p10_7d']:.4f} & {r['p_holm_p10_7d']:.4f} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}\caption{Region~1 frozen out-of-time bootstrap comparing \texttt{full\_540d} (309 positives) and FIRMS-covered \texttt{firms\_511d} (296 positives).}\end{table}"]

    # Fig S2
    lines += [
        r"\section*{Fig. S2: Spatial Quadrant Holdout and Zero-Shot Transfer}",
        r"\begin{figure}[H]\centering",
        r"\includegraphics[width=\textwidth]{../results/figures/q1/figS2_spatial_cv_and_zeroshot.pdf}",
        r"\caption{(a) Four-quadrant buffered spatial CV in Region~1. (b) Zero-shot cross-biome transfer from Region~1 (C\'ordoba--San Luis) to Region~2 (Corrientes)}",
        r"\end{figure}",
        r"\end{document}",
    ]

    (MS / "ESM_1.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote manuscript/ESM_1.tex")


def main() -> None:
    build_main_blinded()
    build_esm1()


if __name__ == "__main__":
    main()
