"""Build full and double-blind Word (.docx) versions of the MESE Q2/Q1 manuscript directly from verified CSVs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGS_DIR = ROOT / "results" / "figures"
OUT_FULL = ROOT / "manuscript" / "manuscript_mese.docx"
OUT_BLIND = ROOT / "manuscript" / "manuscript_mese_blinded.docx"


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def _add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
    p.add_run(text)


def _add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    rc = cap.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9.5)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(8.5)
    for i, rdata in enumerate(rows, start=1):
        for j, val in enumerate(rdata):
            cell = tbl.rows[i].cells[j]
            cell.text = str(val)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(8.2)


def _add_figure(doc: Document, img_path: Path, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(6.3))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    rc = cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.0)


def build_variant(blinded: bool, out_path: Path) -> None:
    r1_df = pd.read_csv(TABLES_DIR / "all_models_summary.csv")
    boot1_df = pd.read_csv(TABLES_DIR / "all_models_paired_bootstrap.csv")
    oot_df = pd.read_csv(TABLES_DIR / "frozen_oot_2025_2026_summary.csv")
    utc_df = pd.read_csv(TABLES_DIR / "operational_cutoff_utc.csv")
    sp_df = pd.read_csv(TABLES_DIR / "spatial_block_holdout.csv")
    zs_df = pd.read_csv(TABLES_DIR / "cross_biome_zeroshot_summary.csv")
    r2_df = pd.read_csv(TABLES_DIR / "corrientes_walkforward_summary.csv")
    boot2_df = pd.read_csv(TABLES_DIR / "corrientes_paired_bootstrap.csv")
    with (TABLES_DIR / "corrientes_dataset_manifest.json").open("r", encoding="utf-8") as f:
        r2_man = json.load(f)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run(
        "When Do Graph Neural Networks Outperform Gradient-Boosted Trees in Daily Wildfire Prediction? "
        "Evidence Across Two Contrasting Argentine Biomes"
    )
    tr.bold = True
    tr.font.size = Pt(15)

    if not blinded:
        ap = doc.add_paragraph()
        ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ap.add_run(
            "Esteban Matías Cancino\n"
            "Independent Researcher, Argentina\n"
            "Email: mat20can@gmail.com | ORCID: https://orcid.org/0009-0007-2447-1199"
        )

    _add_heading(doc, "Abstract", level=1)
    _add_para(
        doc,
        "Graph Neural Networks (GNNs) are increasingly used for daily wildfire forecasting, yet benchmarks rarely isolate whether gains over "
        "gradient-boosted decision trees (GBDTs) stem from graph message passing or engineered spatial features. We evaluate 19 configurations "
        "(heuristics, logistic regression, LightGBM, XGBoost, matched MLP, GCN, GraphSAGE, and edge-ablated GATv2) for next-day (t -> t+1) MCD64A1 "
        "burn prediction using NASA FIRMS, NASA POWER meteorology, and elevation across two Argentine biomes. In semi-arid Córdoba-San Luis "
        "(3,594 days; 0.257% prevalence), 5-seed walk-forward evaluation (2022-2024) finds no statistically significant Average Precision (AP) difference "
        "between GBDTs with three 8-neighbor FIRMS features and edge-aware GATv2 (XGBoost 0.1653, LightGBM 0.1650, GATv2 Full 0.1671, p=0.708; "
        "single-seed GBDTs 0.1628-0.1645 vs. 0.1588), while GPU XGBoost runs ~8x faster (18.1 s vs. 142.7 s; CPU LightGBM 125.0 s). In a frozen "
        "2025-2026 holdout, GATv2 Full leads global AP (0.0654 vs. 0.0545-0.0588) while GBDTs lead top-10 hits (92-93 vs. 58). In fire-dense "
        f"Corrientes wetlands ({r2_man['n_days']:,} days; {r2_man['prevalence']*100:.3f}% prevalence), edge-aware GATv2 outperforms LightGBM on AP "
        "(0.2379 vs. 0.1993, p=0.024) and GraphSAGE beats the local MLP (0.2197 vs. 0.1938, p<0.001). Edge ablation confirms distance and elevation "
        "attributes drive this lift (0.2356 without wind vs. 0.2232 topology-only, p<0.001; wind p=0.322), whereas LightGBM leads top-10 precision "
        "(17.39% vs. 16.42%, p=0.012) and logistic regression leads zero-shot transfer (AP=0.2065), suggesting graph inductive value is regime-dependent.",
    )
    _add_para(
        doc,
        "Wildfire prediction; Graph Neural Networks; Gradient-Boosted Decision Trees; Satellite remote sensing; Probability calibration; Cross-biome generalization.",
        bold_prefix="Keywords: ",
    )

    _add_heading(doc, "1. Introduction", level=1)
    _add_para(
        doc,
        "Spatially explicit daily forecasts of new burned area under severe class imbalance are essential for regional fire-risk assessment "
        "(Bowman et al., 2020; Jain et al., 2020; Chuvieco et al., 2019; Saito & Rehmsmeier, 2015). Satellite streams from NASA FIRMS "
        "(Giglio et al., 2016; Schroeder et al., 2014) and MODIS MCD64A1 (Giglio et al., 2018), fused with terrain (Farr et al., 2007) and "
        "MERRA-2-derived NASA POWER meteorology (Sparks, 2018), underpin both tabular tree ensembles (Breiman, 2001; Chen & Guestrin, 2016; Ke et al., 2017; Cilli et al., 2022) "
        "and spatial deep architectures including CNNs, Transformers, and GNNs (Hodges & Lattimer, 2019; Radke et al., 2019; Allaire et al., 2021; "
        "Bergado et al., 2021; Kondylatos et al., 2022; Huot et al., 2022; Gerard et al., 2023; Prapas et al., 2023; Kipf & Welling, 2017; "
        "Hamilton et al., 2017; Velickovic et al., 2018; Brody et al., 2022; Chen et al., 2026). Fairly evaluating GNNs against tabular learners on "
        "physical covariates (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022) requires controlling five pitfalls: unequal neighbor features, asymmetric seeds, "
        "loss/early-stopping mismatches (Elkan, 2001; Guo et al., 2017; Gneiting & Raftery, 2007), and spatial leakage (Roberts et al., 2017; Meyer et al., 2018; Ploton et al., 2020) "
        "across contrasting regimes such as Córdoba-San Luis (Argañaraz et al., 2015) and Corrientes (Saucedo et al., 2023).",
    )

    _add_heading(doc, "2. Study Areas, Datasets, and Spatial Graph Construction", level=1)
    _add_table(
        doc,
        "Table 1. Summary of the two contrasting Argentine wildfire benchmark grids (25x25 nodes, 4,704 directed edges).",
        ["Property", "Region 1: Córdoba-San Luis", "Region 2: Corrientes (Esteros del Iberá)"],
        [
            ["Lat / Lon bounds", "[-34.5, -31.0] x [-66.5, -63.5]", "[-30.0, -26.5] x [-59.0, -56.0]"],
            ["Fire regime", "Semi-arid Chaco & sierras (sparse)", "Subtropical wetlands & grasslands (dense)"],
            ["Target date range (t+1)", "2016-09-26 to 2026-07-29", f"{r2_man['target_date_min']} to {r2_man['target_date_max']}"],
            ["Total panel days (D)", "3,594", f"{r2_man['n_days']:,}"],
            ["Positive cell-days (y=1)", "5,769 (0.257%)", f"{r2_man['total_positives']:,} ({r2_man['prevalence']*100:.3f}%)"],
            ["Matched FIRMS detections", "65,166", f"{r2_man['firms_stats']['panel_matched_detections']:,}"],
        ],
    )
    _add_para(
        doc,
        "Node covariates are nested across base_25 (20 lagged meteorology variables, elevation, slope, schema gap flag is_imputed [0% imputed in Region 1], "
        "and doy sin/cos), local_32 (+7 own-cell FIRMS features without neighbor aggregates), and full_35 (+3 explicit 8-neighbor FIRMS aggregates). "
        "Directed edges encode Euclidean distance (orthogonal vs. diagonal indicator on a regular grid), wind projection, and elevation difference, "
        "standardized strictly on train_days per fold.",
    )

    _add_heading(doc, "3. Methodology and Experimental Controls", level=1)
    _add_para(
        doc,
        "We compare FIRMS heuristic, L2 logistic regression, unweighted logloss-stopped LightGBM (CPU) and XGBoost (T4 GPU) with fixed Region 1 hyperparameters, "
        "a matched 2-layer MLP, GCN, GraphSAGE, and three weighted-BCE AP-stopped GATv2 ablations (topology-only, no-wind, and full 3D edges) trained with "
        "AdamW (Loshchilov & Hutter, 2019). Core Region 1 benchmarks use 5 seeds (42, 123, 2024, 777, 999) and batch_size=16; UTC cutoff, 4-quadrant (remaining "
        "3 quadrants = 432 nodes outside the 49-cell buffer), and Corrientes experiments use 3 seeds (42, 123, 2024) and batch_size=32. Frozen OOT evaluates the "
        "final 15% chronological slice (>=2025-02-05, 540 days), absorbing 2025-01-01 to 2025-02-04 into the pre-holdout fit. Probabilities are calibrated via "
        "analytic prior-shift or validation Platt scaling (Platt, 1999; Gneiting & Raftery, 2007), and paired differences use unadjusted 7-day moving-block "
        "bootstrapping (Kunsch, 1989; B=1,000) without TOST equivalence or multiplicity correction.",
    )

    _add_heading(doc, "4. Results", level=1)
    _add_heading(doc, "4.1 Region 1 Walk-Forward Evaluation (Córdoba-San Luis, 2022-2024)", level=2)
    r1_rows = [
        [
            row["display_name"],
            row["regime"],
            f"{row['ap_seed_mean']:.4f} +/- {row['ap_seed_std']:.4f}",
            f"{row['ap_ensemble']:.4f}",
            f"{row['roc_auc']:.4f}",
            f"{row['p_at_10']*100:.3f}%",
            f"{row['ece_raw']:.5f} / {row['ece_platt']:.5f}",
            f"{row['runtime_sec']:.1f}",
        ]
        for _, row in r1_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 2. Region 1 pooled Walk-Forward summary (2022-2024; 5 seeds except heuristic/LogReg; neural batch_size=16).",
        ["Model", "Regime", "AP Seed (Mean+/-SD)", "AP Ens.", "ROC-AUC", "P@10", "ECE Raw / Platt", "Time (s)"],
        r1_rows,
    )
    _add_figure(doc, FIGS_DIR / "fig1_benchmark_comparison.png", "Fig. 1 Region 1 5-seed Walk-Forward ensemble AP (95% block-bootstrap CI) and daily Top-10 precision.")
    _add_figure(doc, FIGS_DIR / "fig2_gnn_ablation.png", "Fig. 2 Region 1 feature regime (local_32 vs. full_35) and GATv2 edge-attribute ablation.")

    b1_rows = [
        [
            f"{row['model_a']} vs. {row['model_b']}",
            f"{row['delta_ap']:+.4f} [{row['delta_ap_ci_low']:+.4f}, {row['delta_ap_ci_high']:+.4f}]",
            "<0.001" if row["p_value_ap"] == 0 else f"{row['p_value_ap']:.3f}",
            f"{row['delta_p_at_10']:+.4f}",
            "<0.001" if row["p_value_p_at_10"] == 0 else f"{row['p_value_p_at_10']:.3f}",
        ]
        for _, row in boot1_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 3. Region 1 paired 7-day moving-block bootstrap tests (B=1,000).",
        ["Comparison (A vs. B)", "Delta AP [95% CI]", "p (AP)", "Delta P@10", "p (P@10)"],
        b1_rows,
    )

    _add_heading(doc, "4.2 Subgroups, Calibration, Mechanistic Diagnostics, and Frozen Holdout", level=2)
    _add_para(
        doc,
        "In the 540-day Frozen Out-of-Time holdout (2025-02-05 to 2026-07-29; 337,500 cell-days), regional prevalence fell to 0.0916% (309 positives: "
        "33 Group A, 6 Group B, and 270 [87.4%] Group C cold ignitions without nearby FIRMS, with FIRMS ending 2026-06-30; those final 28 "
        "non-FIRMS days contain only 13 of the 309 positives [4.2%], treated uniformly as cold Group C observations). Under this extreme shift, "
        "GATv2 Full leads global AP (0.0654 vs. 0.0545-0.0588), whereas GBDTs capture far more Group C Top-10 alerts (63 hits for LightGBM base_25; "
        "92-93 hits with FIRMS vs. 51-59 for neural models). Platt-calibrated Brier scores in Walk-Forward 2022-2024 converge to 0.00202-0.00206 "
        "(vs. 0.00588 heuristic), though reliability curves show mild upper-tail under-prediction across 0.3-0.8.",
    )
    _add_figure(doc, FIGS_DIR / "fig3_subgroup_decomposition.png", "Fig. 3 Region 1 subgroup decomposition by day-t thermal context (A: own active; B: neighbor-only; C: cold).")
    _add_figure(doc, FIGS_DIR / "fig5_calibration_and_efficiency.png", "Fig. 4 (a) Reliability curves (raw weighted BCE vs. Platt-calibrated); (b) ensemble AP vs. compute budget.")
    _add_figure(doc, FIGS_DIR / "fig6_mechanistic_diagnostics.png", "Fig. 5 (a) Top-12 LightGBM (Full 35) gain importances; (b) GATv2 attention entropy and wind alignment.")

    oot_rows = [
        [r["display_name"], r["regime"], f"{r['ap_ensemble']:.4f}", f"{r['roc_auc']:.4f}", f"{r['p_at_10']*100:.3f}%", str(int(r["hits_at_10"]))]
        for _, r in oot_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 4. Region 1 Frozen Out-of-Time Holdout (2025-02-05 to 2026-07-29; 540 days, 337,500 cell-days, 309 positives, 0.0916% prevalence).",
        ["Model", "Regime", "AP Ens.", "ROC-AUC", "P@10", "Hits@10"],
        oot_rows,
    )

    _add_heading(doc, "4.3 Latency, Intra-Day UTC Cutoffs, and 4-Quadrant Spatial Holdout", level=2)
    _add_figure(doc, FIGS_DIR / "fig4_latency_sensitivity.png", "Fig. 6 Sensitivity to 0-3 day FIRMS reporting lag in Region 1.")
    _add_figure(doc, FIGS_DIR / "fig7_operational_cutoff_and_spatial_cv.png", "Fig. 7 (a) Intra-day UTC cutoff sensitivity (1200-2359 UTC); (b) Pooled 4-quadrant buffered spatial holdout.")

    utc_rows = [
        [r["display_name"], f"{int(r['cutoff_utc']):04d}", f"{r['detections_retained_pct']:.1f}%", f"{r['ap_ensemble']:.4f}", f"{r['p_at_10_ensemble']*100:.3f}%"]
        for _, r in utc_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 5. Region 1 intra-day operational UTC cutoff results (2022-2024; 3 seeds {42, 123, 2024}, neural batch_size=32).",
        ["Model", "Cutoff UTC", "Detections Retained", "AP Ens.", "P@10"],
        utc_rows,
    )

    sp_pool = sp_df[sp_df["quadrant"] == "POOLED_4Q"].sort_values("ap", ascending=False)
    sp_rows = [[r["display_name"], f"{r['ap']:.4f}", f"{r['roc_auc']:.4f}", f"{r['p_at_5']*100:.3f}%"] for _, r in sp_pool.iterrows()]
    _add_table(
        doc,
        "Table 6. Region 1 Pooled 4-Quadrant buffered spatial block holdout (2022-2024; 3 seeds).",
        ["Model", "Pooled 4Q AP", "ROC-AUC", "P@10"],
        sp_rows,
    )

    _add_heading(doc, "4.4 Region 2 Multi-Biome Validation: Corrientes / Esteros del Iberá", level=2)
    _add_figure(doc, FIGS_DIR / "fig8_multi_biome_generalization.png", "Fig. 8 Region 2 (Corrientes): (a) Within-biome Walk-Forward AP (95% CI, incl. full_35 edge ablations); (b) Zero-shot transfer from Region 1.")

    zs_map = zs_df.set_index("model").to_dict(orient="index")
    r2_rows = []
    for _, row in r2_df.sort_values("ap_ensemble", ascending=False).iterrows():
        mid = row["model"]
        zs_ap = f"{zs_map[mid]['ap_ensemble']:.4f}" if mid in zs_map else "---"
        r2_rows.append(
            [
                row["display_name"],
                row["regime"],
                f"{row['ap_ensemble']:.4f} [{row['ap_ci95_low']:.4f}, {row['ap_ci95_high']:.4f}]",
                f"{row['roc_auc']:.4f}",
                f"{row['p_at_10']*100:.2f}% ({int(row['hits_at_10'])})",
                zs_ap,
            ]
        )
    _add_table(
        doc,
        "Table 7. Region 2 (Corrientes) Within-Biome Walk-Forward (2022-2024; 3 seeds, incl. complete full_35 edge ablations) and Zero-Shot transfer.",
        ["Model", "Regime", "WF AP Ens. [95% CI]", "ROC-AUC", "P@10 (Hits)", "Zero-Shot AP"],
        r2_rows,
    )

    b2_rows = [
        [
            f"{r['model_a']} vs. {r['model_b']}",
            f"{r['delta_ap']:+.4f} [{r['delta_ap_ci_low']:+.4f}, {r['delta_ap_ci_high']:+.4f}]",
            "<0.001" if r["p_value_ap"] == 0 else f"{r['p_value_ap']:.3f}",
            f"{r['delta_p_at_10']:+.4f}",
            "<0.001" if r["p_value_p_at_10"] == 0 else f"{r['p_value_p_at_10']:.3f}",
        ]
        for _, r in boot2_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 8. Region 2 (Corrientes) paired 7-day moving-block bootstrap comparisons (B=1,000), incl. full_35 edge ablations.",
        ["Comparison (A vs. B)", "Delta AP [95% CI]", "p (AP)", "Delta P@10", "p (P@10)"],
        b2_rows,
    )

    _add_heading(doc, "5. Discussion and Conclusions", level=1)
    _add_para(
        doc,
        "Across two contrasting biomes (n=2), these findings support the empirical hypothesis that GNN over GBDT advantages depend on fire regime density "
        "and spread continuity, subject to cross-region differences in positive counts, climate, and fixed Region 1 regularization. In sparse Córdoba-San Luis "
        "(0.257% prevalence), GBDTs show no statistically significant ensemble AP difference vs. GATv2 (p=0.708; single-seed GBDTs 0.1628-0.1645 vs. 0.1588) "
        "while GPU XGBoost runs ~8x faster (18.1 s vs. 142.7 s; CPU LightGBM 125.0 s). In Corrientes wetlands (2.813% prevalence), edge-aware GATv2 beats "
        "LightGBM on AP (0.2379 vs. 0.1993, unadjusted p=0.024)—reflecting both neural-vs.-tree baseline (+0.010 MLP over LightGBM) and graph-vs.-MLP "
        "(+0.0285) components—while GraphSAGE beats local MLP (p<0.001). Edge ablation shows distance and elevation attributes drive this gain (No-Wind "
        "AP=0.2356 vs. Topo-Only 0.2232, p<0.001), whereas coarse MERRA-2-derived NASA POWER daily wind (0.5x0.625 deg) adds no lift (p=0.322). LightGBM "
        "retains higher daily Top-10 precision (17.39% vs. 16.42%, unadjusted p=0.012), and logistic regression leads zero-shot transfer (AP=0.2065). "
        "Key limitations include retrospective monthly MCD64A1 labels, un-retuned Region 2 tree regularization, unadjusted p-values without TOST, and missing FWI baselines.",
    )

    _add_heading(doc, "Statements and Declarations", level=1)
    _add_para(doc, "This research received no external funding.", bold_prefix="Funding: ")
    _add_para(doc, "None declared." if blinded else "The author declares no competing interests.", bold_prefix="Competing Interests: ")
    _add_para(doc, "Not applicable.", bold_prefix="Ethics Approval: ")
    _add_para(doc, "All datasets derive from public NASA FIRMS, NASA MODIS MCD64A1, NASA POWER, and NASADEM Planetary Computer STAC archives.", bold_prefix="Data Availability: ")
    _add_para(
        doc,
        "An anonymized archive of the reproducible source code, configurations, and processed benchmark tables is provided as Supplementary Material for double-anonymous peer review and will be archived publicly upon acceptance."
        if blinded
        else "Reproducible source code is hosted at https://github.com/Drakonosinc/wildfire-gnn-argentina.",
        bold_prefix="Code Availability: ",
    )
    _add_para(
        doc,
        "Generative AI tools were used during manuscript preparation for programming assistance, workflow scripting, and English language editing. The author designed the study, executed and verified all experiments, audited all numerical results and references, and takes full responsibility for the content of this manuscript.",
        bold_prefix="Use of Generative AI: ",
    )
    if not blinded:
        _add_para(doc, "Esteban Matías Cancino conceived the study, implemented all pipelines and Colab runs, analyzed all results, and wrote the manuscript.", bold_prefix="Author Contributions: ")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Saved Word manuscript -> {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    build_variant(blinded=False, out_path=OUT_FULL)
    build_variant(blinded=True, out_path=OUT_BLIND)


if __name__ == "__main__":
    main()
