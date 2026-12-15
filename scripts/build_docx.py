"""Build full and double-blind Word (.docx) versions of the MESE manuscript directly from verified CSVs."""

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


def _fmt_p(val: float, bound_mode: bool = False) -> str:
    v = float(val)
    if v == 0.0:
        return "<=0.001" if not bound_mode else "<=0.016"
    if v <= 0.00105:
        return "<=0.001"
    if abs(v - 0.015984) < 0.001:
        return "<=0.016"
    return f"{v:.3f}"


def build_variant(blinded: bool, out_path: Path) -> None:
    r1_df = pd.read_csv(TABLES_DIR / "all_models_summary.csv")
    boot1_path = TABLES_DIR / "region1_paired_bootstrap_holm.csv"
    if not boot1_path.is_file():
        boot1_path = TABLES_DIR / "all_models_paired_bootstrap.csv"
    boot1_df = pd.read_csv(boot1_path)
    zs_df = pd.read_csv(TABLES_DIR / "cross_biome_zeroshot_summary.csv")
    r2_df = pd.read_csv(TABLES_DIR / "corrientes_walkforward_summary.csv")
    with (TABLES_DIR / "corrientes_dataset_manifest.json").open("r", encoding="utf-8") as f:
        r2_man = json.load(f)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    doc.core_properties.author = "" if blinded else "Esteban Matías Cancino"
    doc.core_properties.last_modified_by = "" if blinded else "Esteban Matías Cancino"
    doc.core_properties.comments = ""
    doc.core_properties.keywords = ""
    doc.core_properties.category = ""

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run(
        "Do Graph Neural Networks Outperform Gradient-Boosted Trees in Daily Wildfire Prediction? "
        "Evidence from Two Contrasting Argentine Biomes"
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
        "Graph Neural Networks (GNNs) are increasingly explored for daily wildfire forecasting, yet benchmarks rarely isolate whether gains over "
        "gradient-boosted decision trees (GBDTs) stem from message passing or engineered spatial features. We evaluate 19 configurations in "
        "semi-arid Córdoba-San Luis (3,594 days; 0.257% prevalence) and 24 in Corrientes wetlands "
        f"({r2_man['n_days']:,} days; {r2_man['prevalence']*100:.3f}% prevalence) for next-day (t -> t+1) MCD64A1 burn prediction. "
        "In Córdoba-San Luis (2022-2024), 5-seed walk-forward evaluation finds no significant Average Precision "
        "(AP) difference between 1-hop GBDTs and GATv2 (XGBoost 0.1653, LightGBM 0.1650, GATv2 0.1671, "
        "p=0.708, 95% CI [-0.0084, +0.0135]), while GPU XGBoost trains 7.9x faster. "
        "In a 2025-2026 holdout, GATv2 leads AP (0.0654 vs. 0.0545-0.0588) while GBDTs record numerically higher top-10 hits (92-93 vs. 58). In Corrientes, "
        "2-layer GATv2 Full reaches AP=0.2394, beating matched MLP (0.2094), 1-layer GATv2 (0.2080), "
        "topology-only GATv2 (0.2234; all day-level bootstrap p_Holm=0.0016), and R2-tuned XGBoost (0.1846, p_Holm=0.021), whereas gains over R2-tuned LightGBM "
        "(0.2008, p=0.010, p_Holm=0.087) and 2-hop LightGBM (0.1943, p_Holm=0.087) are non-significant after Holm. "
        "An exploratory stratified analysis suggests GATv2 superiority over LightGBM on >=30-cell active-fire days (0.3484 vs. 0.2761; within-stratum p_Holm=0.0018; 71% of positives from 2022), "
        "while joint static edge attributes are associated with gains over topology-only GATv2. Under prevalence-preserving volume subsampling (-81% days), "
        "GATv2 (0.1967) and LightGBM (0.1656-0.1812) do not differ significantly, and logistic regression leads zero-shot transfer (0.2065).",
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
        "Hamilton et al., 2017; Velickovic et al., 2018; Brody et al., 2022; Rosch et al., 2024; Michail et al., 2026; Chen et al., 2026; Zhao et al., 2026). "
        "Fairly evaluating GNNs against tabular learners on physical covariates (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022) requires controlling five pitfalls: "
        "unequal neighbor features, asymmetric seeds, loss/early-stopping mismatches (Elkan, 2001; Guo et al., 2017; Gneiting & Raftery, 2007), and spatial leakage "
        "(Roberts et al., 2017; Meyer et al., 2018; Ploton et al., 2020) across contrasting regimes such as Córdoba-San Luis (Argañaraz et al., 2015) and Corrientes "
        "(Saucedo et al., 2023), where drought wildfires coexist with routine prescribed grassland management burning.",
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
    _add_table(
        doc,
        "Table 2. Nested feature regimes evaluated across Region 1 and Region 2.",
        ["Block", "Count", "Variables"],
        [
            ["Meteorology & Lags (base_25)", "20", "temperature_2m_C, relative_humidity_2m_pct, precipitation_mm, wind_u_model, wind_v_model at day t and lags t-1, t-3, t-7."],
            ["Terrain & Seasonality (base_25)", "5", "elevation_m, slope_deg, is_imputed (0% imputed in R1 & R2), doy_sin, doy_cos."],
            ["Own-Cell FIRMS (local_32)", "7", "firms_active_t, firms_detection_count_log1p_t, firms_frp_sum_log1p_t, firms_frp_max_log1p_t, firms_modis_count_log1p_t, firms_viirs_count_log1p_t, firms_confidence_mean_t."],
            ["1-Hop Neighbor FIRMS (full_35)", "3", "firms_neighbor_active_cells_t, firms_neighbor_detection_count_log1p_t, firms_neighbor_frp_sum_log1p_t."],
            ["2-Hop Ring FIRMS (full_38, R2)", "3", "firms_2hop_active_cells_t, firms_2hop_detection_count_log1p_t, firms_2hop_frp_sum_log1p_t."],
        ],
    )
    _add_para(
        doc,
        "Node covariates are nested across base_25 (20 lagged meteorology variables, elevation, slope, schema gap flag is_imputed [0% imputed in both Region 1 and Region 2, leaving 24 effective covariates in base_25], "
        "and doy sin/cos), local_32 (+7 own-cell FIRMS features without neighbor aggregates), full_35 (+3 explicit 8-neighbor 1-hop FIRMS aggregates), and full_38 (+3 explicit Chebyshev-distance-2 ring FIRMS aggregates "
        "for Corrientes 2-hop GBDT controls). Directed edges encode Euclidean centroid distance (an orthogonal vs. diagonal edge-type indicator on a regular grid), 10 m wind projection, and signed elevation difference, standardized strictly on train_days per fold.",
    )

    _add_heading(doc, "3. Methodology and Experimental Controls", level=1)
    _add_para(
        doc,
        "Under a matched multi-seed protocol, we compare FIRMS heuristic, L2 logistic regression, unweighted logloss-stopped LightGBM (CPU) and XGBoost (T4 GPU) "
        "(evaluated under both frozen Region 1 hyperparameters and causal per-fold R2 validation-AP tuning), "
        "a matched 2-layer MLP, GCN, GraphSAGE, a 1-layer GATv2 control, and 2-layer weighted-BCE AP-stopped GATv2 edge ablations "
        "(topology-only, distance-only [d], elevation-only [dz], no-wind [d, dz], and full 3D edges) trained with AdamW (Loshchilov & Hutter, 2019). "
        "Core Region 1 benchmarks use 5 seeds (42, 123, 2024, 777, 999) and batch_size=16; secondary stress tests (Online Resource 1 Tables S1-S2, Figs. S1-S2) "
        "and unified Region 2 experiments (Online Resource 1 Tables S4-S6) use 3 seeds (42, 123, 2024) and batch_size=32. "
        "Probabilities are calibrated via validation Platt scaling (Platt, 1999; Gneiting & Raftery, 2007), and paired differences use 7-day moving-block bootstrapping "
        "(Kunsch, 1989; B=1,000 in Region 1 [Holm floor <=0.016] and B=10,000 in Region 2 [Holm floor 0.0016]) reporting 95% CIs, 90% equivalence CIs, finite-sample MC p-values, and Holm-Bonferroni adjusted p_Holm; "
        "block bootstrapping resamples evaluation days over fixed ensembles without re-estimating training seed variance (3-seed Corrientes AP_seed SD ~0.0117), and 4-test Holm within exploratory strata controls error per stratum only. "
        "Generative AI tools were used during software development and manuscript preparation for boilerplate programming assistance, workflow scripting, and English language copy-editing. The author designed the study, executed and verified all experiments, audited all numerical results and references, and takes full responsibility for the content of this manuscript.",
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
        "Table 3. Region 1 pooled Walk-Forward summary (2022-2024; 5 seeds except heuristic/LogReg; neural batch_size=16).",
        ["Model", "Regime", "AP Seed (Mean+/-SD)", "AP Ens.", "ROC-AUC", "P@10", "ECE Raw / Platt", "Time (s)"],
        r1_rows,
    )
    _add_figure(doc, FIGS_DIR / "fig1_benchmark_comparison.png", "Fig. 1 Region 1 5-seed Walk-Forward ensemble AP (95% block-bootstrap CI) and daily Top-10 precision.")
    _add_figure(doc, FIGS_DIR / "fig2_gnn_ablation.png", "Fig. 2 Region 1 feature regime (local_32 vs. full_35) and GATv2 edge-attribute ablation.")

    b1_rows = [
        [
            f"{row['model_a']} vs. {row['model_b']}",
            f"{row['delta_ap']:+.4f} [{row['delta_ap_ci_low']:+.4f}, {row['delta_ap_ci_high']:+.4f}]",
            _fmt_p(row.get("p_value_ap_mc_bound", row["p_value_ap"])),
            _fmt_p(row.get("p_value_ap_holm_bound", row.get("p_value_ap_holm", row["p_value_ap"])), bound_mode=True),
            f"{row['delta_p_at_10']:+.4f}",
            f"{_fmt_p(row.get('p_value_p_at_10_mc_bound', row['p_value_p_at_10']))} / {_fmt_p(row.get('p_value_p_at_10_holm_bound', row.get('p_value_p_at_10_holm', row['p_value_p_at_10'])), bound_mode=True)}",
        ]
        for _, row in boot1_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 4. Region 1 paired 7-day moving-block bootstrap tests (B=1,000) with 16-test Holm-Bonferroni correction.",
        ["Comparison (A vs. B)", "Delta AP [95% CI]", "p (AP)", "p_Holm (AP)", "Delta P@10", "p / p_Holm (P@10)"],
        b1_rows,
    )

    _add_heading(doc, "4.2 Subgroups, Calibration, Mechanics, and Stress Tests", level=2)
    _add_para(
        doc,
        "Subgroup decomposition shows Group C cold ignitions (69.9% of Region 1 positives) cap all models at AP<=0.0108 (Fig. 3). Validation Platt scaling corrects weighted-BCE shifts (ECE 0.12 -> 0.00014-0.00040, Fig. 4a; bin counts omitted from summary curve export), while GPU XGBoost runs 7.9x faster than GPU GATv2 (18.1 s vs. 142.7 s; CPU LightGBM 125.0 s, Fig. 4b). Mechanistically (Fig. 5), LightGBM prioritizes own/neighbor FRP and terrain, while Region 1 GATv2 shows high entropy (0.86-0.98) and inconsistent wind alignment. Secondary Region 1 stress tests appear in Online Resource Tables S1-S2 and Figs. S1-S2: in Frozen OOT 2025-2026 (540 days, 309 positives, 0.0916% prevalence; 87.4% cold Group C, including 13 positives on the 28 non-FIRMS days after 2026-06-30), GATv2 Full leads global AP (0.0654 vs. 0.0545-0.0588) while GBDTs lead Top-10 hits (92-93 vs. 58); morning 1200 UTC cutoffs retain 35.5% of detections (LightGBM AP=0.0996 vs. Heuristic 0.0728); and 4-quadrant buffered spatial holdout narrows AP across XGBoost (0.1375), LightGBM (0.1357), GraphSAGE (0.1350), GATv2 Full (0.1335), and Heuristic (0.1334).",
    )
    _add_figure(doc, FIGS_DIR / "fig3_subgroup_decomposition.png", "Fig. 3 Region 1 subgroup decomposition by day-t thermal context (A: own active; B: neighbor-only; C: cold), with numeric Group B/C labels.")
    _add_figure(doc, FIGS_DIR / "fig5_calibration_and_efficiency.png", "Fig. 4 (a) Reliability curves (raw weighted BCE vs. Platt-calibrated); (b) ensemble AP vs. compute budget.")
    _add_figure(doc, FIGS_DIR / "fig6_mechanistic_diagnostics.png", "Fig. 5 (a) Top-12 LightGBM (Full 35) gain importances; (b) GATv2 attention entropy and wind alignment.")

    _add_heading(doc, "4.3 Region 2 Multi-Biome Validation: Corrientes / Esteros del Iberá", level=2)
    _add_para(
        doc,
        "Under zero-shot transfer (R1 -> R2), standardized Logistic Regression (full_35) achieves the highest AP (0.2065), edging Corrientes-trained LogReg (0.2025). Because AP is invariant to strictly monotone score rescaling while its random baseline rises with prevalence, non-linear GBDT/GNN zero-shot drops reflect covariate and concept shift rather than prior shift. Within Corrientes (2022-2024; Table 5, Fig. 6, and Online Resource 1 Tables S4-S6; B=10,000), 2-layer GATv2 Full (AP=0.2394, ROC=0.8412) significantly outperforms (day-level bootstrap) matched MLP (0.2094, p_Holm=0.0016), 1-layer GATv2 (0.2080, p_Holm=0.0016), topology-only GATv2 (0.2234, p_Holm=0.0016), and R2-tuned XGBoost (0.1846, p_Holm=0.021). Causal R2 val_days GBDT tuning changes AP trivially (LightGBM 0.1993 -> 0.2008, p_Holm=1.000), while global gains over R2-tuned LightGBM (p=0.010, p_Holm=0.087) and 2-hop LightGBM (0.1943, p_Holm=0.087) remain non-significant after Holm correction. Neither [d] alone (0.2257, p_Holm=0.910) nor [dz] alone (0.2216, p_Holm=1.000) suffices; joint [d, dz] (0.2356, p_Holm=0.0143) lifts AP over Topo-Only, though compatible with 3-seed variance. An exploratory ex-ante day-t FIRMS analysis suggests GATv2 superiority over R2-tuned LightGBM on >=30-cell active days (0.3484 vs. 0.2761; within-stratum p_Holm=0.0018; consistent across >=20 to >=40 cutoffs, with 71% of stratum positives in 2022), while on 10-29 moderate days LightGBM is numerically higher (0.1608-0.1631 vs. 0.1483, p_Holm=0.663). Under prevalence-preserving uniform subsampling (-81% volume, ~3.17% prev), GATv2 (0.1967) and LightGBM (0.1656-0.1812) do not differ significantly (p_Holm=0.647-0.827), which is consistent with LightGBM's jump under 10% positive-day thinning (0.2165 vs. 0.1926, p_Holm=0.097) arising from altered prevalence and quiet-day mix (~10% -> ~52% zero-fire days in Fold 2022).",
    )
    _add_figure(doc, FIGS_DIR / "fig8_multi_biome_generalization.png", "Fig. 6 Region 2 (Corrientes): (a) Within-biome Walk-Forward AP (95% CI, all 24 configurations); (b) Zero-shot transfer from Region 1.")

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
        "Table 5. Region 2 (Corrientes) unified Within-Biome Walk-Forward (2022-2024; 3 seeds) and Zero-Shot transfer.",
        ["Model", "Regime", "WF AP Ens. [95% CI]", "ROC-AUC", "P@10 (Hits)", "Zero-Shot AP"],
        r2_rows,
    )

    _add_heading(doc, "5. Discussion and Conclusions", level=1)
    _add_para(
        doc,
        "Across two contrasting biomes (n=2, 3.84M cell-days), 2-layer edge-aware graph attention adds genuine multi-hop value over 1-layer GNNs and MLPs and—according to exploratory stratified analysis—may outperform LightGBM on extreme >=30-cell active multi-front episodes (within-stratum p_Holm=0.0018, 71% of positives in 2022) given ample training volume, while joint static edge attributes [d, dz] are associated with GATv2's gain over topology-only attention. Conversely, GBDTs remain equal or numerically higher on sparse/moderate regimes, prevalence-reduced thinning, and Top-10 alert counts (numerically higher for GBDTs, though non-significant after Holm in Corrientes [p_Holm=0.446-0.869] and untested in OOT 2025-2026), while global Corrientes GATv2 vs. R2-tuned LightGBM margins (+0.0385) are non-significant after 16-contrast Holm adjustment (p_Holm=0.087).",
    )

    _add_heading(doc, "Statements and Declarations", level=1)
    _add_para(doc, "This research received no external funding.", bold_prefix="Funding: ")
    _add_para(doc, "None declared." if blinded else "The author declares no competing interests.", bold_prefix="Competing Interests: ")
    _add_para(doc, "Not applicable.", bold_prefix="Ethics Approval: ")
    _add_para(doc, "All datasets derive from public NASA FIRMS, NASA MODIS MCD64A1, NASA POWER, and NASADEM Planetary Computer STAC archives.", bold_prefix="Data Availability: ")
    _add_para(
        doc,
        "An anonymized archive of the source code, configurations, unit tests, figure scripts, and frozen benchmark CSV/JSON tables for both regions is provided as Online Resource 2 (ESM_2.zip) for double-anonymous peer review. Region 2 (Corrientes) data ingestion and modeling run end-to-end from credential-free public endpoints, whereas Region 1 Google Drive mirror IDs in prepare_data.py are redacted during blind review to avoid exposing account metadata; Region 1 panels derive from public NASA FIRMS, MODIS MCD64A1, NASADEM, and NASA POWER archives and full repository links will be released publicly upon acceptance."
        if blinded
        else "Reproducible source code, configurations, unit tests, figure scripts, and frozen benchmark CSV/JSON tables are hosted at https://github.com/Drakonosinc/wildfire-gnn-argentina and archived in Online Resource 2 (ESM_2.zip). Region 2 (Corrientes) data ingestion and modeling run end-to-end from credential-free public endpoints, whereas ESM_2.zip redacts Region 1 Google Drive mirror IDs in prepare_data.py during double-anonymous review to avoid exposing account metadata.",
        bold_prefix="Code Availability: ",
    )
    _add_para(
        doc,
        "Generative AI tools were used during software development and manuscript preparation for boilerplate programming assistance, workflow scripting, and English language copy-editing. The author designed the study, executed and verified all experiments, audited all numerical results and references, and takes full responsibility for the content of this manuscript.",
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
