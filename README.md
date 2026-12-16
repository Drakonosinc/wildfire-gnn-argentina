# Do Graph Neural Networks Outperform Gradient-Boosted Trees in Daily Wildfire Prediction? Evidence from Two Contrasting Argentine Biomes

**Author:** Esteban Matías Cancino (`Independent Researcher, Argentina`)  
**ORCID:** [0009-0007-2447-1199](https://orcid.org/0009-0007-2447-1199)  
**Email:** `mat20can@gmail.com`  
**Repository:** [https://github.com/Drakonosinc/wildfire-gnn-argentina](https://github.com/Drakonosinc/wildfire-gnn-argentina)  

Clean, modular, and reproducible empirical benchmark codebase for daily next-day new-burn forecasting ($t \to t+1$, MODIS MCD64A1 `new_burn_event`) across two contrasting Argentine fire regimes:

1. **Region 1 — Córdoba / San Luis Sierras (Semi-Arid Central Argentina):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ directed spatial edges, $\text{lat} \in [-34.5, -31.0]$, $\text{lon} \in [-66.5, -63.5]$), 2016-09-26 to 2026-07-29 ($3{,}594$ input days, $5{,}769$ positives, $0.257\%$ prevalence).
2. **Region 2 — Corrientes / Esteros del Iberá (Humid Subtropical Wetlands & Grasslands):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ edges, $\text{lat} \in [-30.0, -26.5]$, $\text{lon} \in [-59.0, -56.0]$), 2018-01-09 to 2024-12-31 ($2{,}549$ input days, $44{,}809$ positives, $2.813\%$ prevalence — ${\sim}11\times$ higher fire density), constructed strictly from open credential-free endpoints (NASA FIRMS country archives, Planetary Computer STAC `modis-64A1-061` & `nasadem`, and NASA POWER).

## Core Empirical Findings
- **Sparse semi-arid regime (Córdoba/San Luis):** Tree ensembles (`XGBoost Full 35`: $\text{AP} = 0.1653$; `LightGBM Full 35`: $\text{AP} = 0.1650$, $P@10 = 4.01\%$) show no statistically significant ensemble AP difference relative to `GATv2 Full (Full 35)` ($\text{AP} = 0.1671$, $p = 0.708$, $p_{\text{Holm}} = 1.000$), surpass single-seed GATv2 ($0.1628\text{--}0.1645$ vs. $0.1588$), and run ${\sim}7.9\times$ faster on GPU XGBoost (`18.1 s` vs. `142.7 s`).
- **Dense wetland/grassland regime (Corrientes):** Under unified 3-seed walk-forward evaluation ($24$ configurations, $B = 10{,}000$), 2-layer `GATv2 Full (Full 35)` reaches $\text{AP} = 0.2394$ ($\text{ROC-AUC} = 0.8412$), significantly outperforming (day-level bootstrap) depth-matched `MLP` ($0.2094$, $p_{\text{Holm}} = 0.0016$), 1-layer `GATv2` ($0.2080$, $p_{\text{Holm}} = 0.0016$), topology-only `GATv2` ($0.2234$, $p_{\text{Holm}} = 0.0016$), and R2-tuned `XGBoost` ($0.1846$, $p_{\text{Holm}} = 0.021$), whereas its global margin over R2-tuned `LightGBM` ($0.2008$, $p = 0.010$, $p_{\text{Holm}} = 0.087$) is non-significant after 16-contrast Holm adjustment. An exploratory *ex-ante* day-$t$ FIRMS stratification ($\ge 30$ active cells) suggests GATv2 gains over LightGBM ($0.3484$ vs. $0.2761$; within-stratum $p_{\text{Holm}} = 0.0018$; $71\%$ of stratum positives from 2022), while joint static edge attributes $[d, \Delta z]$ (`GATv2 No-Wind` $0.2356$) are associated with gains over topology-only attention (`[d]` $0.2257$, `[\Delta z]` $0.2216$). Under prevalence-preserving uniform day subsampling ($-81\%$ volume, $\sim\!3.17\%$ prevalence), `GATv2 Full` ($0.1967$) and `LightGBM` ($0.1656\text{--}0.1812$) do not differ significantly ($p_{\text{Holm}} = 0.647\text{--}0.827$), which is consistent with altered prevalence and quiet-day composition ($\sim\!10\%$ to $\sim\!52\%$ zero-fire days in Fold 2022) underlying LightGBM's relative jump under $10\%$ positive-day thinning ($0.2165$, $p_{\text{Holm}}=0.097$).
- **Zero-shot cross-biome transfer (Region 1 $\to$ Region 2):** Standardized `Logistic Regression (Full 35)` achieves the top zero-shot AP ($0.2065$, $\text{ROC} = 0.7002$), outperforming non-linear tree and graph models under cross-biome covariate and concept shift.

## Repository Layout
```text
paper_gnn/
├── configs/experiment.yaml          # Single source of truth for regions, features, splits & hyperparameters
├── manuscript/                      # Complete Springer LaTeX/PDF, Online Resource, Title Page & Word DOCX
├── results/
│   ├── figures/                     # Figures 1-8 (300 DPI PNG + Arial TrueType vector PDF)
│   └── tables/                      # Verified CSV/JSON experiment summaries & bootstrap tables
├── scripts/
│   ├── prepare_data.py              # Region 1 bundle download, alignment & integrity validation
│   ├── run_tabular_benchmarks.py    # CPU/GPU Walk-Forward, OOT, bootstrap, subgroups & latency runs
│   ├── run_gnn_colab.py             # GPU Walk-Forward, OOT & attention/edge-ablation GNN suite
│   ├── run_q2_hardening.py          # UTC cutoffs, 4-quadrant spatial CV, Corrientes transfer & Fig 5/7/8
│   ├── run_reviewer_hardening.py    # Corrientes 2-hop GBDT, 1-layer GATv2, ex-post strata & thinning
│   ├── run_corrientes_v2_final.py   # Unified Corrientes v2 suite: R2-tuned GBDTs, [d]/[dz] ablations, B=10k & ex-ante strata
│   ├── run_corrientes_v3_audit.py    # Final Corrientes v3 audit suite: unified ex-post, threshold/year splits & volume-vs-prevalence
│   ├── replot_mese_figures.py       # Standalone MESE Arial TrueType figure generator from CSVs
│   ├── analyze_and_plot.py          # Paired bootstrap, Platt calibration & core statistics
│   ├── build_docx.py                # Builds Word (.docx) manuscripts directly from CSVs & figures
│   ├── colab_master_runner.py       # Reproducible Colab T4 orchestrator (core suite)
│   ├── colab_hardening_runner.py    # Reproducible Colab T4 orchestrator (Q2 hardening suite)
│   ├── colab_reviewer_runner.py     # Reproducible Colab T4 orchestrator (Corrientes reviewer suite)
│   ├── colab_v2_final_runner.py     # Reproducible Colab T4 orchestrator (Corrientes v2 final suite)
│   └── colab_v3_audit_runner.py     # Reproducible Colab T4 orchestrator (Corrientes v3 audit suite)
├── src/wildfire_gnn/
│   ├── data.py                      # Loaders, FIRMS spatial/UTC binning, leak-free scalers & splits
│   ├── metrics.py                   # AP, ROC-AUC, Brier, ECE, Platt/prior calibration, block bootstrap
│   ├── baselines.py                 # Deterministic FIRMS heuristic, LogReg, LightGBM, XGBoost
│   ├── models_gnn.py                # WildfireMLP, WildfireGCN, WildfireGraphSAGE, WildfireGATv2
│   └── region2_ingest.py            # Credential-free Corrientes ingestion (FIRMS, STAC, NASA POWER)
└── tests/test_pipeline.py           # Unit tests for splits, UTC binning, quadrant buffer, metrics & bootstrap
```

## Reproducibility Scope
- **End-to-end executable in this archive:** Region 2 (Corrientes) open-endpoint data ingestion (`src/wildfire_gnn/region2_ingest.py`) and unified training/audit suite (`scripts/run_corrientes_v3_audit.py`), all unit tests (`tests/test_pipeline.py`), figure generation from frozen CSVs (`scripts/replot_mese_figures.py`), and all frozen CSV/JSON benchmark tables in `results/tables/` for both regions.
- **Region 1 raw panel download during double-anonymous review:** `scripts/prepare_data.py` downloads pre-aligned Region 1 (Córdoba/San Luis) bundles from Google Drive; those file IDs are redacted (`[REDACTED_GDRIVE_ID]`) in the double-anonymous supplementary archive (`ESM_2.zip`) to avoid exposing personal account metadata. Region 1 panels derive from public NASA FIRMS, MODIS MCD64A1, NASADEM, and NASA POWER datasets and will be released publicly upon acceptance.

## Quick Start
```powershell
# Tabular benchmarks, unit tests, and frozen table/figure checks
uv sync
uv run pytest -q

# Optional: install PyTorch & PyTorch Geometric for GNN training scripts
uv sync --extra gnn

# Optional: install Planetary Computer STAC & rasterio for Region 2 raw ingestion
uv sync --extra gnn --extra ingest
```
