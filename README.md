# Do Graph Neural Networks Outperform Gradient-Boosted Trees in Daily Wildfire Prediction? Evidence from Two Contrasting Argentine Biomes

**Author:** Esteban Matías Cancino (`Independent Researcher, Argentina`)  
**ORCID:** [0009-0007-2447-1199](https://orcid.org/0009-0007-2447-1199)  
**Email:** `mat20can@gmail.com`  
**Repository:** [https://github.com/Drakonosinc/wildfire-gnn-argentina](https://github.com/Drakonosinc/wildfire-gnn-argentina)  
**Target Venue:** *Modeling Earth Systems and Environment* (Springer Nature — Scopus Q2, \$0 Traditional Subscription route)

Clean, modular, and reproducible empirical benchmark codebase for daily next-day new-burn forecasting ($t \to t+1$, MODIS MCD64A1 `new_burn_event`) across two contrasting Argentine fire regimes:

1. **Region 1 — Córdoba / San Luis Sierras (Semi-Arid Central Argentina):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ directed spatial edges, $\text{lat} \in [-34.5, -31.0]$, $\text{lon} \in [-66.5, -63.5]$), 2016-09-26 to 2026-07-29 ($3{,}594$ input days, $5{,}769$ positives, $0.257\%$ prevalence).
2. **Region 2 — Corrientes / Esteros del Iberá (Humid Subtropical Wetlands & Grasslands):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ edges, $\text{lat} \in [-30.0, -26.5]$, $\text{lon} \in [-59.0, -56.0]$), 2018-01-09 to 2024-12-31 ($2{,}549$ input days, $44{,}809$ positives, $2.813\%$ prevalence — ${\sim}11\times$ higher fire density), constructed strictly from open credential-free endpoints (NASA FIRMS country archives, Planetary Computer STAC `modis-64A1-061` & `nasadem`, and NASA POWER).

## Core Empirical Findings
- **Sparse semi-arid regime (Córdoba/San Luis):** Tree ensembles (`XGBoost Full 35`: $\text{AP} = 0.1653$; `LightGBM Full 35`: $\text{AP} = 0.1650$, $P@10 = 4.01\%$) show no statistically significant ensemble AP difference relative to `GATv2 Full (Full 35)` ($\text{AP} = 0.1671$, $p = 0.708$, $p_{\text{Holm}} = 1.000$), surpass single-seed GATv2 ($0.1628\text{--}0.1645$ vs. $0.1588$), and run ${\sim}8\times$ faster on GPU XGBoost (`18.1 s` vs. `142.7 s`).
- **Dense wetland/grassland regime (Corrientes):** Under unified 3-seed walk-forward evaluation, 2-layer `GATv2 Full (Full 35)` reaches $\text{AP} = 0.2394$ ($\text{ROC-AUC} = 0.8405$), outperforming depth-matched `MLP` ($0.2094$, $p_{\text{Holm}}<0.001$), 1-layer `GATv2` ($0.2080$, $p_{\text{Holm}}<0.001$), topology-only `GATv2` ($0.2232$, $p_{\text{Holm}}<0.001$), `LightGBM (Full 35)` ($0.1993$, $p=0.020$, $p_{\text{Holm}}=0.060$), and 2-hop-augmented `LightGBM (Full 38)` ($0.1943$, $p=0.010$, $p_{\text{Holm}}=0.050$). Gains are driven by edge type and elevation difference (`GATv2 No-Wind` $0.2356$) on high-activity multi-front days ($\ge 20$ cells: $0.3515$ vs. $0.2937$) given ample fire-day training volume, while `LightGBM` retains higher daily Top-10 precision ($17.39\%$ vs. $16.67\%$) and excels under $10\%$ positive-day training thinning ($0.2165$ vs. $0.1926$).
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
│   ├── run_reviewer_hardening.py    # Unified R2 suite: 2-hop GBDT, 1-layer GATv2, strata & thinning
│   ├── replot_mese_figures.py       # Standalone MESE Arial TrueType figure generator from CSVs
│   ├── analyze_and_plot.py          # Paired bootstrap, Platt calibration & core statistics
│   ├── build_docx.py                # Builds Word (.docx) manuscripts directly from CSVs & figures
│   ├── colab_master_runner.py       # Reproducible Colab T4 orchestrator (core suite)
│   ├── colab_hardening_runner.py    # Reproducible Colab T4 orchestrator (Q2 hardening suite)
│   └── colab_reviewer_runner.py     # Reproducible Colab T4 orchestrator (Corrientes reviewer suite)
├── src/wildfire_gnn/
│   ├── data.py                      # Loaders, FIRMS spatial/UTC binning, leak-free scalers & splits
│   ├── metrics.py                   # AP, ROC-AUC, Brier, ECE, Platt/prior calibration, block bootstrap
│   ├── baselines.py                 # Deterministic FIRMS heuristic, LogReg, LightGBM, XGBoost
│   ├── models_gnn.py                # WildfireMLP, WildfireGCN, WildfireGraphSAGE, WildfireGATv2
│   └── region2_ingest.py            # Credential-free Corrientes ingestion (FIRMS, STAC, NASA POWER)
└── tests/test_pipeline.py           # Unit tests for splits, UTC binning, quadrant buffer, metrics & bootstrap
```

## Quick Start
```powershell
uv sync
uv run pytest -q
```
