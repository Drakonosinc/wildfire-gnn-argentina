# When Do Graph Neural Networks Outperform Gradient-Boosted Trees in Daily Wildfire Prediction? Evidence Across Two Contrasting Argentine Biomes

**Author:** Esteban Matías Cancino (`Independent Researcher, Argentina`)  
**ORCID:** [0009-0007-2447-1199](https://orcid.org/0009-0007-2447-1199)  
**Email:** `mat20can@gmail.com`  
**Repository:** [https://github.com/Drakonosinc/wildfire-gnn-argentina](https://github.com/Drakonosinc/wildfire-gnn-argentina)  
**Target Venue:** *Modeling Earth Systems and Environment* (Springer Nature — Scopus Q2, \$0 Traditional Subscription route)

Clean, modular, and reproducible empirical benchmark codebase for daily next-day new-burn forecasting ($t \to t+1$, MODIS MCD64A1 `new_burn_event`) across two contrasting Argentine fire regimes:

1. **Region 1 — Córdoba / San Luis Sierras (Semi-Arid Central Argentina):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ directed spatial edges, $\text{lat} \in [-34.5, -31.0]$, $\text{lon} \in [-66.5, -63.5]$), 2016-09-26 to 2026-07-29 ($3{,}594$ input days, $5{,}769$ positives, $0.257\%$ prevalence).
2. **Region 2 — Corrientes / Esteros del Iberá (Humid Subtropical Wetlands & Grasslands):** $25 \times 25$ grid ($625$ nodes, $4{,}704$ edges, $\text{lat} \in [-30.0, -26.5]$, $\text{lon} \in [-59.0, -56.0]$), 2018-01-09 to 2024-12-31 ($2{,}549$ input days, $44{,}809$ positives, $2.813\%$ prevalence — ${\sim}11\times$ higher fire density), constructed strictly from open credential-free endpoints (NASA FIRMS country archives, Planetary Computer STAC `modis-64A1-061` & `nasadem`, and NASA POWER).

## Core Empirical Finding
Under symmetric 5-seed Walk-Forward evaluation (2022–2024), strict causal 180-day validation, Platt probability calibration, 7-day moving-block bootstrap ($B=1{,}000$), intra-day UTC cutoff experiments (`1200–2359 UTC`), 4-quadrant buffered spatial block holdouts, and cross-biome validation:
- **Sparse semi-arid regime (Córdoba/San Luis):** Tree ensembles (`XGBoost Full 35`: $\text{AP} = 0.1653$; `LightGBM Full 35`: $\text{AP} = 0.1650$, $P@10 = 4.01\%$) statistically match `GATv2 Full (Full 35)` ($\text{AP} = 0.1671$, $p = 0.708$) at ${\sim}8\times$ lower per-seed runtime (`XGBoost` $18.1\text{ s}$ vs. `GATv2` $142.7\text{ s}$).
- **Dense wetland/grassland regime (Corrientes):** Explicit wind-directed message passing delivers statistically significant ranking gains: `GATv2 Full (Full 35)` achieves $\text{AP} = 0.2379$ ($\text{ROC-AUC} = 0.8388$), outperforming `LightGBM (Full 35)` ($\text{AP} = 0.1993$, $\Delta\text{AP} = +0.0386$, $p = 0.024$), while `LightGBM (Full 35)` retains the highest extreme Top-10 daily alert precision ($17.39\%$ vs. $16.42\%$, $p = 0.012$).
- **Zero-shot cross-biome transfer (Region 1 $\to$ Region 2):** Standardized `Logistic Regression (Full 35)` achieves the top zero-shot AP ($0.2065$, $\text{ROC} = 0.7002$), outperforming non-linear tree and graph models under extreme $11\times$ base-rate shift.

## Repository Layout
```text
paper_gnn/
├── configs/experiment.yaml         # Single source of truth for regions, features, splits & hyperparameters
├── docs/target_journals.md         # Curated $0-APC Q2/Q3 venue guide & submission checklist
├── manuscript/                     # Complete Springer LaTeX/PDF & Word DOCX manuscript + Cover Letter
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   ├── manuscript_mese.docx
│   ├── cover_letter_mese.md
│   └── submission_guide_snapp.md
├── results/
│   ├── figures/                    # Figures 1-8 (300 DPI PNG + vector PDF)
│   └── tables/                     # Verified CSV/JSON experiment summaries & bootstrap tables
├── scripts/
│   ├── prepare_data.py             # Region 1 bundle download, alignment & integrity validation
│   ├── run_tabular_benchmarks.py   # CPU/GPU Walk-Forward, OOT, bootstrap, subgroups & latency runs
│   ├── run_gnn_colab.py            # GPU Walk-Forward, OOT & attention/edge-ablation GNN suite
│   ├── run_q2_hardening.py         # UTC cutoffs, 4-quadrant spatial CV, Corrientes transfer & Fig 5/7/8
│   ├── analyze_and_plot.py         # Paired bootstrap, Platt calibration & Figures 1-6
│   ├── build_docx.py               # Builds Word (.docx) manuscript directly from CSV tables & figures
│   ├── colab_master_runner.py      # Reproducible Colab T4 orchestrator (core suite)
│   └── colab_hardening_runner.py   # Reproducible Colab T4 orchestrator (Q2 hardening suite)
├── src/wildfire_gnn/
│   ├── data.py                     # Loaders, FIRMS spatial/UTC binning, leak-free scalers & splits
│   ├── metrics.py                  # AP, ROC-AUC, Brier, ECE, Platt/prior calibration, block bootstrap
│   ├── baselines.py                # Deterministic FIRMS heuristic, LogReg, LightGBM, XGBoost
│   ├── models_gnn.py               # WildfireMLP, WildfireGCN, WildfireGraphSAGE, WildfireGATv2
│   └── region2_ingest.py           # Credential-free Corrientes ingestion (FIRMS, STAC, NASA POWER)
└── tests/test_pipeline.py          # Unit tests for splits, UTC binning, quadrant buffer, metrics & bootstrap
```

## Quick Start
```powershell
uv sync
uv run pytest -q
```
Full GPU experiments were executed on Google Colab Tesla T4 via `scripts/colab_master_runner.py` and `scripts/colab_hardening_runner.py`.
