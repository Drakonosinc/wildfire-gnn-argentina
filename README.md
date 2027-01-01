# A Hypothesis-Locked Multi-Biome Protocol for Fairly Benchmarking Graph Neural Networks, Convolutional Grids, and Gradient-Boosted Trees in Daily Wildfire Forecasting

[![CI](https://github.com/Drakonosinc/wildfire-gnn-argentina/actions/workflows/ci.yml/badge.svg)](https://github.com/Drakonosinc/wildfire-gnn-argentina/actions/workflows/ci.yml)

**Author:** Esteban Matías Cancino (`Independent Researcher, Argentina`)  
**ORCID:** [0009-0007-2447-1199](https://orcid.org/0009-0007-2447-1199)  
**Email:** `mat20can@gmail.com`  
**Repository:** [https://github.com/Drakonosinc/wildfire-gnn-argentina](https://github.com/Drakonosinc/wildfire-gnn-argentina)  

Clean, modular, and reproducible benchmark codebase for daily next-day new-burn forecasting ($t \to t+1$, MODIS MCD64A1 `new_burn_event`) across five contrasting Argentine fire regimes ($8{,}618{,}750$ primary cell-days plus $912{,}500$ frozen 2025 out-of-time cell-days across R2–R5; **$9.53\text{M}$ total**; $25 \times 25$ grid, $625$ nodes, $4{,}704$ directed Queen-contiguity edges):

1. **R1 — Córdoba–San Luis Sierras (Semi-Arid Central Argentina; Primary Dev + OOT):** `[-34.5, -31.0] × [-66.5, -63.5]`, 2016-09-26 to 2026-07-29 (`3,594` days, `5,769` positives, `0.257%` full-period prevalence).
2. **R2 — Corrientes / Esteros del Iberá (Subtropical Wetlands; Exploratory Discovery):** `[-30.0, -26.5] × [-59.0, -56.0]`, 2018-01-09 to 2024-12-31 (`2,549` days, `44,809` positives, `2.813%` prevalence).
3. **R3 — Gran Chaco Seco (Subtropical Dry Forest; Confirmatory #1):** `[-27.5, -24.0] × [-64.5, -61.5]`, 2018-01-09 to 2024-12-31 (`2,549` days, `17,179` positives, `1.078%` prevalence).
4. **R4 — Delta del Paraná (Floodplain Wetlands; Confirmatory #2):** `[-34.5, -31.0] × [-61.5, -58.5]`, 2018-01-09 to 2024-12-31 (`2,549` days, `8,340` positives, `0.523%` prevalence).
5. **R5 — Chaco Oriental / Formosa (Humid Savanna/Forest; Exploratory High-Density Stress Test):** `[-26.5, -23.0] × [-61.5, -58.5]`, 2018-01-09 to 2024-12-31 (`2,549` days, `46,643` positives, `2.928%` prevalence; `263` WF days $\ge 30$).

Regions 2–5 are ingested strictly from credential-free open endpoints (NASA FIRMS annual country CSV archives, Microsoft Planetary Computer STAC `modis-64A1-061` and `nasadem`, and NASA POWER daily meteorology).

## Core Empirical Findings
- **Hypothesis-locked confirmatory test (`m=4`, Holm–Bonferroni $\alpha = 0.05$, `high_ge30`):** **`0 / 4` confirmed** for GATv2 superiority (`configs/preregistration_r3_r4.yaml`, locked in local version control prior to ingesting R3 and R4). Tuned `LightGBM` outperformed `GATv2 Full` in **R3 Gran Chaco Seco** (`0.1586` vs. `0.1293`, $p_{\text{Holm4}} = 0.0004$ on both 7d and 14d blocks, $p_t = 6.3\times 10^{-5}$) and was numerically higher in **R4 Delta del Paraná** (`0.4461` vs. `0.4280`, $p_{\text{Holm4}} = 0.0483$ [7d] / `0.0627` [14d], $p_t = 0.0003$).
- **Exploratory high-density stress test (R5 Chaco Oriental):** With more total positives (`46,643` vs. `44,809`), higher full-period prevalence (`2.928%` vs. `2.813%`), and more `high_ge30` days (`263` vs. `210`)---though intermediate per-day burn density inside `high_ge30` (`27.0` vs. `40.7` pos./day in R2)---both **`LightGBM`** (`0.1575`, $p_{\text{Holm}} = 0.0090/0.0102$) and **`CNN 3×3`** (`0.1616`, $p_{\text{Holm}} = 0.0115/0.0785$) outperformed **`GATv2 Full`** (`0.1439`) inside `high_ge30`. Across the 12 biome-years (R2–R5 × 2022–2024), excluding R2-2022 collapses the density vs. $\Delta$AP correlation to zero (Spearman $\rho = 0.036$, $p = 0.915$), providing no evidence for a monotonic raw-density explanation.
- **Exploratory operational 7-day FIRMS history (`full_35_hist`, 39 features):** Adding four strictly causal exponentially decayed prior-7-day FIRMS channels ($\lambda = 0.7$, lags $t-7\dots t-1$, zero burned-area labels) lifted ensemble AP by **`+20.3%` to `+63.0%` across all 20/20 biome–family pairs** (per-biome $m=12$ Holm floor $p_{\text{Holm}} = 0.0012$; global $m=60$ $p_{\text{Holm}} \le 0.006$; $B = 10{,}000$). Operational `full_35_hist` **numerically exceeded** retrospective 7-day MCD64A1 burn persistence (`persistence_7d`) across all 4 ML families in **R1** (`LightGBM+hist`: `0.2448` vs. `0.1942`) and **R4** (`LightGBM+hist`: `0.3667` vs. `0.3402`; non-significant, $p_{\text{Holm}} = 0.21\text{–}1.00$), and closed `19.7%–46.8%` of the gap in R2, R3, and R5.
- **10-seed edge ablations, 3-seed instability, and efficiency:** Over 10 shared seeds, edge attributes added no consistent gain over topology-only `GATv2`. Enumerating all $\binom{10}{3} = 120$ 3-seed triplets shows `22.5%` false lifts $\ge +0.005$ in R2 (true 10-seed diff `-0.0007`). The matched residual `CNN 3×3` ran **`12×–24×` faster** than `GATv2 Full` across all five biomes (R1 `14.1×`, R2 `24.3×`, R3 `22.1×`, R4 `15.1×`, R5 `12.1×`).
- **Thinning controls & frozen 2025–2026 holdout (R1):** Under 5-draw thinning on R2 (`~1,460 → 306.3` days), `LightGBM` stayed stable (`0.1984 → 0.1869–0.1930`), `CNN 3×3` dropped moderately (`0.2308 → 0.1864–0.1926`), and `GATv2 Full` degraded sharply (`0.2360 → 0.1418–0.1751`). On R1's frozen holdout, GBDTs led Top-10 operational hits (`firms_511d`: `92` vs. `54`, $p_{\text{Holm}} = 0.019$; `full_540d`: `92` vs. `58`, $p_{\text{Holm}} = 0.161$), while AP differences were non-significant (`0.0669` vs. `0.0545`, $p_{\text{Holm}} = 1.0$).
- **Q1 robustness audit suite (B1–B5; `scripts/run_q1_bulletproofing.py`, `scripts/run_b5_sentinel2_dnbr.py`, `scripts/run_b5_sentinel2_refined.py`):**
  - **B1a — Joint pixel-level MCD64A1 `QA` bits 0–3 & multi-threshold uncertainty (R2, R4):** `100.0%` of burned 500 m pixels pass `(QA & 0x03) == 0x03` (`200,182/200,182` R2; `45,087/45,087` R4; `0` invalid; `0` bit-2 shortened period; bit-3 contextual relabelling: `1.84%` R2, `2.20%` R4). All **`24/24`** `+Hist7d` lifts hold across `unc <= 1d, 2d, 3d` ($p_{\text{Holm}} = 0.0008$, 7d & 14d blocks); at `unc <= 1d` in R4 all 4 ML families beat `persistence_7d` (`0.1413`).
  - **B1b — Strictly VIIRS-only (zero MODIS; R1, R2, R4):** Removing `100%` of MODIS active-fire inputs preserves all `12/12` `+Hist7d` lifts ($p_{\text{Holm}} = 0.0008$; `+17.6%` to `+53.1%` AP), and R4 `LightGBM+hist` (`0.3448`) still numerically exceeds retrospective `persistence_7d` (`0.3402`).
  - **B2 — NASA POWER `time-standard=UTC` & causal-met cutoffs:** Daily UTC vs. LST agrees at `r = 0.955–0.997` (`max |ΔAP| <= 0.0069`), and dropping day-$t$ `lag-0` weather across R1's `1200–2359 UTC` cutoffs shifts AP by at most `±0.0038`.
  - **B3 — 4-quadrant buffered spatial CV (R2–R5):** `day-t` ML falls below zero-ML `heuristic_firms` in 3/4 biomes, whereas `+Hist7d` lifts **all `16/16` pairs above the heuristic**.
  - **B4 — Exploratory frozen 2025 OOT holdout (R2–R5, `912,500` new cell-days; full-calendar block bootstrap, `m=8` local & `m=32` global Holm):** **`0/4` significant GATv2 wins over LightGBM** globally or on `high_ge30`. For `high_ge30`, 7d/14d circular blocks are drawn from the full 365-day calendar with stratum masking applied inside each block (`92.9%–100%` valid replicates). In R5 `high_ge30` (`50d/244 pos`), `LightGBM+hist` (`0.1496`) beats `GATv2+hist` (`0.0845`) at $p_{\text{Holm8}} = 0.0072/0.0152$ and $p_{\text{Holm32}} = 0.0270$ (7d) / `0.0570` (14d). Note small `high_ge30` sample sizes in R3 (`41d/56 pos`) and R4 (`50d/14 pos`). In discovery biome R2, GATv2 beat CNN `3×3` on `+Hist7d` globally ($p_{\text{Holm32}} = 0.0032$) and on `high_ge30` ($p_{\text{Holm32}} = 0.0155/0.0032$), while tying LightGBM AP (`0.1756`, $p_{\text{Holm32}} = 1.0$) with 72 fewer Top-10 hits (`411` vs. `483`, $p = 0.0001$). All `24,876` burned 2025 pixels across R2–R5 are `100.0%` QA-valid (`0` invalid, `0` bit-2; `2.3%–5.9%` bit-3), and QA-harmonized R2/R4 runs preserve the main architecture-level conclusions (no robust GATv2 advantage over LightGBM), while individual `+Hist7d` lifts vary across biomes/families (non-significant for CNN in R2 and all families in sparse 2025 R4).
  - **B5 — Exploratory external Sentinel-2 L2A `dNBR_p95` evaluation (ex-ante VIIRS, dual SCL, `5×5` spatial blocks, `max_t p_t` sensitivity; R2, R4):** Conditional on the top-3 monthly VIIRS peak months (`2022–2024`) with `>=50%` strict `SCL {4,5}` coverage (`R2: 2022-02, 2022-01, 2023-02`; `R4: 2022-08, 2022-09, 2023-01`; deterministic `(cloud_cover, item.id)` scene stacking). Strict `SCL {4,5}` vs. `SCL {4,5,7}` agree within $|\Delta\text{AP}| \le 0.0026$ (R2) and $\le 0.0075$ (R4). Under strict `SCL {4,5}`, uncalibrated `dNBR_p95` separates MCD64A1 in R2 (`1,184` cells, `AUC = 0.784`, $p = 5.15\times10^{-64}$) and R4 (`1,502` cells, pooled `AUC = 0.588`, $p = 3.86\times10^{-4}$; winter `2022-08`: `0.745`, summer `2023-01`: `0.635`, spring `2022-09`: `0.405`). VIIRS-only models (trained on MCD64A1) evaluated externally with `5×5` spatial macro-block clustering (`25` blocks; handles spatial/repeated-location correlation, not region-wide monthly shocks from 3 episodes) retain all R2 `+Hist7d` lifts for LGB/XGB/CNN ($p_{\text{Holm}} = 0.0008$), while `CNN+hist` vs. `GATv2+hist` is non-significant (`p_Holm = 0.531/0.569`). Under an alternative `max_t p_t` peak daily risk score aggregation sensitivity (avoiding the daily independence assumption of `1 - prod(1 - p_t)`), all three R2 `+Hist7d` lifts remain $p_{\text{Holm}} = 0.0008$, `CNN+hist ≈ GATv2+hist` (`p_Holm = 0.691`), and `GATv2+hist` vs. `LightGBM+hist` becomes non-significant (`p_Holm = 0.134`).

## Repository Layout
```text
paper_gnn/
├── configs/
│   ├── experiment.yaml                      # Regions (R1–R5), features, splits & canonical hyperparameters
│   └── preregistration_r3_r4.yaml           # Locked m=4 confirmatory protocol for R3 & R4
├── results/
│   └── tables/                              # Verified CSV/JSON experiment summaries, bootstraps & audit tables
├── scripts/
│   ├── prepare_data.py                      # Region 1 bundle download, alignment & integrity validation
│   ├── run_tabular_benchmarks.py            # Region 1 Walk-Forward, OOT, bootstrap, subgroups & latency runs
│   ├── run_gnn_colab.py                     # Region 1 GNN Walk-Forward, OOT & attention/edge-ablation suite
│   ├── run_q2_hardening.py                  # UTC cutoffs, 4-quadrant spatial CV & R1→R2 zero-shot transfer
│   ├── run_reviewer_hardening.py            # Corrientes 2-hop GBDT, 1-layer GATv2 & stratification helpers
│   ├── run_corrientes_v2_final.py           # R2-tuned GBDTs, [d]/[dz] ablations & B=10,000 bootstrap helper
│   ├── run_corrientes_v3_audit.py           # R2 audit suite & volume-vs-prevalence controls
│   ├── run_region1_q1_addons.py             # R1 WF/OOT CNN 3x3, Canadian FWI, persistence_7d & B=10k bootstrap
│   ├── run_biome_q1_suite.py                # Unified 10-seed matched 6-config tuning Q1 suite (R2, R3, R4, R5)
│   ├── run_firms_hist_all_biomes.py         # Operational 7-day FIRMS history benchmark (R1–R5 + R1 OOT)
│   ├── compute_cross_biome_confirmatory.py  # Locked m=4 Holm table, 5-biome master, 120-triplet & density audits
│   ├── plot_q1_four_biome_figures.py        # Arial TrueType vector figure generator (6 main + 2 ESM figures)
│   ├── build_esm_and_blinded.py             # Builds anonymized manuscript & Supplementary Material LaTeX
│   ├── colab_q1_runner.py                   # Reproducible Colab GPU orchestrator for Q1 multi-biome suite
│   └── (additional legacy/helper runners)
├── src/wildfire_gnn/
│   ├── data.py                              # Loaders, FIRMS spatial/UTC binning, leak-free scalers & splits
│   ├── fwi.py                               # Canadian FWI, causal 7d burn persistence & FIRMS history features
│   ├── metrics.py                           # AP, ROC-AUC, Brier, ECE, Platt/prior calibration, block bootstrap
│   ├── baselines.py                         # Deterministic FIRMS heuristic, LogReg, LightGBM, XGBoost
│   ├── models_gnn.py                        # WildfireMLP, WildfireCNN, WildfireGCN, WildfireGraphSAGE, WildfireGATv2
│   └── region2_ingest.py                    # Credential-free ingestion for R2–R5 (FIRMS, STAC, NASA POWER)
├── scripts/run_q1_bulletproofing.py         # Audits B1-B4 (pixel-joint QA, VIIRS-only, UTC, spatial CV, OOT-2025)
├── scripts/run_b5_sentinel2_dnbr.py         # Audit B5: Sentinel-2 L2A dNBR mosaics & agreement (R2, R4)
├── scripts/run_b5_sentinel2_refined.py      # Audit B5: Refined dNBR>=0.35/0.40 VIIRS-only eval (cached S2)
├── scripts/plot_q1_bulletproofing_figure.py # Arial TrueType Fig. 7 & Fig. S3 generator from bulletproof_*.csv
├── tests/test_pipeline.py                   # Unit tests (14/14): splits, causality, QA, bootstraps, scene order & Holm
└── pyproject.toml                           # Project dependencies and optional [gnn] / [ingest] extras
└── LICENSE                                  # MIT License
```

## Reproducibility Scope
- **Full 5-biome reproducibility (R1–R5):** Open-endpoint ingestion and 10-seed training for **R2–R5** (`src/wildfire_gnn/region2_ingest.py`, `scripts/run_biome_q1_suite.py`), operational 7-day FIRMS history across R1–R5 (`scripts/run_firms_hist_all_biomes.py`), cross-biome confirmatory/master/triplet/density audits (`scripts/compute_cross_biome_confirmatory.py`), all unit tests (`tests/test_pipeline.py`), vector figure generation from frozen CSVs (`scripts/plot_q1_four_biome_figures.py`), and all frozen CSV/JSON tables in `results/tables/` are included in this public MIT-licensed repository.
- **Region 1 pre-aligned arrays (including the 2025–2026 frozen holdout):** `uv run python scripts/prepare_data.py` downloads and SHA-256-verifies `region1_data_bundle.zip` (`26.4 MiB`, built from public NASA FIRMS, MODIS MCD64A1, NASADEM, and NASA POWER datasets) directly from [GitHub Release `v1.3.1`](https://github.com/Drakonosinc/wildfire-gnn-argentina/releases/tag/v1.3.1), enabling full end-to-end reproduction of all five biomes without Google Drive credentials.

## Quick Start
```powershell
# Core environment, unit tests (14 passed), and confirmatory/master table verification
uv sync
uv run pytest -q
uv run python scripts/compute_cross_biome_confirmatory.py

# Download and SHA-256-verify Region 1 pre-aligned arrays (26.4 MiB) from Release v1.3.1
uv run python scripts/prepare_data.py

# Optional: install PyTorch & PyTorch Geometric for GPU neural training scripts
uv sync --extra gnn

# Optional: install Planetary Computer STAC & rasterio for R2–R5 raw ingestion
uv sync --extra gnn --extra ingest
```
