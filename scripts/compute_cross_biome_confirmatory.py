"""Compute locked 4-test cross-biome Holm-Bonferroni confirmatory table, 5-biome master summary,
120-triplet 3-seed instability audit, and 12 biome-year density correlation."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

CANONICAL_ORDER = [
    "fwi_raw",
    "persistence_7d",
    "heuristic_firms",
    "logreg_full_35",
    "lightgbm_base_25",
    "lightgbm_tuned",
    "lightgbm_full_35_fwi",
    "lightgbm_full_38_2hop",
    "xgboost_tuned",
    "mlp_tuned",
    "cnn_3x3_tuned",
    "gatv2_1layer",
    "gatv2_topo_only",
    "gatv2_dist_only",
    "gatv2_elev_only",
    "gatv2_nowind",
    "gatv2_full_tuned",
]


def holm_bonferroni(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n - rank) * float(p[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def build_confirmatory_table() -> pd.DataFrame:
    prereg = yaml.safe_load((ROOT / "configs" / "preregistration_r3_r4.yaml").read_text(encoding="utf-8"))
    alpha = float(prereg["primary_confirmatory_hypothesis"]["multiplicity_family"]["alpha"])
    contrasts = [tuple(c) for c in prereg["primary_confirmatory_hypothesis"]["primary_contrasts_per_biome"]]
    slug_map = {
        "region3_chaco_seco": ("chaco_seco", "Gran Chaco Seco"),
        "region4_delta_parana": ("delta_parana", "Delta del Parana"),
    }

    rows: list[dict[str, Any]] = []
    for reg_entry in prereg["selection_rule"]["selected_regions"]:
        rkey = str(reg_entry["key"])
        slug, rname = slug_map[rkey]
        exb = pd.read_csv(TABLES / f"{slug}_q1_exante_bootstrap.csv")
        by_yr = pd.read_csv(TABLES / f"{slug}_q1_by_year.csv")
        yr_h30 = by_yr[by_yr["scope"] == "high_ge30"]

        for ma, mb in contrasts:
            sub = exb[(exb["stratum"] == "high_ge30") & (exb["model_a"] == ma) & (exb["model_b"] == mb)]
            if len(sub) != 1:
                raise RuntimeError(f"Expected 1 row for {slug} {ma} vs {mb} in high_ge30, found {len(sub)}")
            r = sub.iloc[0]
            n_days = int(r["n_days"])
            positives = int(r["positives"])

            yr_cols: dict[str, float] = {}
            for y in (2022, 2023, 2024):
                ra = yr_h30[(yr_h30["year"] == y) & (yr_h30["model"] == ma)]
                rb = yr_h30[(yr_h30["year"] == y) & (yr_h30["model"] == mb)]
                yr_cols[f"ap_a_{y}"] = float(ra.iloc[0]["ap"]) if len(ra) == 1 else float("nan")
                yr_cols[f"ap_b_{y}"] = float(rb.iloc[0]["ap"]) if len(rb) == 1 else float("nan")

            rows.append(
                {
                    "region_key": rkey,
                    "biome": rname,
                    "slug": slug,
                    "stratum": "high_ge30",
                    "n_days": n_days,
                    "positives": positives,
                    "positives_per_day": float(positives / max(1, n_days)),
                    "model_a": ma,
                    "model_b": mb,
                    "ap_a": float(r["ap_a"]),
                    "ap_b": float(r["ap_b"]),
                    "delta_ap": float(r["delta_ap"]),
                    "ci95_low_7d": float(r["ci95_low_7d"]),
                    "ci95_high_7d": float(r["ci95_high_7d"]),
                    "p_ap_7d": float(r["p_ap_7d"]),
                    "ci95_low_14d": float(r["ci95_low_14d"]),
                    "ci95_high_14d": float(r["ci95_high_14d"]),
                    "p_ap_14d": float(r["p_ap_14d"]),
                    "delta_p10": float(r["delta_p10"]),
                    "p_p10_7d": float(r["p_p10_7d"]),
                    "p_p10_14d": float(r["p_p10_14d"]),
                    "seed_delta_mean": float(r["seed_delta_mean"]),
                    "seed_delta_sd": float(r["seed_delta_sd"]),
                    "paired_t_p": float(r["paired_t_p"]),
                    "wilcoxon_p": float(r["wilcoxon_p"]),
                    **yr_cols,
                }
            )

    df = pd.DataFrame(rows)
    assert len(df) == 4, f"Expected locked family size 4, got {len(df)}"
    df["p_holm4_ap_7d"] = holm_bonferroni(df["p_ap_7d"].to_numpy())
    df["p_holm4_ap_14d"] = holm_bonferroni(df["p_ap_14d"].to_numpy())
    df["p_holm4_p10_7d"] = holm_bonferroni(df["p_p10_7d"].to_numpy())
    df["p_holm4_p10_14d"] = holm_bonferroni(df["p_p10_14d"].to_numpy())

    verdicts = []
    directions = []
    for _, row in df.iterrows():
        confirmed = (
            row["delta_ap"] > 0.0
            and row["p_holm4_ap_7d"] < alpha
            and row["p_holm4_ap_14d"] < alpha
            and row["seed_delta_mean"] > 0.0
        )
        verdicts.append("confirmed" if confirmed else "null_or_refuted")
        directions.append("gatv2_higher" if row["delta_ap"] > 0.0 else "baseline_higher")
    df["direction"] = directions
    df["prereg_verdict"] = verdicts
    return df


def _load_master_rows(include_r5: bool) -> pd.DataFrame:
    r1_primary_map = {
        "fwi_raw": "fwi_raw",
        "persistence_7d": "persistence_7d",
        "heuristic_firms": "heuristic_firms",
        "lightgbm_tuned": "lightgbm_full_35",
        "lightgbm_full_35_fwi": "lightgbm_full_35_fwi",
        "xgboost_tuned": "xgboost_full_35",
        "cnn_3x3_tuned": "cnn_3x3_full_35",
        "gatv2_full_tuned": "gatv2_full_35",
    }
    r1_fallback_map = {
        "logreg_full_35": "logreg_full_35",
        "lightgbm_base_25": "lightgbm_base_25",
        "mlp_tuned": "mlp:full_35",
        "gatv2_topo_only": "gatv2_noedge_attr:full_35",
        "gatv2_nowind": "gatv2_nowind:full_35",
    }

    rows: list[dict[str, Any]] = []
    r1_addon = pd.read_csv(TABLES / "region1_q1_wf_addons_summary.csv").set_index("model")
    r1_all = pd.read_csv(TABLES / "all_models_summary.csv").set_index("model_id")

    for mc in CANONICAL_ORDER:
        if mc in r1_primary_map and r1_primary_map[mc] in r1_addon.index:
            src_m = r1_primary_map[mc]
            r = r1_addon.loc[src_m]
            rows.append(
                {
                    "biome": "region1_cordoba",
                    "biome_role": "primary_sparse_development",
                    "model_canonical": mc,
                    "source_model": src_m,
                    "source_table": "region1_q1_wf_addons_summary.csv",
                    "n_seeds": int(r["n_seeds"]),
                    "ap_seed_mean": float(r["ap_seed_mean"]),
                    "ap_seed_std": float(r["ap_seed_std"]),
                    "ap_ensemble": float(r["ap_ensemble"]),
                    "ap_ci95_low": float(r["ap_ci95_low"]),
                    "ap_ci95_high": float(r["ap_ci95_high"]),
                    "roc_auc": float(r["roc_auc"]),
                    "p_at_10": float(r["p_at_10"]),
                    "hits_at_10": int(r["hits_at_10"]),
                    "brier": float(r["brier"]),
                    "ece_15": float(r["ece_15"]),
                    "mean_runtime_sec": float(r["mean_runtime_sec"]),
                }
            )
        elif include_r5 and mc in r1_fallback_map and r1_fallback_map[mc] in r1_all.index:
            src_m = r1_fallback_map[mc]
            r = r1_all.loc[src_m]
            rows.append(
                {
                    "biome": "region1_cordoba",
                    "biome_role": "primary_sparse_development",
                    "model_canonical": mc,
                    "source_model": src_m,
                    "source_table": "all_models_summary.csv",
                    "n_seeds": int(r["n_seeds"]),
                    "ap_seed_mean": float(r["ap_seed_mean"]),
                    "ap_seed_std": float(r["ap_seed_std"]),
                    "ap_ensemble": float(r["ap_ensemble"]),
                    "ap_ci95_low": float(r["ap_ci95_low"]),
                    "ap_ci95_high": float(r["ap_ci95_high"]),
                    "roc_auc": float(r["roc_auc"]),
                    "p_at_10": float(r["p_at_10"]),
                    "hits_at_10": int(r["hits_at_10"]),
                    "brier": float(r["brier_platt"]),
                    "ece_15": float(r["ece_platt"]),
                    "mean_runtime_sec": float(r["runtime_sec"]),
                }
            )

    sources = [
        ("region2_corrientes", "exploratory_discovery_wetland", TABLES / "corrientes_q1_summary.csv"),
        ("region3_chaco_seco", "confirmatory_1_dry_forest", TABLES / "chaco_seco_q1_summary.csv"),
        ("region4_delta_parana", "confirmatory_2_wetland", TABLES / "delta_parana_q1_summary.csv"),
    ]
    if include_r5:
        sources.append(
            ("region5_chaco_oriental", "exploratory_high_density_stress_test", TABLES / "chaco_oriental_q1_summary.csv")
        )

    for biome, role, csv_path in sources:
        df = pd.read_csv(csv_path).set_index("model")
        for mc in CANONICAL_ORDER:
            if mc not in df.index:
                continue
            r = df.loc[mc]
            rows.append(
                {
                    "biome": biome,
                    "biome_role": role,
                    "model_canonical": mc,
                    "source_model": mc,
                    "source_table": csv_path.name,
                    "n_seeds": int(r["n_seeds"]),
                    "ap_seed_mean": float(r["ap_seed_mean"]),
                    "ap_seed_std": float(r["ap_seed_std"]),
                    "ap_ensemble": float(r["ap_ensemble"]),
                    "ap_ci95_low": float(r["ap_ci95_low"]),
                    "ap_ci95_high": float(r["ap_ci95_high"]),
                    "roc_auc": float(r["roc_auc"]),
                    "p_at_10": float(r["p_at_10"]),
                    "hits_at_10": int(r["hits_at_10"]),
                    "brier": float(r["brier"]),
                    "ece_15": float(r["ece_15"]),
                    "mean_runtime_sec": float(r["mean_runtime_sec"]),
                }
            )
    return pd.DataFrame(rows)


def build_seed_triplet_instability() -> pd.DataFrame:
    """Enumerate all C(10,3)=120 3-seed triplets for GATv2 Full minus Topo-Only across R2-R5."""
    rows = []
    for biome, slug in [
        ("region2_corrientes", "corrientes"),
        ("region3_chaco_seco", "chaco_seco"),
        ("region4_delta_parana", "delta_parana"),
        ("region5_chaco_oriental", "chaco_oriental"),
    ]:
        df = pd.read_csv(TABLES / f"{slug}_q1_by_seed.csv")
        full = df[df["model"] == "gatv2_full_tuned"].set_index("seed")["ap"]
        topo = df[df["model"] == "gatv2_topo_only"].set_index("seed")["ap"]
        seeds = sorted(set(full.index).intersection(topo.index))
        assert len(seeds) == 10, f"Expected 10 shared seeds for {slug}, got {len(seeds)}"
        diffs_all = np.array([float(full.loc[s] - topo.loc[s]) for s in seeds], dtype=np.float64)
        triplet_means = np.array([np.mean(list(c)) for c in itertools.combinations(diffs_all, 3)], dtype=np.float64)
        assert len(triplet_means) == 120
        rows.append(
            {
                "biome": biome,
                "slug": slug,
                "n_seeds": len(seeds),
                "n_triplets": len(triplet_means),
                "full_10seed_mean_diff": float(diffs_all.mean()),
                "full_10seed_sd_full": float(full.loc[seeds].std(ddof=1)),
                "full_10seed_sd_topo": float(topo.loc[seeds].std(ddof=1)),
                "triplet_min": float(triplet_means.min()),
                "triplet_max": float(triplet_means.max()),
                "pct_ge_pos_005": float((triplet_means >= 0.005).mean() * 100.0),
                "pct_le_neg_005": float((triplet_means <= -0.005).mean() * 100.0),
                "pct_positive": float((triplet_means > 0.0).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def build_density_correlation() -> pd.DataFrame:
    """Build 12 biome-year table (R2-R5 x 2022-2024, high_ge30) with Spearman/Pearson correlations."""
    rows = []
    for biome, slug in [
        ("region2_corrientes", "corrientes"),
        ("region3_chaco_seco", "chaco_seco"),
        ("region4_delta_parana", "delta_parana"),
        ("region5_chaco_oriental", "chaco_oriental"),
    ]:
        df = pd.read_csv(TABLES / f"{slug}_q1_by_year.csv")
        h = df[df["scope"] == "high_ge30"]
        for yr in (2022, 2023, 2024):
            sub = h[h["year"] == yr].set_index("model")
            if len(sub) == 0:
                continue
            n_days = int(sub.loc["gatv2_full_tuned", "n_days"])
            pos = int(sub.loc["gatv2_full_tuned", "positives"])
            ap_gat = float(sub.loc["gatv2_full_tuned", "ap"])
            ap_lgb = float(sub.loc["lightgbm_tuned", "ap"])
            ap_cnn = float(sub.loc["cnn_3x3_tuned", "ap"])
            rows.append(
                {
                    "biome": biome,
                    "slug": slug,
                    "year": int(yr),
                    "n_days": n_days,
                    "positives": pos,
                    "pos_per_day": float(pos / max(1, n_days)),
                    "ap_gatv2": ap_gat,
                    "ap_lgb": ap_lgb,
                    "ap_cnn": ap_cnn,
                    "delta_gat_lgb": ap_gat - ap_lgb,
                    "delta_gat_cnn": ap_gat - ap_cnn,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    df_conf = build_confirmatory_table()
    conf_path = TABLES / "cross_biome_confirmatory_holm4.csv"
    df_conf.to_csv(conf_path, index=False)

    df_master4 = _load_master_rows(include_r5=False)
    master4_path = TABLES / "four_biome_master_summary.csv"
    df_master4.drop(columns=["source_table"]).to_csv(master4_path, index=False)

    df_master5 = _load_master_rows(include_r5=True)
    master5_path = TABLES / "five_biome_master_summary.csv"
    df_master5.to_csv(master5_path, index=False)

    df_trip = build_seed_triplet_instability()
    trip_path = TABLES / "seed_triplet_instability.csv"
    df_trip.to_csv(trip_path, index=False)

    df_dens = build_density_correlation()
    dens_path = TABLES / "cross_biome_density_correlation.csv"
    df_dens.to_csv(dens_path, index=False)

    print("=== HYPOTHESIS-LOCKED 4-TEST CROSS-BIOME CONFIRMATORY TABLE (Holm-Bonferroni, alpha=0.05) ===")
    cols = [
        "biome", "n_days", "positives", "model_a", "model_b", "ap_a", "ap_b",
        "delta_ap", "p_holm4_ap_7d", "p_holm4_ap_14d", "paired_t_p", "wilcoxon_p",
        "direction", "prereg_verdict",
    ]
    print(df_conf[cols].to_string(index=False))
    print(f"\nCONFIRMED: {int((df_conf['prereg_verdict'] == 'confirmed').sum())} / {len(df_conf)}")

    print("\n=== FIVE-BIOME MASTER AP ENSEMBLE PIVOT ===")
    piv = df_master5.pivot(index="model_canonical", columns="biome", values="ap_ensemble")
    piv = piv.reindex([m for m in CANONICAL_ORDER if m in piv.index])
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== 120-TRIPLET 3-SEED INSTABILITY (GATv2 Full - Topo-Only) ===")
    print(df_trip.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 12 BIOME-YEARS (high_ge30) & DENSITY CORRELATIONS ===")
    print(df_dens.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    rho_all, p_rho_all = spearmanr(df_dens["pos_per_day"], df_dens["delta_gat_lgb"])
    r_all, p_r_all = pearsonr(df_dens["pos_per_day"], df_dens["delta_gat_lgb"])
    no_c22 = df_dens[~((df_dens["slug"] == "corrientes") & (df_dens["year"] == 2022))]
    rho_no, p_rho_no = spearmanr(no_c22["pos_per_day"], no_c22["delta_gat_lgb"])
    r_no, p_r_no = pearsonr(no_c22["pos_per_day"], no_c22["delta_gat_lgb"])
    print(f"\nAll 12 biome-years: Spearman rho={rho_all:.4f} (p={p_rho_all:.4f}), Pearson r={r_all:.4f} (p={p_r_all:.4f})")
    print(f"Excl. Corrientes 2022 (11): Spearman rho={rho_no:.4f} (p={p_rho_no:.4f}), Pearson r={r_no:.4f} (p={p_r_no:.4f})")

    print("\n=== CNN 3x3 SPEEDUP RATIOS (GATv2 Full / CNN 3x3) ===")
    for b in ["region1_cordoba", "region2_corrientes", "region3_chaco_seco", "region4_delta_parana", "region5_chaco_oriental"]:
        t_gat = float(df_master5[(df_master5["biome"] == b) & (df_master5["model_canonical"] == "gatv2_full_tuned")]["mean_runtime_sec"].iloc[0])
        t_cnn = float(df_master5[(df_master5["biome"] == b) & (df_master5["model_canonical"] == "cnn_3x3_tuned")]["mean_runtime_sec"].iloc[0])
        print(f"  {b}: GAT={t_gat:.1f}s / CNN={t_cnn:.1f}s = {t_gat/t_cnn:.2f}x")

    print(f"\nSaved:\n  {conf_path}\n  {master4_path}\n  {master5_path}\n  {trip_path}\n  {dens_path}")


if __name__ == "__main__":
    main()
