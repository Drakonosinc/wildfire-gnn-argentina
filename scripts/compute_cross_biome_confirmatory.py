"""Compute locked 4-test cross-biome Holm-Bonferroni confirmatory table and 4-biome master summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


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


def build_four_biome_master() -> pd.DataFrame:
    canonical_order = [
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
    r1_map = {
        "fwi_raw": "fwi_raw",
        "persistence_7d": "persistence_7d",
        "heuristic_firms": "heuristic_firms",
        "lightgbm_tuned": "lightgbm_full_35",
        "lightgbm_full_35_fwi": "lightgbm_full_35_fwi",
        "xgboost_tuned": "xgboost_full_35",
        "cnn_3x3_tuned": "cnn_3x3_full_35",
        "gatv2_full_tuned": "gatv2_full_35",
    }

    rows: list[dict[str, Any]] = []
    sources = [
        ("region1_cordoba", "primary_sparse_development", TABLES / "region1_q1_wf_addons_summary.csv", r1_map),
        ("region2_corrientes", "exploratory_discovery_wetland", TABLES / "corrientes_q1_summary.csv", None),
        ("region3_chaco_seco", "confirmatory_1_dry_forest", TABLES / "chaco_seco_q1_summary.csv", None),
        ("region4_delta_parana", "confirmatory_2_wetland", TABLES / "delta_parana_q1_summary.csv", None),
    ]
    for biome, role, csv_path, cmap in sources:
        df = pd.read_csv(csv_path).set_index("model")
        for mc in canonical_order:
            src_m = cmap.get(mc) if cmap is not None else mc
            if src_m is None or src_m not in df.index:
                continue
            r = df.loc[src_m]
            rows.append(
                {
                    "biome": biome,
                    "biome_role": role,
                    "model_canonical": mc,
                    "source_model": src_m,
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


def main() -> None:
    df_conf = build_confirmatory_table()
    conf_path = TABLES / "cross_biome_confirmatory_holm4.csv"
    df_conf.to_csv(conf_path, index=False)

    df_master = build_four_biome_master()
    master_path = TABLES / "four_biome_master_summary.csv"
    df_master.to_csv(master_path, index=False)

    print("=== PRE-REGISTERED 4-TEST CROSS-BIOME CONFIRMATORY TABLE (Holm-Bonferroni, alpha=0.05) ===")
    cols = [
        "biome",
        "n_days",
        "positives",
        "model_a",
        "model_b",
        "ap_a",
        "ap_b",
        "delta_ap",
        "p_holm4_ap_7d",
        "p_holm4_ap_14d",
        "paired_t_p",
        "wilcoxon_p",
        "direction",
        "prereg_verdict",
    ]
    print(df_conf[cols].to_string(index=False))
    n_conf = int((df_conf["prereg_verdict"] == "confirmed").sum())
    print(f"\nCONFIRMED: {n_conf} / {len(df_conf)}")

    print("\n=== FOUR-BIOME MASTER AP ENSEMBLE PIVOT ===")
    piv = df_master.pivot(index="model_canonical", columns="biome", values="ap_ensemble")
    order = [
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
    piv = piv.reindex([m for m in order if m in piv.index])
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved:\n  {conf_path}\n  {master_path}")


if __name__ == "__main__":
    main()
