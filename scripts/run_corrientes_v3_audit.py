"""Corrientes v3 final audit suite: unified 13-model WF, B=10000 Holm, ex-ante & ex-post strata, threshold/year breakdowns, and volume-vs-prevalence thinning controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_corrientes_v2_final import DISPLAY_NAMES, paired_block_bootstrap_mc  # noqa: E402
from run_q2_hardening import train_and_eval_gnn_general  # noqa: E402
from run_reviewer_hardening import add_2hop_firms_features, holm_bonferroni  # noqa: E402
from run_tabular_benchmarks import _run_one_split  # noqa: E402
from wildfire_gnn.baselines import run_lightgbm_fold, run_xgboost_fold  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    FoldSplits,
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.metrics import compute_fold_metrics  # noqa: E402
from wildfire_gnn.region2_ingest import build_corrientes_dataset  # noqa: E402


def _eval_subset(
    y_sub: np.ndarray,
    d_sub: pd.DatetimeIndex,
    preds: dict[str, np.ndarray],
    mask: np.ndarray,
    models: list[str],
    n_nodes: int,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for m in models:
        em = compute_fold_metrics(y_sub, preds[m][mask], d_sub, n_nodes=n_nodes, top_k=(10,))
        out[m] = {
            "ap": float(em["ap"]),
            "p_at_10": float(em["precision_at_10"]),
            "hits_at_10": int(em["hits_at_10"]),
            "roc_auc": float(em["roc_auc"]),
        }
    return out


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Corrientes V3 Audit Suite on device={device} ===", flush=True)

    base2, X_firms2, _ = build_corrientes_dataset(cfg, raw_dir, proc_dir)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    hp = cfg["hyperparameters"]
    ev_cfg = cfg["evaluation"]
    seeds = [42, 123, 2024]
    years = [2022, 2023, 2024]
    n_nodes = int(cfg["region2_corrientes"]["n_nodes"])

    X2_35, n35 = select_regime_features(base2.X_base, X_firms2, "full_35", cfg)
    X_2hop, n_2hop = add_2hop_firms_features(X_firms2, firms_names, grid_n=25)
    X2_38 = np.ascontiguousarray(np.concatenate([X2_35, X_2hop], axis=-1), dtype=np.float32)
    n38 = n35 + n_2hop

    wf_splits2 = {
        y: get_walkforward_splits(base2.target_dates, y, int(ev_cfg["inner_val_days"]), "2026-01-01")
        for y in years
    }
    eval_days_pool = np.concatenate([wf_splits2[y].eval_days for y in years], axis=0)
    y_pool2 = np.concatenate([base2.y[wf_splits2[y].eval_days] for y in years], axis=0)
    d_pool2 = pd.DatetimeIndex(
        np.concatenate([base2.target_dates[wf_splits2[y].eval_days].to_numpy() for y in years])
    )
    eval_years_pool = np.concatenate(
        [np.full(len(wf_splits2[y].eval_days), y, dtype=np.int32) for y in years], axis=0
    )

    # 1) Load causal per-fold GBDT hyperparameters from v2 tuning log
    tuning_log_path = tables_dir / "corrientes_gbdt_tuning_log.json"
    tuning_logs = json.loads(tuning_log_path.read_text(encoding="utf-8"))
    tuned_lgb_hps = {int(entry["fold_year"]): entry["lightgbm_hp"] for entry in tuning_logs}
    tuned_xgb_hps = {int(entry["fold_year"]): entry["xgboost_hp"] for entry in tuning_logs}
    print(f"Loaded causal R2 GBDT HPs for folds: {sorted(tuned_lgb_hps.keys())}", flush=True)

    # 2) Unified Single-Run Evaluation (13 Corrientes Models)
    print("\n=== STEP 1: Unified Single-Run Evaluation (13 Corrientes Models) ===", flush=True)
    specs = [
        ("heuristic_firms", "heuristic", "full_35"),
        ("lightgbm_full_35", "lightgbm", "full_35"),
        ("lightgbm_full_38_2hop", "lightgbm", "full_38"),
        ("lightgbm_r2_tuned", "lightgbm_tuned", "full_35"),
        ("xgboost_full_35", "xgboost", "full_35"),
        ("xgboost_r2_tuned", "xgboost_tuned", "full_35"),
        ("mlp:full_35", "mlp", "full_35"),
        ("gatv2_1layer:full_35", "gatv2_1layer", "full_35"),
        ("gatv2_noedge_attr:full_35", "gatv2_noedge_attr", "full_35"),
        ("gatv2_dist_only:full_35", "gatv2_dist_only", "full_35"),
        ("gatv2_elev_only:full_35", "gatv2_elev_only", "full_35"),
        ("gatv2_nowind:full_35", "gatv2_nowind", "full_35"),
        ("gatv2_full:full_35", "gatv2_full", "full_35"),
    ]

    preds: dict[str, np.ndarray] = {}
    summary_rows = []
    for mname, kind, reg in specs:
        X_arr = X2_38 if reg == "full_38" else X2_35
        fnames = n38 if reg == "full_38" else n35
        m_seeds = [42] if kind == "heuristic" else seeds
        sp_list, s_aps, s_p10s = [], [], []
        for s in m_seeds:
            fp = []
            for y in years:
                sp = wf_splits2[y]
                if kind in ("heuristic", "lightgbm", "xgboost"):
                    pr, _ = _run_one_split(kind, X_arr, X_firms2, fnames, firms_names, unscaled_cols, base2.y, sp, hp, s)
                elif kind == "lightgbm_tuned":
                    pr, _ = run_lightgbm_fold(X_arr, base2.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb_hps[y], seed=s)
                elif kind == "xgboost_tuned":
                    pr, _ = run_xgboost_fold(X_arr, base2.y, sp.train_days, sp.val_days, sp.eval_days, tuned_xgb_hps[y], seed=s)
                else:
                    pr, _, _ = train_and_eval_gnn_general(
                        kind, s, X_arr, base2, sp.train_days, sp.val_days, X_arr, base2, sp.eval_days, fnames, cfg, device
                    )
                fp.append(pr)
                print(f"    [V3] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            sm = compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            s_p10s.append(float(sm["precision_at_10"]))

        p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
        preds[mname] = p_ens
        em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
        boot_ci = paired_block_bootstrap_mc(
            y_pool2, p_ens, preds["heuristic_firms"], d_pool2, k=10, n_boot=10000, block_days=7, seed=42
        )
        summary_rows.append(
            {
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "regime": reg,
                "n_features": len(fnames),
                "n_seeds": len(m_seeds),
                "ap_seed_mean": float(np.mean(s_aps)),
                "ap_seed_std": float(np.std(s_aps, ddof=1)) if len(s_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "ap_ci95_low": boot_ci["ap_a_ci_low"],
                "ap_ci95_high": boot_ci["ap_a_ci_high"],
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "p_at_10_seed_mean": float(np.mean(s_p10s)),
                "p_at_10_seed_std": float(np.std(s_p10s, ddof=1)) if len(s_p10s) > 1 else 0.0,
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
            }
        )
        print(
            f"  [V3 Ensemble] {mname:28s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} "
            f"| P@10={em['precision_at_10']*100:.3f}% ({int(em['hits_at_10'])} hits)",
            flush=True,
        )

    pd.DataFrame(summary_rows).to_csv(tables_dir / "corrientes_v2_summary.csv", index=False)

    # 3) Unified 16-Contrast Holm Family (B = 10,000)
    print("\n=== STEP 2: 16-Contrast Paired Bootstrap (B=10000) + Holm ===", flush=True)
    boot_pairs = [
        ("gatv2_full:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "gatv2_1layer:full_35"),
        ("gatv2_1layer:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "lightgbm_r2_tuned"),
        ("gatv2_full:full_35", "xgboost_r2_tuned"),
        ("lightgbm_r2_tuned", "lightgbm_full_35"),
        ("xgboost_r2_tuned", "xgboost_full_35"),
        ("gatv2_full:full_35", "lightgbm_full_38_2hop"),
        ("lightgbm_full_38_2hop", "lightgbm_full_35"),
        ("gatv2_full:full_35", "gatv2_nowind:full_35"),
        ("gatv2_full:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_nowind:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_dist_only:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_elev_only:full_35", "gatv2_noedge_attr:full_35"),
        ("gatv2_full:full_35", "heuristic_firms"),
    ]
    b_rows = []
    for ma, mb in boot_pairs:
        res = paired_block_bootstrap_mc(y_pool2, preds[ma], preds[mb], d_pool2, k=10, n_boot=10000, block_days=7, seed=42)
        res["model_a"] = ma
        res["model_b"] = mb
        b_rows.append(res)
    df_b = pd.DataFrame(b_rows)
    df_b["p_value_ap_holm"] = holm_bonferroni(df_b["p_value_ap"].values)
    df_b["p_value_p_at_10_holm"] = holm_bonferroni(df_b["p_value_p_at_10"].values)
    df_b.to_csv(tables_dir / "corrientes_v2_bootstrap_b10000.csv", index=False)

    # 4) Ex-Ante Day-t FIRMS Stratification + Low / Mod / High Paired Bootstraps
    print("\n=== STEP 3: Ex-Ante Stratification (High / Mod / Low) + Threshold Sensitivity + Year Breakdown ===", flush=True)
    idx_act = firms_names.index("firms_active_t")
    firms_cells_day = (X_firms2[eval_days_pool, :, idx_act] > 0).sum(axis=1)
    exante_strata = [
        ("exante_quiet_0", firms_cells_day == 0),
        ("exante_low_1_to_9", (firms_cells_day >= 1) & (firms_cells_day <= 9)),
        ("exante_mod_10_to_29", (firms_cells_day >= 10) & (firms_cells_day <= 29)),
        ("exante_high_ge_30", firms_cells_day >= 30),
    ]
    all_models = [s[0] for s in specs]
    ex_rows = []
    for sname, mask in exante_strata:
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        sub_m = _eval_subset(y_s, d_s, preds, mask, all_models, n_nodes)
        for mname in all_models:
            ex_rows.append(
                {
                    "stratum": sname,
                    "n_days": int(mask.sum()),
                    "positives": int(y_s.sum()),
                    "prevalence": float(y_s.mean()),
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    **sub_m[mname],
                }
            )
    pd.DataFrame(ex_rows).to_csv(tables_dir / "corrientes_exante_stratified.csv", index=False)

    ex_boot_rows = []
    stratum_pairs = [
        ("gatv2_full:full_35", "lightgbm_r2_tuned"),
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "mlp:full_35"),
        ("gatv2_full:full_35", "gatv2_1layer:full_35"),
    ]
    for sname in ("exante_high_ge_30", "exante_mod_10_to_29", "exante_low_1_to_9"):
        mask = dict(exante_strata)[sname]
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        sub_rows = []
        for ma, mb in stratum_pairs:
            res = paired_block_bootstrap_mc(y_s, preds[ma][mask], preds[mb][mask], d_s, k=10, n_boot=10000, block_days=7, seed=42)
            res["stratum"] = sname
            res["model_a"] = ma
            res["model_b"] = mb
            sub_rows.append(res)
        sdf = pd.DataFrame(sub_rows)
        sdf["p_value_ap_holm"] = holm_bonferroni(sdf["p_value_ap"].values)
        sdf["p_value_p_at_10_holm"] = holm_bonferroni(sdf["p_value_p_at_10"].values)
        ex_boot_rows.append(sdf)
    pd.concat(ex_boot_rows, ignore_index=True).to_csv(tables_dir / "corrientes_exante_strata_bootstrap.csv", index=False)

    # 4b) Threshold Sensitivity (>=20, >=25, >=30, >=40 active FIRMS cells)
    thresh_models = [
        "gatv2_full:full_35",
        "gatv2_nowind:full_35",
        "lightgbm_r2_tuned",
        "lightgbm_full_35",
        "mlp:full_35",
        "gatv2_1layer:full_35",
    ]
    thresh_rows = []
    for thr in (20, 25, 30, 40):
        mask = firms_cells_day >= thr
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        sub_m = _eval_subset(y_s, d_s, preds, mask, thresh_models, n_nodes)
        b_tun = paired_block_bootstrap_mc(
            y_s, preds["gatv2_full:full_35"][mask], preds["lightgbm_r2_tuned"][mask], d_s, k=10, n_boot=10000, block_days=7, seed=42
        )
        b_r1 = paired_block_bootstrap_mc(
            y_s, preds["gatv2_full:full_35"][mask], preds["lightgbm_full_35"][mask], d_s, k=10, n_boot=10000, block_days=7, seed=42
        )
        b_mlp = paired_block_bootstrap_mc(
            y_s, preds["gatv2_full:full_35"][mask], preds["mlp:full_35"][mask], d_s, k=10, n_boot=10000, block_days=7, seed=42
        )
        thresh_rows.append(
            {
                "threshold_ge": int(thr),
                "n_days": int(mask.sum()),
                "positives": int(y_s.sum()),
                "prevalence": float(y_s.mean()),
                "ap_gatv2_full": sub_m["gatv2_full:full_35"]["ap"],
                "ap_gatv2_nowind": sub_m["gatv2_nowind:full_35"]["ap"],
                "ap_lgbm_r2_tuned": sub_m["lightgbm_r2_tuned"]["ap"],
                "ap_lgbm_r1_hps": sub_m["lightgbm_full_35"]["ap"],
                "ap_mlp": sub_m["mlp:full_35"]["ap"],
                "ap_gatv2_1layer": sub_m["gatv2_1layer:full_35"]["ap"],
                "delta_vs_lgbm_tuned": b_tun["delta_ap"],
                "ci95_low_vs_lgbm_tuned": b_tun["delta_ap_ci_low"],
                "ci95_high_vs_lgbm_tuned": b_tun["delta_ap_ci_high"],
                "p_vs_lgbm_tuned": b_tun["p_value_ap"],
                "delta_vs_lgbm_r1": b_r1["delta_ap"],
                "p_vs_lgbm_r1": b_r1["p_value_ap"],
                "delta_vs_mlp": b_mlp["delta_ap"],
                "p_vs_mlp": b_mlp["p_value_ap"],
            }
        )
    pd.DataFrame(thresh_rows).to_csv(tables_dir / "corrientes_exante_threshold_sensitivity.csv", index=False)

    # 4c) Year-by-year breakdown (all_days and exante_high_ge_30)
    year_models = [
        "heuristic_firms",
        "lightgbm_full_35",
        "lightgbm_r2_tuned",
        "mlp:full_35",
        "gatv2_1layer:full_35",
        "gatv2_nowind:full_35",
        "gatv2_full:full_35",
    ]
    year_rows = []
    for y in years:
        for scope, smask in (("all_days", eval_years_pool == y), ("exante_high_ge_30", (eval_years_pool == y) & (firms_cells_day >= 30))):
            y_s = y_pool2[smask]
            d_s = d_pool2[smask]
            sub_m = _eval_subset(y_s, d_s, preds, smask, year_models, n_nodes)
            for mname in year_models:
                year_rows.append(
                    {
                        "year": int(y),
                        "scope": scope,
                        "n_days": int(smask.sum()),
                        "positives": int(y_s.sum()),
                        "prevalence": float(y_s.mean()),
                        "model": mname,
                        "display_name": DISPLAY_NAMES[mname],
                        **sub_m[mname],
                    }
                )
    pd.DataFrame(year_rows).to_csv(tables_dir / "corrientes_exante_by_year.csv", index=False)

    # 5) Ex-Post Activity Stratification Recalculated from Unified V3 Predictions
    print("\n=== STEP 4: Ex-Post Burned-Count Stratification (Unified V3 Predictions) ===", flush=True)
    pos_per_day = y_pool2.sum(axis=1)
    expost_strata = [
        ("sparse_1_to_5", (pos_per_day >= 1) & (pos_per_day <= 5)),
        ("moderate_6_to_19", (pos_per_day >= 6) & (pos_per_day <= 19)),
        ("high_ge_20", pos_per_day >= 20),
    ]
    expost_rows = []
    for sname, mask in expost_strata:
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        sub_m = _eval_subset(y_s, d_s, preds, mask, all_models, n_nodes)
        for mname in all_models:
            expost_rows.append(
                {
                    "stratum": sname,
                    "n_days": int(mask.sum()),
                    "positives": int(y_s.sum()),
                    "prevalence": float(y_s.mean()),
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    **sub_m[mname],
                }
            )
    pd.DataFrame(expost_rows).to_csv(tables_dir / "corrientes_activity_stratified.csv", index=False)

    # 6) Volume vs. Prevalence Control (10% Positive-Day Thinning vs. Uniform Same-Volume Subsampling)
    print("\n=== STEP 5: Volume-vs-Prevalence Control (R1-HPs & R2-Tuned LightGBM, MLP, GATv2 Full) ===", flush=True)
    thin_splits: dict[int, FoldSplits] = {}
    unif_splits: dict[int, FoldSplits] = {}
    prev_stats: dict[str, tuple[float, float]] = {}

    thin_raw_prevs, thin_sub_prevs = [], []
    unif_raw_prevs, unif_sub_prevs = [], []
    for y in years:
        sp = wf_splits2[y]
        tr = sp.train_days
        day_pos = base2.y[tr].sum(axis=1)
        zero_days = tr[day_pos == 0]
        pos_days = tr[day_pos > 0]
        rng_thin = np.random.default_rng(1000 + y)
        keep_n = max(1, int(round(0.10 * len(pos_days))))
        keep_pos = np.sort(rng_thin.choice(pos_days, size=keep_n, replace=False))
        tr_thin = np.sort(np.concatenate([zero_days, keep_pos]))
        thin_splits[y] = FoldSplits(y, tr_thin, sp.val_days, sp.eval_days)
        thin_raw_prevs.append(float(base2.y[tr].mean()))
        thin_sub_prevs.append(float(base2.y[tr_thin].mean()))

        rng_unif = np.random.default_rng(2000 + y)
        tr_unif = np.sort(rng_unif.choice(tr, size=len(tr_thin), replace=False))
        unif_splits[y] = FoldSplits(y, tr_unif, sp.val_days, sp.eval_days)
        unif_raw_prevs.append(float(base2.y[tr].mean()))
        unif_sub_prevs.append(float(base2.y[tr_unif].mean()))

        print(
            f"  [Subsample fold={y}] N={len(tr)}->{len(tr_thin)} | thinned_prev={base2.y[tr_thin].mean()*100:.3f}% "
            f"| uniform_prev={base2.y[tr_unif].mean()*100:.3f}%",
            flush=True,
        )

    prev_stats["thinned_10pct_pos"] = (float(np.mean(thin_raw_prevs)), float(np.mean(thin_sub_prevs)))
    prev_stats["uniform_same_volume"] = (float(np.mean(unif_raw_prevs)), float(np.mean(unif_sub_prevs)))

    ctrl_specs = [
        ("lightgbm_full_35", "lightgbm"),
        ("lightgbm_r2_tuned", "lightgbm_tuned"),
        ("mlp:full_35", "mlp"),
        ("gatv2_full:full_35", "gatv2_full"),
    ]
    ctrl_rows = []
    ctrl_boot_rows = []
    ctrl_boot_pairs = [
        ("gatv2_full:full_35", "lightgbm_full_35"),
        ("gatv2_full:full_35", "lightgbm_r2_tuned"),
        ("gatv2_full:full_35", "mlp:full_35"),
        ("mlp:full_35", "lightgbm_full_35"),
        ("mlp:full_35", "lightgbm_r2_tuned"),
    ]

    for reg_name, sp_dict in (("thinned_10pct_pos", thin_splits), ("uniform_same_volume", unif_splits)):
        preds_reg: dict[str, np.ndarray] = {}
        raw_p, sub_p = prev_stats[reg_name]
        for mname, kind in ctrl_specs:
            sp_list, s_aps, s_p10s = [], [], []
            for s in seeds:
                fp = []
                for y in years:
                    sp = sp_dict[y]
                    if kind == "lightgbm":
                        pr, _ = _run_one_split(kind, X2_35, X_firms2, n35, firms_names, unscaled_cols, base2.y, sp, hp, s)
                    elif kind == "lightgbm_tuned":
                        pr, _ = run_lightgbm_fold(X2_35, base2.y, sp.train_days, sp.val_days, sp.eval_days, tuned_lgb_hps[y], seed=s)
                    else:
                        pr, _, _ = train_and_eval_gnn_general(
                            kind, s, X2_35, base2, sp.train_days, sp.val_days, X2_35, base2, sp.eval_days, n35, cfg, device
                        )
                    fp.append(pr)
                p_s = np.concatenate(fp, axis=0)
                sp_list.append(p_s)
                sm = compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))
                s_aps.append(float(sm["ap"]))
                s_p10s.append(float(sm["precision_at_10"]))

            p_ens = np.mean(np.stack(sp_list, axis=0), axis=0).astype(np.float32)
            preds_reg[mname] = p_ens
            em = compute_fold_metrics(y_pool2, p_ens, d_pool2, n_nodes=n_nodes, top_k=(5, 10, 25))
            boot_ci = paired_block_bootstrap_mc(
                y_pool2, p_ens, preds["heuristic_firms"], d_pool2, k=10, n_boot=10000, block_days=7, seed=42
            )
            ctrl_rows.append(
                {
                    "control_regime": reg_name,
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    "n_seeds": len(seeds),
                    "mean_raw_train_prevalence": raw_p,
                    "mean_sub_train_prevalence": sub_p,
                    "ap_seed_mean": float(np.mean(s_aps)),
                    "ap_seed_std": float(np.std(s_aps, ddof=1)),
                    "ap_ensemble": float(em["ap"]),
                    "ap_ci95_low": boot_ci["ap_a_ci_low"],
                    "ap_ci95_high": boot_ci["ap_a_ci_high"],
                    "roc_auc": float(em["roc_auc"]),
                    "p_at_10": float(em["precision_at_10"]),
                    "hits_at_10": int(em["hits_at_10"]),
                    "brier": float(em["brier"]),
                    "ece_15": float(em["ece_15"]),
                }
            )
            print(
                f"  [{reg_name}] {mname:20s} | AP={em['ap']:.5f} | P@10={em['precision_at_10']*100:.2f}% ({int(em['hits_at_10'])})",
                flush=True,
            )

        sub_boot = []
        for ma, mb in ctrl_boot_pairs:
            res = paired_block_bootstrap_mc(y_pool2, preds_reg[ma], preds_reg[mb], d_pool2, k=10, n_boot=10000, block_days=7, seed=42)
            res["control_regime"] = reg_name
            res["model_a"] = ma
            res["model_b"] = mb
            sub_boot.append(res)
        bdf = pd.DataFrame(sub_boot)
        bdf["p_value_ap_holm"] = holm_bonferroni(bdf["p_value_ap"].values)
        bdf["p_value_p_at_10_holm"] = holm_bonferroni(bdf["p_value_p_at_10"].values)
        ctrl_boot_rows.append(bdf)

    pd.DataFrame(ctrl_rows).to_csv(tables_dir / "corrientes_volume_prevalence_control.csv", index=False)
    pd.concat(ctrl_boot_rows, ignore_index=True).to_csv(tables_dir / "corrientes_volume_prevalence_bootstrap.csv", index=False)

    print("\n=== CORRIENTES V3 AUDIT SUITE COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
