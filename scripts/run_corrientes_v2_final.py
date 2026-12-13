"""Corrientes v2 final reviewer-response suite: R2-tuned GBDTs, [d] vs [dz] edge ablations, B=10000 Holm MC bootstrap, & ex-ante FIRMS stratification."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_q2_hardening import train_and_eval_gnn_general  # noqa: E402
from run_reviewer_hardening import add_2hop_firms_features, holm_bonferroni  # noqa: E402
from run_tabular_benchmarks import _run_one_split  # noqa: E402
from wildfire_gnn.baselines import run_lightgbm_fold, run_xgboost_fold  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.metrics import (  # noqa: E402
    _ap_from_hist,
    _build_day_ap_histograms,
    compute_fold_metrics,
    daily_topk_ranks,
)
from wildfire_gnn.region2_ingest import build_corrientes_dataset  # noqa: E402


DISPLAY_NAMES = {
    "heuristic_firms": "FIRMS Heuristic (Zero-ML)",
    "lightgbm_full_35": "LightGBM (Full 35, R1 HPs)",
    "lightgbm_full_38_2hop": "LightGBM (Full 35 + 2-Hop)",
    "lightgbm_r2_tuned": "LightGBM (Full 35, R2-Tuned)",
    "xgboost_full_35": "XGBoost (Full 35, R1 HPs)",
    "xgboost_r2_tuned": "XGBoost (Full 35, R2-Tuned)",
    "mlp:full_35": "MLP (Full 35)",
    "gatv2_1layer:full_35": "GATv2 1-Layer (Full 35)",
    "gatv2_noedge_attr:full_35": "GATv2 Topo-Only (Full 35)",
    "gatv2_dist_only:full_35": "GATv2 Dist-Only [d] (Full 35)",
    "gatv2_elev_only:full_35": "GATv2 Elev-Only [dz] (Full 35)",
    "gatv2_nowind:full_35": "GATv2 No-Wind [d, dz] (Full 35)",
    "gatv2_full:full_35": "GATv2 Full (Full 35)",
}


def paired_block_bootstrap_mc(
    y_true_2d: np.ndarray,
    p_a_2d: np.ndarray,
    p_b_2d: np.ndarray,
    target_dates: pd.DatetimeIndex,
    k: int = 10,
    n_boot: int = 10000,
    block_days: int = 7,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block bootstrap (B=10000) with finite-sample MC p-values & 90%/95% CIs."""
    n_days, _ = y_true_2d.shape
    ranked_a = daily_topk_ranks(p_a_2d, target_dates)
    ranked_b = daily_topk_ranks(p_b_2d, target_dates)
    hits_a_day = np.take_along_axis(y_true_2d, ranked_a[:, :k], axis=1).sum(axis=1).astype(np.float64)
    hits_b_day = np.take_along_axis(y_true_2d, ranked_b[:, :k], axis=1).sum(axis=1).astype(np.float64)

    obs_ap_a = float(average_precision_score(y_true_2d.ravel(), p_a_2d.ravel()))
    obs_ap_b = float(average_precision_score(y_true_2d.ravel(), p_b_2d.ravel()))
    obs_p_k_a = float(hits_a_day.sum() / (n_days * k))
    obs_p_k_b = float(hits_b_day.sum() / (n_days * k))

    pos_a, tot_a = _build_day_ap_histograms(y_true_2d, p_a_2d, n_bins=512)
    pos_b, tot_b = _build_day_ap_histograms(y_true_2d, p_b_2d, n_bins=512)

    n_blocks = int(np.ceil(n_days / block_days))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_days)

    ap_a_boot = np.empty(n_boot, dtype=np.float64)
    ap_b_boot = np.empty(n_boot, dtype=np.float64)
    pk_a_boot = np.empty(n_boot, dtype=np.float64)
    pk_b_boot = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        starts = rng.integers(0, n_days, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n_days] % n_days
        ap_a_boot[b] = _ap_from_hist(pos_a[idx].sum(axis=0), tot_a[idx].sum(axis=0))
        ap_b_boot[b] = _ap_from_hist(pos_b[idx].sum(axis=0), tot_b[idx].sum(axis=0))
        pk_a_boot[b] = hits_a_day[idx].sum() / (n_days * k)
        pk_b_boot[b] = hits_b_day[idx].sum() / (n_days * k)

    valid = np.isfinite(ap_a_boot) & np.isfinite(ap_b_boot)
    d_ap = ap_a_boot[valid] - ap_b_boot[valid]
    d_pk = pk_a_boot - pk_b_boot

    c_ap = min(int(np.sum(d_ap <= 0.0)), int(np.sum(d_ap >= 0.0)))
    c_pk = min(int(np.sum(d_pk <= 0.0)), int(np.sum(d_pk >= 0.0)))
    p_ap = min(1.0, (2 * c_ap + 1) / (len(d_ap) + 1))
    p_pk = min(1.0, (2 * c_pk + 1) / (len(d_pk) + 1))

    return {
        "ap_a": obs_ap_a,
        "ap_a_ci_low": float(np.nanpercentile(ap_a_boot, 2.5)),
        "ap_a_ci_high": float(np.nanpercentile(ap_a_boot, 97.5)),
        "ap_b": obs_ap_b,
        "ap_b_ci_low": float(np.nanpercentile(ap_b_boot, 2.5)),
        "ap_b_ci_high": float(np.nanpercentile(ap_b_boot, 97.5)),
        "delta_ap": obs_ap_a - obs_ap_b,
        "delta_ap_ci_low": float(np.percentile(d_ap, 2.5)),
        "delta_ap_ci_high": float(np.percentile(d_ap, 97.5)),
        "delta_ap_ci90_low": float(np.percentile(d_ap, 5.0)),
        "delta_ap_ci90_high": float(np.percentile(d_ap, 95.0)),
        "p_value_ap": float(p_ap),
        f"p_at_{k}_a": obs_p_k_a,
        f"p_at_{k}_b": obs_p_k_b,
        f"delta_p_at_{k}": obs_p_k_a - obs_p_k_b,
        f"delta_p_at_{k}_ci_low": float(np.percentile(d_pk, 2.5)),
        f"delta_p_at_{k}_ci_high": float(np.percentile(d_pk, 97.5)),
        f"delta_p_at_{k}_ci90_low": float(np.percentile(d_pk, 5.0)),
        f"delta_p_at_{k}_ci90_high": float(np.percentile(d_pk, 95.0)),
        f"p_value_p_at_{k}": float(p_pk),
        "n_boot": float(n_boot),
        "block_days": float(block_days),
    }


def _tune_gbdt_for_fold(X: np.ndarray, y: np.ndarray, sp, year: int) -> tuple[dict, dict, dict]:
    """Strictly causal inner-validation AP tuning on sp.train_days / sp.val_days."""
    y_va = y[sp.val_days].ravel()

    # LightGBM 12-config grid
    best_lgb_ap = -1.0
    best_lgb_hp: dict | None = None
    best_lgb_iter = 0.0
    for leaves, mcs, lam in itertools.product([15, 31, 63], [20, 100], [1.0, 10.0]):
        hp_cand = {
            "learning_rate": 0.03,
            "num_leaves": int(leaves),
            "max_depth": -1,
            "min_child_samples": int(mcs),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.05,
            "reg_lambda": float(lam),
            "max_bin": 127,
            "n_estimators": 1000,
            "early_stopping_rounds": 50,
        }
        p_va, info = run_lightgbm_fold(X, y, sp.train_days, sp.val_days, sp.val_days, hp_cand, seed=42)
        vap = float(average_precision_score(y_va, p_va.ravel()))
        if vap > best_lgb_ap:
            best_lgb_ap = vap
            best_lgb_hp = hp_cand
            best_lgb_iter = float(info["best_iteration"])

    # XGBoost 12-config grid
    best_xgb_ap = -1.0
    best_xgb_hp: dict | None = None
    best_xgb_iter = 0.0
    for depth, mcw, lam in itertools.product([4, 6, 8], [5, 50], [1.0, 10.0]):
        hp_cand = {
            "learning_rate": 0.03,
            "max_depth": int(depth),
            "min_child_weight": int(mcw),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.05,
            "reg_lambda": float(lam),
            "max_bin": 127,
            "n_estimators": 1000,
            "early_stopping_rounds": 50,
        }
        p_va, info = run_xgboost_fold(X, y, sp.train_days, sp.val_days, sp.val_days, hp_cand, seed=42)
        vap = float(average_precision_score(y_va, p_va.ravel()))
        if vap > best_xgb_ap:
            best_xgb_ap = vap
            best_xgb_hp = hp_cand
            best_xgb_iter = float(info["best_iteration"])

    assert best_lgb_hp is not None and best_xgb_hp is not None
    log = {
        "fold_year": int(year),
        "lightgbm_best_val_ap": best_lgb_ap,
        "lightgbm_best_iter": best_lgb_iter,
        "lightgbm_hp": best_lgb_hp,
        "xgboost_best_val_ap": best_xgb_ap,
        "xgboost_best_iter": best_xgb_iter,
        "xgboost_hp": best_xgb_hp,
    }
    print(
        f"  [Tune fold={year}] LGBM val_AP={best_lgb_ap:.5f} (leaves={best_lgb_hp['num_leaves']}, mcs={best_lgb_hp['min_child_samples']}, lam={best_lgb_hp['reg_lambda']}) | "
        f"XGB val_AP={best_xgb_ap:.5f} (depth={best_xgb_hp['max_depth']}, mcw={best_xgb_hp['min_child_weight']}, lam={best_xgb_hp['reg_lambda']})",
        flush=True,
    )
    return best_lgb_hp, best_xgb_hp, log


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Corrientes V2 Final Reviewer Suite on device={device} ===", flush=True)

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

    # 1) Causal per-fold GBDT inner-validation tuning
    print("\n=== STEP 1: Causal Per-Fold GBDT Tuning on Corrientes val_days ===", flush=True)
    tuned_lgb_hps: dict[int, dict] = {}
    tuned_xgb_hps: dict[int, dict] = {}
    tuning_logs = []
    for y in years:
        l_hp, x_hp, tlog = _tune_gbdt_for_fold(X2_35, base2.y, wf_splits2[y], y)
        tuned_lgb_hps[y] = l_hp
        tuned_xgb_hps[y] = x_hp
        tuning_logs.append(tlog)
    (tables_dir / "corrientes_gbdt_tuning_log.json").write_text(json.dumps(tuning_logs, indent=2), encoding="utf-8")

    # 2) Unified Single-Run Evaluation (13 Models)
    print("\n=== STEP 2: Unified Single-Run Evaluation (13 Corrientes Models) ===", flush=True)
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
                print(f"    [V2] {mname} seed={s} fold={y} done", flush=True)
            p_s = np.concatenate(fp, axis=0)
            sp_list.append(p_s)
            sm = compute_fold_metrics(y_pool2, p_s, d_pool2, n_nodes=n_nodes, top_k=(10,))
            s_aps.append(float(sm["ap"]))
            s_p10s.append(float(sm["precision_at_10"]))
            print(f"  [V2] {mname} seed={s} AP={sm['ap']:.5f} P@10={sm['precision_at_10']*100:.3f}%", flush=True)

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
            f"  [V2 Ensemble] {mname:28s} | AP={em['ap']:.5f} | ROC={em['roc_auc']:.4f} "
            f"| P@10={em['precision_at_10']*100:.3f}% ({int(em['hits_at_10'])} hits)",
            flush=True,
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(tables_dir / "corrientes_v2_summary.csv", index=False)

    # 3) Unified 16-Contrast Holm Family (B = 10,000)
    print("\n=== STEP 3: 16-Contrast Paired Bootstrap (B=10000) + Holm-Bonferroni ===", flush=True)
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
        res = paired_block_bootstrap_mc(
            y_pool2, preds[ma], preds[mb], d_pool2, k=10, n_boot=10000, block_days=7, seed=42
        )
        res["model_a"] = ma
        res["model_b"] = mb
        b_rows.append(res)
    df_b = pd.DataFrame(b_rows)
    df_b["p_value_ap_holm"] = holm_bonferroni(df_b["p_value_ap"].values)
    df_b["p_value_p_at_10_holm"] = holm_bonferroni(df_b["p_value_p_at_10"].values)
    df_b.to_csv(tables_dir / "corrientes_v2_bootstrap_b10000.csv", index=False)

    # 4) Ex-Ante Stratification (Day-t FIRMS Active Cells — Zero Label Conditioning)
    print("\n=== STEP 4: Ex-Ante Day-t FIRMS Stratification + Paired Bootstrap ===", flush=True)
    idx_act = firms_names.index("firms_active_t")
    firms_cells_day = (X_firms2[eval_days_pool, :, idx_act] > 0).sum(axis=1)
    exante_strata = [
        ("exante_quiet_0", firms_cells_day == 0),
        ("exante_low_1_to_9", (firms_cells_day >= 1) & (firms_cells_day <= 9)),
        ("exante_mod_10_to_29", (firms_cells_day >= 10) & (firms_cells_day <= 29)),
        ("exante_high_ge_30", firms_cells_day >= 30),
    ]
    ex_rows = []
    for sname, mask in exante_strata:
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        n_d = int(mask.sum())
        n_pos = int(y_s.sum())
        prev_s = float(y_s.mean()) if n_d > 0 else float("nan")
        for mname, _, _ in specs:
            p_s = preds[mname][mask]
            em = compute_fold_metrics(y_s, p_s, d_s, n_nodes=n_nodes, top_k=(10,))
            ex_rows.append(
                {
                    "stratum": sname,
                    "n_days": n_d,
                    "positives": n_pos,
                    "prevalence": prev_s,
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    "ap": float(em["ap"]),
                    "p_at_10": float(em["precision_at_10"]),
                    "hits_at_10": int(em["hits_at_10"]),
                    "roc_auc": float(em["roc_auc"]),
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
    for sname in ("exante_high_ge_30", "exante_low_1_to_9"):
        mask = dict(exante_strata)[sname]
        y_s = y_pool2[mask]
        d_s = d_pool2[mask]
        if int(y_s.sum()) == 0:
            continue
        sub_rows = []
        for ma, mb in stratum_pairs:
            res = paired_block_bootstrap_mc(
                y_s, preds[ma][mask], preds[mb][mask], d_s, k=10, n_boot=10000, block_days=7, seed=42
            )
            res["stratum"] = sname
            res["model_a"] = ma
            res["model_b"] = mb
            sub_rows.append(res)
        sdf = pd.DataFrame(sub_rows)
        sdf["p_value_ap_holm"] = holm_bonferroni(sdf["p_value_ap"].values)
        sdf["p_value_p_at_10_holm"] = holm_bonferroni(sdf["p_value_p_at_10"].values)
        ex_boot_rows.append(sdf)
    if ex_boot_rows:
        pd.concat(ex_boot_rows, ignore_index=True).to_csv(
            tables_dir / "corrientes_exante_strata_bootstrap.csv", index=False
        )

    print("\n=== CORRIENTES V2 FINAL SUITE COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
