"""Run Walk-Forward (2022-2024) & Frozen OOT (2025-2026) tabular benchmarks with 5 seeds."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.baselines import (  # noqa: E402
    predict_heuristic_firms,
    run_lightgbm_fold,
    run_logreg_fold,
    run_xgboost_fold,
)
from wildfire_gnn.data import (  # noqa: E402
    FoldSplits,
    fit_feature_scaler,
    get_frozen_oot_splits,
    get_walkforward_splits,
    load_config,
    load_gnn_base,
    select_regime_features,
    shift_firms_lag,
)
from wildfire_gnn.metrics import compute_fold_metrics  # noqa: E402


TABULAR_SPECS = [
    ("heuristic_firms", "heuristic", "full_35", False),
    ("logreg_full_35", "logreg", "full_35", False),
    ("lightgbm_base_25", "lightgbm", "base_25", True),
    ("lightgbm_local_32", "lightgbm", "local_32", True),
    ("lightgbm_full_35", "lightgbm", "full_35", True),
    ("xgboost_local_32", "xgboost", "local_32", True),
    ("xgboost_full_35", "xgboost", "full_35", True),
]


def _run_one_split(
    family: str,
    X_reg: np.ndarray,
    X_firms_arr: np.ndarray,
    feat_names: list[str],
    firms_names: list[str],
    unscaled_cols: set[str],
    y_all: np.ndarray,
    splits: FoldSplits,
    hp: dict,
    seed: int,
) -> tuple[np.ndarray, dict]:
    if family == "heuristic":
        return predict_heuristic_firms(X_firms_arr[splits.eval_days], firms_names), {
            "train_eval_sec": 0.0,
            "best_iteration": 0.0,
        }
    if family == "logreg":
        scale_idx, mean, std = fit_feature_scaler(X_reg, splits.train_days, feat_names, unscaled_cols)
        return run_logreg_fold(
            X_reg, y_all, splits.train_days, splits.val_days, splits.eval_days, scale_idx, mean, std, hp["logreg"], seed=seed
        )
    if family == "lightgbm":
        return run_lightgbm_fold(
            X_reg, y_all, splits.train_days, splits.val_days, splits.eval_days, hp["lightgbm"], seed=seed
        )
    if family == "xgboost":
        return run_xgboost_fold(
            X_reg, y_all, splits.train_days, splits.val_days, splits.eval_days, hp["xgboost"], seed=seed
        )
    raise ValueError(f"Unknown tabular family: {family}")


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    raw_dir = ROOT / "data" / "raw" / "gnn_model"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    preds_dir = ROOT / "results" / "preds"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    base = load_gnn_base(raw_dir, cfg)
    X_firms = np.load(proc_dir / "firms_features.npy", allow_pickle=False).astype(np.float32)

    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    ev_cfg = cfg["evaluation"]
    years = [int(y) for y in ev_cfg["walkforward_years"]]
    seeds = [int(s) for s in ev_cfg["seeds"]]
    inner_val_days = int(ev_cfg["inner_val_days"])
    test_start = str(ev_cfg["test_start"])
    top_k = tuple(int(k) for k in ev_cfg["top_k"])
    n_nodes = int(cfg["region"]["n_nodes"])
    hp = cfg["hyperparameters"]

    regimes = {r: select_regime_features(base.X_base, X_firms, r, cfg) for r in ("base_25", "local_32", "full_35")}
    idx_own_act = firms_names.index("firms_active_t")
    idx_nei_act = firms_names.index("firms_neighbor_active_cells_t")

    wf_splits = {y: get_walkforward_splits(base.target_dates, y, inner_val_days, test_start) for y in years}
    y_pooled = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    dates_pooled = pd.DatetimeIndex(
        np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years])
    )
    own_pooled = np.concatenate([(X_firms[wf_splits[y].eval_days, :, idx_own_act] > 0).astype(np.uint8) for y in years], axis=0)
    nei_pooled = np.concatenate([(X_firms[wf_splits[y].eval_days, :, idx_nei_act] > 0).astype(np.uint8) for y in years], axis=0)

    np.savez_compressed(
        preds_dir / "eval_ground_truth_2022_2024.npz",
        y_pooled=y_pooled,
        target_dates_ns=dates_pooled.asi8,
        own_active=own_pooled,
        neighbor_active=nei_pooled,
    )

    fold_seed_rows = []
    seed_rows = []
    summary_rows = []
    gain_records = []

    for model_name, family, regime, is_stochastic in TABULAR_SPECS:
        X_reg, feat_names = regimes[regime]
        model_seeds = seeds if is_stochastic else [42]
        print(f"\n=== Tabular Model: {model_name} ({regime}, {len(feat_names)} feats, seeds={model_seeds}) ===", flush=True)

        seed_preds = []
        gain_list = []

        for seed in model_seeds:
            fold_preds = []
            sec_total = 0.0
            for year in years:
                sp = wf_splits[year]
                probs, info = _run_one_split(
                    family, X_reg, X_firms, feat_names, firms_names, unscaled_cols, base.y, sp, hp, seed
                )
                y_ev = base.y[sp.eval_days]
                d_ev = base.target_dates[sp.eval_days]
                m = compute_fold_metrics(y_ev, probs, d_ev, n_nodes=n_nodes, top_k=top_k)
                m.update(
                    {
                        "model": model_name,
                        "family": family,
                        "regime": regime,
                        "n_features": float(len(feat_names)),
                        "seed": float(seed),
                        "fold_year": float(year),
                        "train_eval_sec": float(info.get("train_eval_sec", 0.0)),
                        "best_iteration": float(info.get("best_iteration", 0.0)),
                    }
                )
                fold_seed_rows.append(m)
                fold_preds.append(probs.astype(np.float32))
                sec_total += float(info.get("train_eval_sec", 0.0))
                if "gain_importance" in info and model_name in ("lightgbm_full_35", "xgboost_full_35"):
                    gain_list.append(info["gain_importance"])
                print(
                    f"  seed={seed:4d} | year={year} | AP={m['ap']:.6f} | ROC={m['roc_auc']:.4f} "
                    f"| P@10={m['precision_at_10']*100:.3f}% | iter={int(m['best_iteration'])} | {m['train_eval_sec']:.1f}s",
                    flush=True,
                )

            p_seed = np.concatenate(fold_preds, axis=0)
            seed_preds.append(p_seed)
            sm = compute_fold_metrics(y_pooled, p_seed, dates_pooled, n_nodes=n_nodes, top_k=top_k)
            sm.update(
                {
                    "model": model_name,
                    "family": family,
                    "regime": regime,
                    "n_features": float(len(feat_names)),
                    "seed": float(seed),
                    "total_train_eval_sec": sec_total,
                }
            )
            seed_rows.append(sm)

        if gain_list:
            mean_gain = np.mean(np.stack(gain_list, axis=0), axis=0)
            for fname, gval in zip(feat_names, mean_gain):
                gain_records.append({"model": model_name, "feature": fname, "gain_share": float(gval)})

        p_ens = np.mean(np.stack(seed_preds, axis=0), axis=0).astype(np.float32)
        np.savez_compressed(preds_dir / f"{model_name}_2022_2024.npz", probs=p_ens)
        em = compute_fold_metrics(y_pooled, p_ens, dates_pooled, n_nodes=n_nodes, top_k=top_k)

        sub_s = [r for r in seed_rows if r["model"] == model_name]
        summary_rows.append(
            {
                "model": model_name,
                "family": family,
                "regime": regime,
                "n_features": len(feat_names),
                "n_seeds": len(model_seeds),
                "ap_seed_mean": float(np.mean([r["ap"] for r in sub_s])),
                "ap_seed_std": float(np.std([r["ap"] for r in sub_s], ddof=1)) if len(sub_s) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "roc_auc_seed_mean": float(np.mean([r["roc_auc"] for r in sub_s])),
                "roc_auc_ensemble": float(em["roc_auc"]),
                "p_at_5_ensemble": float(em["precision_at_5"]),
                "p_at_10_seed_mean": float(np.mean([r["precision_at_10"] for r in sub_s])),
                "p_at_10_seed_std": float(np.std([r["precision_at_10"] for r in sub_s], ddof=1)) if len(sub_s) > 1 else 0.0,
                "p_at_10_ensemble": float(em["precision_at_10"]),
                "p_at_25_ensemble": float(em["precision_at_25"]),
                "hits_at_10_ensemble": int(em["hits_at_10"]),
                "recall_at_10_ensemble": float(em["recall_at_10_pooled"]),
                "brier_ensemble": float(em["brier"]),
                "ece_15_ensemble": float(em["ece_15"]),
                "mean_sec_per_seed_3folds": float(np.mean([r["total_train_eval_sec"] for r in sub_s])),
            }
        )

    pd.DataFrame(fold_seed_rows).to_csv(tables_dir / "tabular_walkforward_by_fold_seed.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(tables_dir / "tabular_walkforward_by_seed.csv", index=False)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(tables_dir / "tabular_walkforward_summary.csv", index=False)
    pd.DataFrame(gain_records).to_csv(tables_dir / "feature_importance_gbdt.csv", index=False)

    # Frozen Out-of-Time Evaluation (2025-02-05 -> 2026-07-29)
    print("\n=== FROZEN OUT-OF-TIME EVALUATION (2025-02-05 onward) ===", flush=True)
    oot_sp = get_frozen_oot_splits(base.target_dates, inner_val_days, test_start)
    y_oot = base.y[oot_sp.eval_days]
    d_oot = base.target_dates[oot_sp.eval_days]
    np.savez_compressed(
        preds_dir / "eval_ground_truth_oot_2025_2026.npz",
        y_oot=y_oot,
        target_dates_ns=d_oot.asi8,
        own_active=(X_firms[oot_sp.eval_days, :, idx_own_act] > 0).astype(np.uint8),
        neighbor_active=(X_firms[oot_sp.eval_days, :, idx_nei_act] > 0).astype(np.uint8),
    )

    oot_rows = []
    for model_name, family, regime, is_stochastic in TABULAR_SPECS:
        X_reg, feat_names = regimes[regime]
        model_seeds = seeds if is_stochastic else [42]
        seed_oot = []
        seed_aps = []
        secs = []
        for seed in model_seeds:
            pr, info = _run_one_split(
                family, X_reg, X_firms, feat_names, firms_names, unscaled_cols, base.y, oot_sp, hp, seed
            )
            sm = compute_fold_metrics(y_oot, pr, d_oot, n_nodes=n_nodes, top_k=top_k)
            seed_oot.append(pr.astype(np.float32))
            seed_aps.append(float(sm["ap"]))
            secs.append(float(info.get("train_eval_sec", 0.0)))
        p_oot_ens = np.mean(np.stack(seed_oot, axis=0), axis=0).astype(np.float32)
        np.savez_compressed(preds_dir / f"{model_name}_oot_2025_2026.npz", probs=p_oot_ens)
        em = compute_fold_metrics(y_oot, p_oot_ens, d_oot, n_nodes=n_nodes, top_k=top_k)
        oot_rows.append(
            {
                "model": model_name,
                "family": family,
                "regime": regime,
                "n_features": len(feat_names),
                "n_seeds": len(model_seeds),
                "ap_seed_mean": float(np.mean(seed_aps)),
                "ap_seed_std": float(np.std(seed_aps, ddof=1)) if len(seed_aps) > 1 else 0.0,
                "ap_ensemble": float(em["ap"]),
                "roc_auc": float(em["roc_auc"]),
                "p_at_10": float(em["precision_at_10"]),
                "hits_at_10": int(em["hits_at_10"]),
                "brier": float(em["brier"]),
                "ece_15": float(em["ece_15"]),
                "mean_sec": float(np.mean(secs)),
            }
        )
        print(f"  OOT {model_name:20s} | AP={em['ap']:.6f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)
    pd.DataFrame(oot_rows).to_csv(tables_dir / "tabular_oot_2025_2026.csv", index=False)

    # FIRMS Latency Sensitivity (3 seeds for lags 1..3; reuse 5-seed lag 0)
    print("\n=== RUNNING FIRMS LATENCY SENSITIVITY (Tabular) ===", flush=True)
    lag_rows = []
    for row in summary_rows:
        if row["model"] in ("heuristic_firms", "lightgbm_full_35", "xgboost_full_35"):
            lag_rows.append(
                {
                    "lag_days": 0,
                    "model": row["model"],
                    "ap_mean": row["ap_seed_mean"],
                    "ap_std": row["ap_seed_std"],
                    "ap_ensemble": row["ap_ensemble"],
                    "p_at_10_ensemble": row["p_at_10_ensemble"],
                    "hits_at_10_ensemble": row["hits_at_10_ensemble"],
                }
            )

    lat_seeds = seeds[:3]
    for lag_days in [int(x) for x in ev_cfg["latency_lags_days"] if int(x) > 0]:
        print(f"  latency lag={lag_days}d...", flush=True)
        X_firms_lag = shift_firms_lag(X_firms, lag_days)
        X_full_lag, full_names = select_regime_features(base.X_base, X_firms_lag, "full_35", cfg)
        for model_name, family, is_stoch in (
            ("heuristic_firms", "heuristic", False),
            ("lightgbm_full_35", "lightgbm", True),
            ("xgboost_full_35", "xgboost", True),
        ):
            m_seeds = lat_seeds if is_stoch else [42]
            seed_ps = []
            seed_aps = []
            for seed in m_seeds:
                f_ps = []
                for year in years:
                    pr, _ = _run_one_split(
                        family, X_full_lag, X_firms_lag, full_names, firms_names, unscaled_cols, base.y, wf_splits[year], hp, seed
                    )
                    f_ps.append(pr)
                p_s = np.concatenate(f_ps, axis=0)
                seed_ps.append(p_s)
                seed_aps.append(float(compute_fold_metrics(y_pooled, p_s, dates_pooled, n_nodes=n_nodes, top_k=(10,))["ap"]))
            p_ens_lag = np.mean(np.stack(seed_ps, axis=0), axis=0).astype(np.float32)
            pm = compute_fold_metrics(y_pooled, p_ens_lag, dates_pooled, n_nodes=n_nodes, top_k=(10,))
            lag_rows.append(
                {
                    "lag_days": lag_days,
                    "model": model_name,
                    "ap_mean": float(np.mean(seed_aps)),
                    "ap_std": float(np.std(seed_aps, ddof=1)) if len(seed_aps) > 1 else 0.0,
                    "ap_ensemble": float(pm["ap"]),
                    "p_at_10_ensemble": float(pm["precision_at_10"]),
                    "hits_at_10_ensemble": int(pm["hits_at_10"]),
                }
            )
    pd.DataFrame(lag_rows).to_csv(tables_dir / "latency_tabular.csv", index=False)

    print("\n=== TABULAR WALK-FORWARD SUMMARY (2022-2024) ===", flush=True)
    print(
        sum_df[
            ["model", "n_features", "n_seeds", "ap_seed_mean", "ap_seed_std", "ap_ensemble", "p_at_10_ensemble", "hits_at_10_ensemble"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
