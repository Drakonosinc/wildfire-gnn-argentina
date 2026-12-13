"""GPU-resident Walk-Forward & Frozen OOT runner for neural/GNN models, calibration, and attention diagnostics."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire_gnn.data import (  # noqa: E402
    FoldSplits,
    fit_edge_scaler,
    fit_feature_scaler,
    get_frozen_oot_splits,
    get_walkforward_splits,
    load_config,
    load_gnn_base,
    select_regime_features,
    shift_firms_lag,
)
from wildfire_gnn.metrics import (  # noqa: E402
    apply_platt_scaler,
    compute_fold_metrics,
    expected_calibration_error,
    fit_platt_scaler,
    prior_shift_calibrate,
    sigmoid_np,
)
from wildfire_gnn.models_gnn import build_neural_model  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402


DEFAULT_EXPERIMENTS = [
    "mlp:local_32",
    "mlp:full_35",
    "gcn:local_32",
    "gcn:full_35",
    "graphsage:local_32",
    "graphsage:full_35",
    "gatv2_noedge_attr:local_32",
    "gatv2_noedge_attr:full_35",
    "gatv2_nowind:local_32",
    "gatv2_nowind:full_35",
    "gatv2_full:local_32",
    "gatv2_full:full_35",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_batched_edge_index(edge_index_1: torch.Tensor, n_nodes: int, batch_size: int) -> torch.Tensor:
    """Replicate directed edge_index for disconnected batched daily graphs."""
    offsets = torch.arange(batch_size, device=edge_index_1.device, dtype=torch.long) * n_nodes
    return (edge_index_1.unsqueeze(1) + offsets.view(1, batch_size, 1)).reshape(2, batch_size * edge_index_1.shape[1])


def prepare_fold_tensors(
    X: np.ndarray,
    base,
    splits: FoldSplits,
    feat_names: list[str],
    unscaled_cols: set[str],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pre-scale split node & edge tensors once on CPU and move to GPU memory."""
    scale_idx, x_mean, x_std = fit_feature_scaler(X, splits.train_days, feat_names, unscaled_cols)
    edge_mean, edge_std = fit_edge_scaler(base, splits.train_days)

    def build_split(days: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = X[days].copy()
        xs[:, :, scale_idx] = (xs[:, :, scale_idx] - x_mean) / x_std
        w = base.wind_uv[days]
        proj = (
            w[:, base.edge_src_point, 0] * base.dir_east[None, :]
            + w[:, base.edge_src_point, 1] * base.dir_north[None, :]
        )
        stat_dist = np.broadcast_to(base.edge_static[None, :, 0], proj.shape)
        stat_elev = np.broadcast_to(base.edge_static[None, :, 1], proj.shape)
        ea_full = np.stack([stat_dist, proj, stat_elev], axis=-1).astype(np.float32)
        ea_full = (ea_full - edge_mean) / edge_std
        return (
            torch.from_numpy(np.ascontiguousarray(xs, dtype=np.float32)).to(device),
            torch.from_numpy(np.ascontiguousarray(ea_full, dtype=np.float32)).to(device),
            torch.from_numpy(np.ascontiguousarray(base.y[days], dtype=np.float32)).to(device),
        )

    X_tr, EA_tr, Y_tr = build_split(splits.train_days)
    X_va, EA_va, Y_va = build_split(splits.val_days)
    X_ev, EA_ev, Y_ev = build_split(splits.eval_days)
    return {
        "X_tr": X_tr,
        "EA_tr": EA_tr,
        "Y_tr": Y_tr,
        "X_va": X_va,
        "EA_va": EA_va,
        "Y_va": Y_va,
        "X_ev": X_ev,
        "EA_ev": EA_ev,
        "Y_ev": Y_ev,
        "edge_index_1": torch.as_tensor(base.edge_index, dtype=torch.long, device=device),
    }


def _slice_edge_attr(EA_full: torch.Tensor, arch: str) -> torch.Tensor | None:
    if arch in ("gatv2_full", "gatv2_1layer"):
        return EA_full
    if arch == "gatv2_nowind":
        return EA_full[:, :, [0, 2]]
    if arch == "gatv2_dist_only":
        return EA_full[:, :, [0]]
    if arch == "gatv2_elev_only":
        return EA_full[:, :, [2]]
    return None


def _predict_logits(
    model: torch.nn.Module,
    X_split: torch.Tensor,
    EA_split: torch.Tensor | None,
    edge_index_1: torch.Tensor,
    edge_cache: dict[int, torch.Tensor],
    batch_size: int,
    n_nodes: int,
) -> np.ndarray:
    model.eval()
    n_days = X_split.shape[0]
    out_chunks = []
    with torch.no_grad():
        for start in range(0, n_days, batch_size):
            end = min(start + batch_size, n_days)
            bs = end - start
            if bs not in edge_cache:
                edge_cache[bs] = build_batched_edge_index(edge_index_1, n_nodes, bs)
            xb = X_split[start:end].reshape(bs * n_nodes, X_split.shape[-1])
            eab = EA_split[start:end].reshape(bs * edge_index_1.shape[1], EA_split.shape[-1]) if EA_split is not None else None
            logits = model(xb, edge_cache[bs], eab)
            out_chunks.append(logits.view(bs, n_nodes).detach().cpu().numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


def train_and_eval_gpu_fold(
    arch: str,
    seed: int,
    fold_tensors: dict[str, torch.Tensor],
    in_channels: int,
    cfg: dict,
    device: torch.device,
) -> dict:
    hp = cfg["hyperparameters"]["gnn"]
    n_nodes = int(cfg["region"]["n_nodes"])
    bs = int(hp["batch_size"]) if device.type == "cuda" else 8

    X_tr, Y_tr = fold_tensors["X_tr"], fold_tensors["Y_tr"]
    X_va, Y_va = fold_tensors["X_va"], fold_tensors["Y_va"]
    X_ev = fold_tensors["X_ev"]
    EA_tr = _slice_edge_attr(fold_tensors["EA_tr"], arch)
    EA_va = _slice_edge_attr(fold_tensors["EA_va"], arch)
    EA_ev = _slice_edge_attr(fold_tensors["EA_ev"], arch)
    ei_1 = fold_tensors["edge_index_1"]

    edge_cache: dict[int, torch.Tensor] = {}

    set_seed(seed)
    model = build_neural_model(arch, in_channels, hp).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    pos = int((Y_tr > 0.5).sum().item())
    neg = int(Y_tr.numel() - pos)
    pos_weight_val = float((neg / pos) * float(hp["pos_weight_scale"]))
    pos_weight_t = torch.tensor(pos_weight_val, device=device, dtype=torch.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
    )

    best_val_ap = -1.0
    best_state = None
    best_epoch = 0
    patience_left = int(hp["patience"])
    n_tr = X_tr.shape[0]
    y_va_np = Y_va.detach().cpu().numpy().astype(np.uint8).ravel()
    t0 = time.perf_counter()

    for epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            cur_bs = int(idx.shape[0])
            if cur_bs not in edge_cache:
                edge_cache[cur_bs] = build_batched_edge_index(ei_1, n_nodes, cur_bs)
            xb = X_tr[idx].reshape(cur_bs * n_nodes, in_channels)
            yb = Y_tr[idx].reshape(cur_bs * n_nodes)
            eab = EA_tr[idx].reshape(cur_bs * ei_1.shape[1], EA_tr.shape[-1]) if EA_tr is not None else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, edge_cache[cur_bs], eab)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        va_logits = _predict_logits(model, X_va, EA_va, ei_1, edge_cache, bs * 2, n_nodes)
        val_ap = float(average_precision_score(y_va_np, sigmoid_np(va_logits).ravel()))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = int(hp["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_logits = _predict_logits(model, X_va, EA_va, ei_1, edge_cache, bs * 2, n_nodes)
    ev_logits = _predict_logits(model, X_ev, EA_ev, ei_1, edge_cache, bs * 2, n_nodes)
    elapsed = time.perf_counter() - t0

    a_platt, b_platt = fit_platt_scaler(va_logits, y_va_np)
    probs_raw = sigmoid_np(ev_logits)
    probs_prior = prior_shift_calibrate(ev_logits, pos_weight_val)
    probs_platt = apply_platt_scaler(ev_logits, a_platt, b_platt)

    return {
        "model": model,
        "logits_eval": ev_logits,
        "probs_raw": probs_raw,
        "probs_prior": probs_prior,
        "probs_platt": probs_platt,
        "pos_weight": pos_weight_val,
        "platt_a": a_platt,
        "platt_b": b_platt,
        "n_params": float(n_params),
        "best_epoch": float(best_epoch),
        "best_val_ap": float(best_val_ap),
        "train_eval_sec": float(elapsed),
    }


def compute_attention_diagnostics(
    model: torch.nn.Module,
    fold_tensors: dict[str, torch.Tensor],
    base,
    eval_days: np.ndarray,
) -> dict[str, float]:
    """Measure normalized GATv2 attention entropy & alignment with downwind edge projection."""
    model.eval()
    X_ev = fold_tensors["X_ev"]
    EA_ev = fold_tensors["EA_ev"]
    ei_1 = fold_tensors["edge_index_1"]
    n_nodes = X_ev.shape[1]
    dst = ei_1[1]

    # Degree per destination node in static directed graph
    deg = torch.bincount(dst, minlength=n_nodes).to(torch.float32).clamp(min=2.0)
    log_deg = torch.log(deg)

    entropies = []
    corr_pearson = []
    corr_spearman = []

    with torch.no_grad():
        for i in range(X_ev.shape[0]):
            _, (_, alpha) = model(X_ev[i], ei_1, EA_ev[i], return_attention=True)
            a_mean = alpha.mean(dim=-1).clamp(min=1e-12)  # (E,)
            # Per-node Shannon entropy of incoming attention weights
            terms = -a_mean * torch.log(a_mean)
            node_h = torch.zeros(n_nodes, device=a_mean.device, dtype=torch.float32)
            node_h.scatter_add_(0, dst, terms)
            norm_h = (node_h / log_deg).mean().item()
            entropies.append(float(norm_h))

            # Compare attention weight against downwind projection on that day
            d_idx = int(eval_days[i])
            w = base.wind_uv[d_idx]
            proj = w[base.edge_src_point, 0] * base.dir_east + w[base.edge_src_point, 1] * base.dir_north
            a_np = a_mean.detach().cpu().numpy()
            if np.std(proj) > 1e-8 and np.std(a_np) > 1e-8:
                corr_pearson.append(float(np.corrcoef(a_np, proj)[0, 1]))
                corr_spearman.append(float(spearmanr(a_np, proj).statistic))

    return {
        "mean_norm_entropy": float(np.mean(entropies)),
        "std_norm_entropy": float(np.std(entropies)),
        "mean_pearson_attn_wind": float(np.mean(corr_pearson)) if corr_pearson else 0.0,
        "mean_spearman_attn_wind": float(np.mean(corr_spearman)) if corr_spearman else 0.0,
    }


def _cal_metrics(y_true: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y_1d = y_true.ravel().astype(np.uint8)
    p_1d = np.clip(p.ravel().astype(np.float64), 0.0, 1.0)
    return float(brier_score_loss(y_1d, p_1d)), float(expected_calibration_error(y_1d, p_1d, n_bins=15))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    base = load_gnn_base(ROOT / "data" / "raw" / "gnn_model", cfg)
    X_firms = np.load(ROOT / "data" / "processed" / "firms_features.npy", allow_pickle=False).astype(np.float32)

    ev_cfg = cfg["evaluation"]
    years = [int(y) for y in ev_cfg["walkforward_years"]]
    seeds = args.seeds if args.seeds else [int(s) for s in ev_cfg["seeds"]]
    top_k = tuple(int(k) for k in ev_cfg["top_k"])
    unscaled_cols = set(cfg["features"]["unscaled_cols"])
    inner_val_days = int(ev_cfg["inner_val_days"])
    test_start = str(ev_cfg["test_start"])
    n_nodes = int(cfg["region"]["n_nodes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running GPU-resident GNN suite on device={device}, seeds={seeds}", flush=True)

    tables_dir = ROOT / "results" / "tables"
    preds_dir = ROOT / "results" / "preds"
    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    wf_splits = {y: get_walkforward_splits(base.target_dates, y, inner_val_days, test_start) for y in years}
    y_pooled = np.concatenate([base.y[wf_splits[y].eval_days] for y in years], axis=0)
    dates_pooled = pd.DatetimeIndex(
        np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years])
    )

    # Precompute GPU fold tensors per regime so all 6 architectures reuse them immediately
    regimes_needed = sorted({spec.split(":")[1] for spec in args.experiments})
    regime_data = {r: select_regime_features(base.X_base, X_firms, r, cfg) for r in regimes_needed}

    fold_seed_rows = []
    seed_rows = []
    summary_rows = []
    attn_rows = []

    for regime in regimes_needed:
        X_reg, feat_names = regime_data[regime]
        fold_tensors_by_year = {
            y: prepare_fold_tensors(X_reg, base, wf_splits[y], feat_names, unscaled_cols, device) for y in years
        }
        regime_archs = [spec.split(":")[0] for spec in args.experiments if spec.split(":")[1] == regime]

        for arch in regime_archs:
            model_key = f"{arch}:{regime}"
            print(f"\n=== Neural/GNN: {model_key} ({len(feat_names)} feats) ===", flush=True)
            seed_platt_list = []
            seed_prior_list = []
            seed_raw_list = []

            for seed in seeds:
                fold_platt, fold_prior, fold_raw = [], [], []
                sec_total = 0.0
                n_params = 0.0

                for year in years:
                    out = train_and_eval_gpu_fold(arch, seed, fold_tensors_by_year[year], len(feat_names), cfg, device)
                    sp = wf_splits[year]
                    y_ev = base.y[sp.eval_days]
                    d_ev = base.target_dates[sp.eval_days]

                    m = compute_fold_metrics(y_ev, out["probs_platt"], d_ev, n_nodes=n_nodes, top_k=top_k)
                    b_raw, e_raw = _cal_metrics(y_ev, out["probs_raw"])
                    b_pri, e_pri = _cal_metrics(y_ev, out["probs_prior"])
                    m.update(
                        {
                            "model": model_key,
                            "arch": arch,
                            "regime": regime,
                            "n_features": float(len(feat_names)),
                            "seed": float(seed),
                            "fold_year": float(year),
                            "n_params": out["n_params"],
                            "best_epoch": out["best_epoch"],
                            "train_eval_sec": out["train_eval_sec"],
                            "brier_raw": b_raw,
                            "ece_raw": e_raw,
                            "brier_prior": b_pri,
                            "ece_prior": e_pri,
                            "brier_platt": m["brier"],
                            "ece_platt": m["ece_15"],
                        }
                    )
                    fold_seed_rows.append(m)
                    fold_platt.append(out["probs_platt"])
                    fold_prior.append(out["probs_prior"])
                    fold_raw.append(out["probs_raw"])
                    sec_total += out["train_eval_sec"]
                    n_params = out["n_params"]

                    if arch == "gatv2_full" and seed == seeds[0]:
                        diag = compute_attention_diagnostics(out["model"], fold_tensors_by_year[year], base, sp.eval_days)
                        diag.update({"model": model_key, "fold_year": year})
                        attn_rows.append(diag)

                    print(
                        f"  seed={seed:4d} | year={year} | AP={m['ap']:.6f} | P@10={m['precision_at_10']*100:.3f}% "
                        f"| ECE_raw={e_raw:.4f} -> ECE_platt={m['ece_15']:.5f} | ep={int(out['best_epoch']):2d} | {out['train_eval_sec']:.1f}s",
                        flush=True,
                    )

                p_platt_s = np.concatenate(fold_platt, axis=0)
                p_prior_s = np.concatenate(fold_prior, axis=0)
                p_raw_s = np.concatenate(fold_raw, axis=0)
                seed_platt_list.append(p_platt_s)
                seed_prior_list.append(p_prior_s)
                seed_raw_list.append(p_raw_s)

                sm = compute_fold_metrics(y_pooled, p_platt_s, dates_pooled, n_nodes=n_nodes, top_k=top_k)
                b_raw_s, e_raw_s = _cal_metrics(y_pooled, p_raw_s)
                b_pri_s, e_pri_s = _cal_metrics(y_pooled, p_prior_s)
                sm.update(
                    {
                        "model": model_key,
                        "arch": arch,
                        "regime": regime,
                        "n_features": float(len(feat_names)),
                        "seed": float(seed),
                        "n_params": n_params,
                        "brier_raw": b_raw_s,
                        "ece_raw": e_raw_s,
                        "brier_prior": b_pri_s,
                        "ece_prior": e_pri_s,
                        "total_train_eval_sec": sec_total,
                    }
                )
                seed_rows.append(sm)

            p_ens_platt = np.mean(np.stack(seed_platt_list, axis=0), axis=0).astype(np.float32)
            p_ens_prior = np.mean(np.stack(seed_prior_list, axis=0), axis=0).astype(np.float32)
            p_ens_raw = np.mean(np.stack(seed_raw_list, axis=0), axis=0).astype(np.float32)
            np.savez_compressed(preds_dir / f"{arch}_{regime}_ensemble_2022_2024.npz", probs=p_ens_platt)
            np.savez_compressed(preds_dir / f"{arch}_{regime}_raw_ensemble_2022_2024.npz", probs=p_ens_raw)

            em = compute_fold_metrics(y_pooled, p_ens_platt, dates_pooled, n_nodes=n_nodes, top_k=top_k)
            b_raw_e, e_raw_e = _cal_metrics(y_pooled, p_ens_raw)
            b_pri_e, e_pri_e = _cal_metrics(y_pooled, p_ens_prior)
            sub_s = [r for r in seed_rows if r["model"] == model_key]

            summary_rows.append(
                {
                    "model": model_key,
                    "arch": arch,
                    "regime": regime,
                    "n_features": len(feat_names),
                    "n_params": int(sub_s[0]["n_params"]),
                    "n_seeds": len(seeds),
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
                    "brier_raw": b_raw_e,
                    "ece_raw": e_raw_e,
                    "brier_prior": b_pri_e,
                    "ece_prior": e_pri_e,
                    "brier_platt": float(em["brier"]),
                    "ece_platt": float(em["ece_15"]),
                    "mean_sec_per_seed_3folds": float(np.mean([r["total_train_eval_sec"] for r in sub_s])),
                    "total_gpu_sec": float(np.sum([r["total_train_eval_sec"] for r in sub_s])),
                }
            )
        del fold_tensors_by_year
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(fold_seed_rows).to_csv(tables_dir / "gnn_walkforward_by_fold_seed.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(tables_dir / "gnn_walkforward_by_seed.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(tables_dir / "gnn_walkforward_summary.csv", index=False)
    pd.DataFrame(attn_rows).to_csv(tables_dir / "gatv2_attention_diagnostics.csv", index=False)

    # Frozen Out-of-Time Evaluation (2025-02-05 onward)
    print("\n=== GNN FROZEN OUT-OF-TIME (2025-02-05 onward) ===", flush=True)
    oot_sp = get_frozen_oot_splits(base.target_dates, inner_val_days, test_start)
    y_oot = base.y[oot_sp.eval_days]
    d_oot = base.target_dates[oot_sp.eval_days]
    oot_rows = []

    for regime in regimes_needed:
        X_reg, feat_names = regime_data[regime]
        oot_tensors = prepare_fold_tensors(X_reg, base, oot_sp, feat_names, unscaled_cols, device)
        regime_archs = [spec.split(":")[0] for spec in args.experiments if spec.split(":")[1] == regime]
        for arch in regime_archs:
            model_key = f"{arch}:{regime}"
            seed_platt, seed_aps, secs = [], [], []
            for seed in seeds:
                out = train_and_eval_gpu_fold(arch, seed, oot_tensors, len(feat_names), cfg, device)
                sm = compute_fold_metrics(y_oot, out["probs_platt"], d_oot, n_nodes=n_nodes, top_k=top_k)
                seed_platt.append(out["probs_platt"])
                seed_aps.append(float(sm["ap"]))
                secs.append(out["train_eval_sec"])
            p_oot_ens = np.mean(np.stack(seed_platt, axis=0), axis=0).astype(np.float32)
            np.savez_compressed(preds_dir / f"{arch}_{regime}_oot_2025_2026.npz", probs=p_oot_ens)
            em = compute_fold_metrics(y_oot, p_oot_ens, d_oot, n_nodes=n_nodes, top_k=top_k)
            oot_rows.append(
                {
                    "model": model_key,
                    "family": arch,
                    "regime": regime,
                    "n_features": len(feat_names),
                    "n_seeds": len(seeds),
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
            print(f"  OOT {model_key:26s} | AP={em['ap']:.6f} | P@10={em['precision_at_10']*100:.3f}%", flush=True)
        del oot_tensors
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(oot_rows).to_csv(tables_dir / "gnn_oot_2025_2026.csv", index=False)

    # GNN Latency Sensitivity (lags 0..3 for graphsage:local_32 and gatv2_full:full_35, 3 seeds)
    print("\n=== GNN LATENCY SENSITIVITY ===", flush=True)
    lat_rows = []
    for row in summary_rows:
        if row["model"] in ("graphsage:local_32", "gatv2_full:full_35"):
            lat_rows.append(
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
        X_firms_lag = shift_firms_lag(X_firms, lag_days)
        for arch, regime in (("graphsage", "local_32"), ("gatv2_full", "full_35")):
            X_reg_lag, fnames = select_regime_features(base.X_base, X_firms_lag, regime, cfg)
            ft = {y: prepare_fold_tensors(X_reg_lag, base, wf_splits[y], fnames, unscaled_cols, device) for y in years}
            seed_ps, seed_aps = [], []
            for seed in lat_seeds:
                fp = [train_and_eval_gpu_fold(arch, seed, ft[y], len(fnames), cfg, device)["probs_platt"] for y in years]
                p_s = np.concatenate(fp, axis=0)
                seed_ps.append(p_s)
                seed_aps.append(float(compute_fold_metrics(y_pooled, p_s, dates_pooled, n_nodes=n_nodes, top_k=(10,))["ap"]))
            p_ens = np.mean(np.stack(seed_ps, axis=0), axis=0).astype(np.float32)
            pm = compute_fold_metrics(y_pooled, p_ens, dates_pooled, n_nodes=n_nodes, top_k=(10,))
            lat_rows.append(
                {
                    "lag_days": lag_days,
                    "model": f"{arch}:{regime}",
                    "ap_mean": float(np.mean(seed_aps)),
                    "ap_std": float(np.std(seed_aps, ddof=1)) if len(seed_aps) > 1 else 0.0,
                    "ap_ensemble": float(pm["ap"]),
                    "p_at_10_ensemble": float(pm["precision_at_10"]),
                    "hits_at_10_ensemble": int(pm["hits_at_10"]),
                }
            )
            del ft
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  lag={lag_days}d | {arch}:{regime} | AP={pm['ap']:.6f} | P@10={pm['precision_at_10']*100:.3f}%", flush=True)
    pd.DataFrame(lat_rows).to_csv(tables_dir / "latency_gnn.csv", index=False)


if __name__ == "__main__":
    main()
