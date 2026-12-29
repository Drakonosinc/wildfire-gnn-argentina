"""Audit B5: Independent optical burned-area validation via Sentinel-2 L2A dNBR (100% MODIS-free).

Validates MCD64A1 burned-area labels and evaluates strictly VIIRS-only (zero-MODIS)
walk-forward models against pure Sentinel-2 L2A dNBR labels across the top 3 peak-burn
months (2022-2024) with low-cloud coverage in R2 Corrientes and R4 Delta del Parana.

Outputs:
  - results/tables/bulletproof_b5_sentinel2_agreement.csv
  - results/tables/bulletproof_b5_sentinel2_models.csv
  - results/tables/bulletproof_b5_sentinel2_bootstrap.csv
"""

from __future__ import annotations

import calendar
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_biome_q1_suite import _prepare_fold_gpu_cache, _train_neural_from_cache  # noqa: E402
from run_q1_bulletproofing import (  # noqa: E402
    BIOME_SLUGS,
    CONTRASTS_8,
    _fetch_firms_range,
    _load_tuning_hps,
)
from run_reviewer_hardening import holm_bonferroni  # noqa: E402
from wildfire_gnn.baselines import run_lightgbm_fold, run_xgboost_fold  # noqa: E402
from wildfire_gnn.data import (  # noqa: E402
    build_firms_features_from_frames,
    get_walkforward_splits,
    load_config,
    select_regime_features,
)
from wildfire_gnn.fwi import add_firms_history_features  # noqa: E402
from wildfire_gnn.region2_ingest import PC_STAC_URL, build_open_region_dataset  # noqa: E402

CLEAR_SCL_CLASSES = (4, 5, 7)  # vegetation, bare/non-vegetated, unclassified low-cloud land
SUB_PER_CELL = 50  # 25 * 50 = 1250 x 1250 raster (~250-300 m pixels)
GRID_N = 25
RAST_N = GRID_N * SUB_PER_CELL


def _parse_baseline(item: Any) -> float:
    raw = item.properties.get("s2:processing_baseline")
    if raw is not None:
        try:
            return float(str(raw).strip())
        except ValueError:
            pass
    dt_str = str(item.properties.get("datetime", ""))
    return 4.0 if dt_str >= "2022-01-25" else 3.0


def _month_bounds(ym: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    year, month = int(ym[:4]), int(ym[5:7])
    last_day = calendar.monthrange(year, month)[1]
    return pd.Timestamp(year, month, 1), pd.Timestamp(year, month, last_day)


def _select_best_scenes_by_tile(
    catalog: Any,
    bbox: list[float],
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_cloud: float = 40.0,
    max_per_tile: int = 2,
) -> list[Any]:
    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start.date()}/{end.date()}",
            query={"eo:cloud_cover": {"lt": max_cloud}},
        ).items()
    )
    by_tile: dict[str, list[Any]] = {}
    for it in items:
        tile = str(it.properties.get("s2:mgrs_tile") or it.id.split("_")[-2])
        by_tile.setdefault(tile, []).append(it)
    selected: list[Any] = []
    for tile_items in by_tile.values():
        tile_items.sort(key=lambda x: float(x.properties.get("eo:cloud_cover", 100.0)))
        selected.extend(tile_items[:max_per_tile])
    return selected


def _read_single_scene_nbr(
    it: Any,
    dst_transform: Any,
    h: int,
    w: int,
) -> tuple[str, tuple[int, int, int, int] | None, np.ndarray | None]:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import WindowError
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    baseline = _parse_baseline(it)
    offset = 1000.0 if baseline >= 4.0 else 0.0
    try:
        with (
            rasterio.open(it.assets["B08"].href) as s8,
            rasterio.open(it.assets["B12"].href) as s12,
            rasterio.open(it.assets["SCL"].href) as sscl,
        ):
            tb = transform_bounds(s8.crs, "EPSG:4326", *s8.bounds)
            win = from_bounds(*tb, transform=dst_transform).round_offsets().round_lengths()
            try:
                win = win.intersection(Window(0, 0, w, h))
            except WindowError:
                return it.id, None, None
            r0, c0 = int(win.row_off), int(win.col_off)
            wh, ww = int(win.height), int(win.width)
            if wh <= 0 or ww <= 0:
                return it.id, None, None
            with (
                WarpedVRT(
                    s8, crs="EPSG:4326", transform=dst_transform,
                    width=w, height=h, resampling=Resampling.bilinear,
                    src_nodata=0, nodata=0,
                ) as v8,
                WarpedVRT(
                    s12, crs="EPSG:4326", transform=dst_transform,
                    width=w, height=h, resampling=Resampling.bilinear,
                    src_nodata=0, nodata=0,
                ) as v12,
                WarpedVRT(
                    sscl, crs="EPSG:4326", transform=dst_transform,
                    width=w, height=h, resampling=Resampling.nearest,
                    src_nodata=0, nodata=0,
                ) as vscl,
            ):
                b8_dn = v8.read(1, window=win).astype(np.float32)
                b12_dn = v12.read(1, window=win).astype(np.float32)
                scl = vscl.read(1, window=win).astype(np.uint8)
    except Exception as exc:
        print(f"    [S2 skip] {it.id}: {exc}", flush=True)
        return it.id, None, None

    clear = np.isin(scl, CLEAR_SCL_CLASSES) & (b8_dn > 0.0) & (b12_dn > 0.0)
    if not np.any(clear):
        return it.id, None, None
    b8 = np.clip((b8_dn - offset) / 10000.0, 0.0, 1.0)
    b12 = np.clip((b12_dn - offset) / 10000.0, 0.0, 1.0)
    denom = b8 + b12
    valid = clear & (denom > 1e-4)
    nbr = np.where(valid, (b8 - b12) / np.where(valid, denom, 1.0), np.nan).astype(np.float32)
    return it.id, (r0, c0, r0 + wh, c0 + ww), nbr


def _build_nbr_median_mosaic(
    items: list[Any],
    dst_transform: Any,
    dst_shape: tuple[int, int],
    label: str = "",
) -> np.ndarray:
    """Build a cloud-masked median NBR mosaic on the shared EPSG:4326 grid (parallel windowed COG reads)."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor, as_completed

    h, w = dst_shape
    if not items:
        return np.full((h, w), np.nan, dtype=np.float32)

    max_layers = 10
    stack = np.full((max_layers, h, w), np.nan, dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.int16)

    done = 0
    total = len(items)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_read_single_scene_nbr, it, dst_transform, h, w) for it in items]
        for fut in as_completed(futs):
            done += 1
            _, box, nbr = fut.result()
            if nbr is not None and box is not None:
                r0, c0, r1, c1 = box
                cnt_sub = counts[r0:r1, c0:c1]
                rem = np.isfinite(nbr) & (cnt_sub < max_layers)
                if np.any(rem):
                    rr, cc = np.nonzero(rem)
                    stack[cnt_sub[rr, cc], r0 + rr, c0 + cc] = nbr[rr, cc]
                    cnt_sub[rr, cc] += 1
            if done == 1 or done % 10 == 0 or done == total:
                print(f"    [S2 {label}] {done}/{total} scenes processed", flush=True)

    out = np.full((h, w), np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r0 in range(0, h, 250):
            r1 = min(h, r0 + 250)
            sl = stack[:, r0:r1, :]
            has_any = np.any(np.isfinite(sl), axis=0)
            if np.any(has_any):
                med = np.nanmedian(sl, axis=0).astype(np.float32)
                out[r0:r1, :] = np.where(has_any, med, np.nan)
    return out


def _compute_episode_s2_labels(
    catalog: Any,
    reg: dict[str, Any],
    ym: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    from rasterio.transform import from_bounds

    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    bbox = [lon_min, lat_min, lon_max, lat_max]
    m_start, m_end = _month_bounds(ym)

    # Try standard [45d pre, 40d post] window; widen to [60d pre, 60d post] if sparse
    pre_items, post_items = [], []
    for pre_d1, pre_d2, post_d1, post_d2, max_cc in (
        (45, 5, 1, 40, 35.0),
        (60, 2, 1, 60, 45.0),
    ):
        pre_items = _select_best_scenes_by_tile(
            catalog, bbox, m_start - pd.Timedelta(days=pre_d1), m_start - pd.Timedelta(days=pre_d2), max_cloud=max_cc, max_per_tile=2
        )
        post_items = _select_best_scenes_by_tile(
            catalog, bbox, m_end + pd.Timedelta(days=post_d1), m_end + pd.Timedelta(days=post_d2), max_cloud=max_cc, max_per_tile=2
        )
        if len(pre_items) >= 4 and len(post_items) >= 4:
            break

    print(f"  [S2 {reg['slug']} {ym}] pre_scenes={len(pre_items)}, post_scenes={len(post_items)}", flush=True)
    if len(pre_items) < 2 or len(post_items) < 2:
        return None

    dst_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, RAST_N, RAST_N)
    nbr_pre = _build_nbr_median_mosaic(pre_items, dst_transform, (RAST_N, RAST_N), label=f"{reg['slug']} {ym} pre")
    nbr_post = _build_nbr_median_mosaic(post_items, dst_transform, (RAST_N, RAST_N), label=f"{reg['slug']} {ym} post")
    dnbr = nbr_pre - nbr_post

    # Cell area in km^2 (latitude-adjusted)
    dlat_km = 111.32 * (lat_max - lat_min) / GRID_N
    dlon_km = 111.32 * np.cos(np.radians(0.5 * (lat_min + lat_max))) * (lon_max - lon_min) / GRID_N
    cell_area_km2 = float(dlat_km * dlon_km)
    px_area_km2 = cell_area_km2 / float(SUB_PER_CELL * SUB_PER_CELL)

    # Reshape into (25, 50, 25, 50) -> (625, 2500) matching assign_grid_cell (row 0 = top/lat_max)
    blocks = dnbr.reshape(GRID_N, SUB_PER_CELL, GRID_N, SUB_PER_CELL).transpose(0, 2, 1, 3).reshape(GRID_N * GRID_N, -1)
    valid_m = np.isfinite(blocks)
    valid_frac = valid_m.mean(axis=1)
    s2_valid = valid_frac >= 0.50

    dnbr_p95 = np.full(GRID_N * GRID_N, np.nan, dtype=np.float32)
    dnbr_max = np.full(GRID_N * GRID_N, np.nan, dtype=np.float32)
    area_015 = np.zeros(GRID_N * GRID_N, dtype=np.float32)
    area_020 = np.zeros(GRID_N * GRID_N, dtype=np.float32)

    for cid in range(GRID_N * GRID_N):
        if not s2_valid[cid]:
            continue
        vals = blocks[cid, valid_m[cid]]
        dnbr_p95[cid] = float(np.percentile(vals, 95))
        dnbr_max[cid] = float(np.max(vals))
        area_015[cid] = float((vals >= 0.15).sum() * px_area_km2)
        area_020[cid] = float((vals >= 0.20).sum() * px_area_km2)

    # >= 0.25 km^2 (~1 MODIS 500 m pixel equivalent)
    s2_burned_015 = (s2_valid & (area_015 >= 0.25)).astype(np.uint8)
    s2_burned_020 = (s2_valid & (area_020 >= 0.25)).astype(np.uint8)
    meta = {
        "episode_ym": ym,
        "pre_scenes": len(pre_items),
        "post_scenes": len(post_items),
        "mean_valid_frac": float(valid_frac.mean()),
        "n_valid_cells": int(s2_valid.sum()),
        "px_area_km2": float(px_area_km2),
    }
    return {
        "s2_valid": s2_valid.astype(np.uint8),
        "dnbr_p95": dnbr_p95,
        "dnbr_max": dnbr_max,
        "s2_burned_015": s2_burned_015,
        "s2_burned_020": s2_burned_020,
        "area_015_km2": area_015,
        "area_020_km2": area_020,
    }, meta


def _agreement_row(
    biome: str,
    slug: str,
    episode: str,
    s2_valid: np.ndarray,
    mcd_burned: np.ndarray,
    s2_015: np.ndarray,
    s2_020: np.ndarray,
    dnbr_p95: np.ndarray,
) -> dict[str, Any]:
    v = s2_valid.astype(bool)
    m = mcd_burned[v].astype(int)
    b15 = s2_015[v].astype(int)
    b20 = s2_020[v].astype(int)
    p95 = dnbr_p95[v].astype(np.float64)

    ov15 = int(((m == 1) & (b15 == 1)).sum())
    prec15 = ov15 / max(1, int(b15.sum()))
    rec15 = ov15 / max(1, int(m.sum()))
    f1_15 = 2 * prec15 * rec15 / max(1e-9, prec15 + rec15)

    ov20 = int(((m == 1) & (b20 == 1)).sum())
    prec20 = ov20 / max(1, int(b20.sum()))
    rec20 = ov20 / max(1, int(m.sum()))
    f1_20 = 2 * prec20 * rec20 / max(1e-9, prec20 + rec20)

    has_both = (m.sum() > 0) and ((1 - m).sum() > 0)
    auc = float(roc_auc_score(m, p95)) if has_both else np.nan
    med_b = float(np.median(p95[m == 1])) if m.sum() > 0 else np.nan
    med_u = float(np.median(p95[m == 0])) if (1 - m).sum() > 0 else np.nan
    mw_p = float(mannwhitneyu(p95[m == 1], p95[m == 0], alternative="greater").pvalue) if has_both else np.nan

    return {
        "biome": biome,
        "slug": slug,
        "episode": episode,
        "n_valid_cells": int(v.sum()),
        "mcd_burned_cells": int(m.sum()),
        "s2_burned_015": int(b15.sum()),
        "s2_burned_020": int(b20.sum()),
        "overlap_015": ov15,
        "precision_015": prec15,
        "recall_015": rec15,
        "f1_015": f1_15,
        "overlap_020": ov20,
        "f1_020": f1_20,
        "roc_auc_dnbr_p95_vs_mcd": auc,
        "median_dnbr_p95_burned": med_b,
        "median_dnbr_p95_unburned": med_u,
        "mannwhitney_p": mw_p,
    }


def _paired_cell_bootstrap(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y_i = np.asarray(y, dtype=np.uint8)
    pa_f = np.asarray(pa, dtype=np.float64)
    pb_f = np.asarray(pb, dtype=np.float64)
    ap_a = float(average_precision_score(y_i, pa_f))
    ap_b = float(average_precision_score(y_i, pb_f))
    obs = ap_a - ap_b
    n = len(y_i)
    deltas = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y_i[idx]
        if ys.sum() == 0 or ys.sum() == n:
            continue
        deltas[valid] = average_precision_score(ys, pa_f[idx]) - average_precision_score(ys, pb_f[idx])
        valid += 1
    d = deltas[:valid]
    if valid == 0:
        return {"ap_a": ap_a, "ap_b": ap_b, "delta_ap": obs, "ci95_low": np.nan, "ci95_high": np.nan, "p_ap": 1.0}
    lo, hi = np.percentile(d, [2.5, 97.5])
    # Two-sided bootstrap p-value centered on null
    p_ge = (np.sum(d >= 0.0) + 1.0) / (valid + 1.0)
    p_le = (np.sum(d <= 0.0) + 1.0) / (valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return {"ap_a": ap_a, "ap_b": ap_b, "delta_ap": obs, "ci95_low": float(lo), "ci95_high": float(hi), "p_ap": p_two}


def _train_viirs_only_wf_preds(
    cfg: dict[str, Any],
    rkey: str,
    slug: str,
    base: Any,
    device: torch.device,
    tables_dir: Path,
    raw_dir: Path,
) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex]:
    """Train strictly VIIRS-only (zero-MODIS) 5-seed WF 2022-2024 models and return daily ens preds."""
    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    years = [2022, 2023, 2024]
    ev_cfg = cfg["evaluation"]
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    bs_cuda = 64 if device.type == "cuda" else 8
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])

    empty_m, v_df = _fetch_firms_range(list(range(2018, 2025)), raw_dir, cfg[rkey], include_modis=False)
    X_f_vo, st_v = build_firms_features_from_frames(empty_m, v_df, base.input_dates, cfg, region_cfg=cfg[rkey])
    print(f"  [B5 VIIRS-only {slug}] matched={st_v['panel_matched_detections']}, active_cd={st_v['active_cell_days']}", flush=True)

    X_35, n_35 = select_regime_features(base.X_base, X_f_vo, "full_35", cfg)
    X_hist4, n_hist4 = add_firms_history_features(X_f_vo, firms_names, window_days=7, decay=0.7)
    X_39 = np.ascontiguousarray(np.concatenate([X_35, X_hist4], axis=-1), dtype=np.float32)
    n_39 = n_35 + n_hist4

    wf_splits = {
        y: get_walkforward_splits(base.target_dates, y, int(ev_cfg["inner_val_days"]), str(ev_cfg["test_start"]))
        for y in years
    }
    d_pool = pd.DatetimeIndex(np.concatenate([base.target_dates[wf_splits[y].eval_days].to_numpy() for y in years]))
    hps = _load_tuning_hps(tables_dir, slug)

    c35 = {y: _prepare_fold_gpu_cache(X_35, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_35, cfg, device) for y in years}
    c39 = {y: _prepare_fold_gpu_cache(X_39, base, wf_splits[y].train_days, wf_splits[y].val_days, wf_splits[y].eval_days, n_39, cfg, device) for y in years}

    ens_preds: dict[str, np.ndarray] = {}
    specs = [
        ("lightgbm_dayt", "lgb", 35), ("lightgbm_hist", "lgb", 39),
        ("xgboost_dayt", "xgb", 35), ("xgboost_hist", "xgb", 39),
        ("cnn_3x3_dayt", "cnn", 35), ("cnn_3x3_hist", "cnn", 39),
        ("gatv2_full_dayt", "gat", 35), ("gatv2_full_hist", "gat", 39),
    ]
    for mname, kind, nf in specs:
        X_u = X_35 if nf == 35 else X_39
        c_u = c35 if nf == 35 else c39
        sp_l = []
        for s in seeds_5:
            parts = []
            for y in years:
                sp = wf_splits[y]
                if kind == "lgb":
                    pr, _ = run_lightgbm_fold(X_u, base.y, sp.train_days, sp.val_days, sp.eval_days, hps["lightgbm"][y], seed=s)
                elif kind == "xgb":
                    pr, _ = run_xgboost_fold(X_u, base.y, sp.train_days, sp.val_days, sp.eval_days, hps["xgboost"][y], seed=s)
                elif kind == "cnn":
                    pr, _ = _train_neural_from_cache("cnn_3x3", s, c_u[y], base_gnn_hp, hps["cnn_3x3"][y], device, batch_size=bs_cuda)
                else:
                    pr, _ = _train_neural_from_cache("gatv2_full", s, c_u[y], base_gnn_hp, hps["gatv2_full"][y], device, batch_size=bs_cuda)
                parts.append(pr)
            sp_l.append(np.concatenate(parts, axis=0))
        ens_preds[mname] = np.mean(np.stack(sp_l, axis=0), axis=0).astype(np.float32)

    del c35, c39
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ens_preds, d_pool


def main() -> None:
    import planetary_computer
    import pystac_client

    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "experiment.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = raw_dir / "sentinel2_b5_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)

    agr_rows: list[dict[str, Any]] = []
    mod_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        print(f"\n================ AUDIT B5: Sentinel-2 L2A dNBR ({slug}) ================", flush=True)
        base, _, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)

        wf_mask = (base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates <= pd.Timestamp("2024-12-31"))
        wf_dates = base.target_dates[wf_mask]
        wf_y = base.y[wf_mask]
        ym_series = wf_dates.strftime("%Y-%m")
        monthly_counts = pd.Series(wf_y.sum(axis=1)).groupby(ym_series).sum().sort_values(ascending=False)
        print(f"  [B5 {slug}] Top 8 burn months (2022-2024):\n{monthly_counts.head(8).to_string()}", flush=True)

        selected_eps: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
        for ym in monthly_counts.index[:10]:
            if len(selected_eps) >= 3:
                break
            ep_cache = cache_dir / f"s2_{slug}_{ym}.npz"
            if ep_cache.is_file():
                z = np.load(ep_cache, allow_pickle=False)
                s2_d = {k: z[k] for k in z.files}
                n_val = int(s2_d["s2_valid"].sum())
            else:
                res = _compute_episode_s2_labels(catalog, reg, ym)
                if res is None:
                    continue
                s2_d, meta = res
                n_val = meta["n_valid_cells"]
                if n_val < int(0.50 * 625):
                    print(f"  [B5 {slug} {ym}] Skipping: only {n_val}/625 clear cells (<50%).", flush=True)
                    continue
                np.savez_compressed(ep_cache, **s2_d)

            m_start, m_end = _month_bounds(ym)
            ep_mask = (wf_dates >= m_start) & (wf_dates <= m_end)
            mcd_ep = (wf_y[ep_mask].sum(axis=0) > 0).astype(np.uint8)
            row_ep = _agreement_row(
                rkey, slug, ym, s2_d["s2_valid"], mcd_ep, s2_d["s2_burned_015"], s2_d["s2_burned_020"], s2_d["dnbr_p95"]
            )
            agr_rows.append(row_ep)
            print(
                f"  [B5 {slug} {ym}] valid={row_ep['n_valid_cells']} mcd={row_ep['mcd_burned_cells']} "
                f"s2_015={row_ep['s2_burned_015']} F1={row_ep['f1_015']:.3f} AUC={row_ep['roc_auc_dnbr_p95_vs_mcd']:.3f} "
                f"p={row_ep['mannwhitney_p']:.2e}",
                flush=True,
            )
            selected_eps.append((ym, s2_d, mcd_ep))

        if not selected_eps:
            print(f"  [B5 ERROR] No usable Sentinel-2 episodes found for {slug}!", flush=True)
            continue

        # Pooled agreement row
        pool_v = np.concatenate([e[1]["s2_valid"] for e in selected_eps])
        pool_mcd = np.concatenate([e[2] for e in selected_eps])
        pool_s2_015 = np.concatenate([e[1]["s2_burned_015"] for e in selected_eps])
        pool_s2_020 = np.concatenate([e[1]["s2_burned_020"] for e in selected_eps])
        pool_p95 = np.concatenate([e[1]["dnbr_p95"] for e in selected_eps])
        row_pool = _agreement_row(rkey, slug, "POOLED_3EP", pool_v, pool_mcd, pool_s2_015, pool_s2_020, pool_p95)
        agr_rows.append(row_pool)
        print(
            f"  [B5 {slug} POOLED_3EP] valid={row_pool['n_valid_cells']} mcd={row_pool['mcd_burned_cells']} "
            f"s2_015={row_pool['s2_burned_015']} F1={row_pool['f1_015']:.3f} AUC={row_pool['roc_auc_dnbr_p95_vs_mcd']:.3f} "
            f"med_b={row_pool['median_dnbr_p95_burned']:.3f} med_u={row_pool['median_dnbr_p95_unburned']:.3f} p={row_pool['mannwhitney_p']:.2e}",
            flush=True,
        )
        pd.DataFrame(agr_rows).to_csv(tables_dir / "bulletproof_b5_sentinel2_agreement.csv", index=False)

        # Train VIIRS-only (zero-MODIS) models & evaluate against PURE Sentinel-2 dNBR labels!
        ens_preds, d_pool = _train_viirs_only_wf_preds(cfg, rkey, slug, base, device, tables_dir, raw_dir)
        ep_probs: dict[str, np.ndarray] = {}
        v_mask = pool_v.astype(bool)
        y15_v = pool_s2_015[v_mask].astype(np.uint8)
        y20_v = pool_s2_020[v_mask].astype(np.uint8)
        mcd_v = pool_mcd[v_mask].astype(np.uint8)

        for mname, parr in ens_preds.items():
            ep_p_list = []
            for ym, _, _ in selected_eps:
                m_start, m_end = _month_bounds(ym)
                em = (d_pool >= m_start) & (d_pool <= m_end)
                p_clip = np.clip(parr[em].astype(np.float64), 0.0, 1.0)
                # Cumulative probability of >=1 burn event during the episode month
                p_ep = (1.0 - np.prod(1.0 - p_clip, axis=0)).astype(np.float32)
                ep_p_list.append(p_ep)
            p_pool_v = np.concatenate(ep_p_list)[v_mask]
            ep_probs[mname] = p_pool_v
            ap_015 = float(average_precision_score(y15_v, p_pool_v)) if y15_v.sum() > 0 else np.nan
            auc_015 = float(roc_auc_score(y15_v, p_pool_v)) if (y15_v.sum() > 0 and y15_v.sum() < len(y15_v)) else np.nan
            ap_020 = float(average_precision_score(y20_v, p_pool_v)) if y20_v.sum() > 0 else np.nan
            auc_020 = float(roc_auc_score(y20_v, p_pool_v)) if (y20_v.sum() > 0 and y20_v.sum() < len(y20_v)) else np.nan
            ap_mcd = float(average_precision_score(mcd_v, p_pool_v)) if mcd_v.sum() > 0 else np.nan
            mod_rows.append({
                "biome": rkey, "slug": slug, "n_valid_ep_cells": int(v_mask.sum()),
                "s2_pos_015": int(y15_v.sum()), "s2_pos_020": int(y20_v.sum()), "mcd_pos": int(mcd_v.sum()),
                "model": mname, "ap_s2_015": ap_015, "roc_s2_015": auc_015,
                "ap_s2_020": ap_020, "roc_s2_020": auc_020, "ap_mcd": ap_mcd,
            })
            print(f"  [B5 MODEL {slug}] {mname:16s} AP_S2(0.15)={ap_015:.4f} ROC_S2={auc_015:.4f} AP_S2(0.20)={ap_020:.4f} AP_MCD={ap_mcd:.4f}", flush=True)

        # Paired cell-level bootstrap (B=10,000, m=8 Holm per biome) on pure Sentinel-2 s2_burned_015
        b_list = []
        for ma, mb in CONTRASTS_8:
            bt = _paired_cell_bootstrap(y15_v, ep_probs[ma], ep_probs[mb], n_boot=10000, seed=42)
            b_list.append({
                "biome": rkey, "slug": slug, "target": "s2_burned_015",
                "model_a": ma, "model_b": mb, **bt,
            })
        dfb = pd.DataFrame(b_list)
        dfb["p_holm_ap"] = holm_bonferroni(dfb["p_ap"].to_numpy())
        boot_rows.append(dfb)

        # Incremental save
        pd.DataFrame(agr_rows).to_csv(tables_dir / "bulletproof_b5_sentinel2_agreement.csv", index=False)
        pd.DataFrame(mod_rows).to_csv(tables_dir / "bulletproof_b5_sentinel2_models.csv", index=False)
        pd.concat(boot_rows, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_bootstrap.csv", index=False)

    print(f"\nAUDIT_B5_SENTINEL2_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
