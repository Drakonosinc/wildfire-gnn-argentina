"""Audit B5 (v1.3.0): External optical evaluation via Sentinel-2 L2A dNBR.

Upgrades from v1.2.0 to address all external audit points:
  1. Ex-ante episode selection strictly by monthly VIIRS active-fire counts
     (zero dependence on MCD64A1 burn counts).
  2. Dual Scene Classification Layer (SCL) masking computed in a single STAC pass:
     strict ``SCL in {4, 5}`` (vegetation, bare soil) vs. ``SCL in {4, 5, 7}``
     (adding low-probability cloud / unclassified land, which can retain dark scars).
  3. Spatial macro-block cluster bootstrap (25 contiguous 5x5 cell blocks shared
     across pooled episodes, B=10,000, m=8 Holm) replacing i.i.d. cell resampling.
  4. Honest framing: VIIRS-only predictors trained on MCD64A1 evaluated externally
     against uncalibrated Sentinel-2 L2A dNBR spectral-change severity targets.

Outputs:
  - results/tables/bulletproof_b5_sentinel2_agreement.csv
  - results/tables/bulletproof_b5_sentinel2_models.csv
  - results/tables/bulletproof_b5_sentinel2_bootstrap.csv
  - results/tables/bulletproof_b5_sentinel2_refined_models.csv
  - results/tables/bulletproof_b5_sentinel2_refined_bootstrap.csv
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
from scipy.stats import mannwhitneyu, spearmanr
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
from wildfire_gnn.metrics import paired_spatial_block_bootstrap  # noqa: E402
from wildfire_gnn.region2_ingest import PC_STAC_URL, build_open_region_dataset  # noqa: E402

SCL_STRICT = (4, 5)  # vegetation, non-vegetated/bare land
SCL_INCL7 = (4, 5, 7)  # adds low-probability cloud / unclassified land (sensitivity)
SCL_MODES = ("scl45", "scl457")
SELECTION_BASIS = "viirs_exante_top3"
SUB_PER_CELL = 50  # 25 * 50 = 1250 x 1250 raster (~250-300 m pixels)
GRID_N = 25
RAST_N = GRID_N * SUB_PER_CELL
# 25 contiguous 5x5 spatial macro-blocks on the 25x25 grid (0..24)
BLOCK_IDS_625 = (((np.arange(GRID_N * GRID_N) // GRID_N) // 5) * 5 + ((np.arange(GRID_N * GRID_N) % GRID_N) // 5)).astype(np.int64)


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
    last_exc: Exception | None = None
    items: list[Any] = []
    for attempt in range(4):
        try:
            items = list(
                catalog.search(
                    collections=["sentinel-2-l2a"],
                    bbox=bbox,
                    datetime=f"{start.date()}/{end.date()}",
                    query={"eo:cloud_cover": {"lt": max_cloud}},
                ).items()
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            wait_s = 5 * (attempt + 1)
            print(f"    [STAC retry {attempt+1}/4] {exc}; sleeping {wait_s}s", flush=True)
            time.sleep(wait_s)
    if last_exc is not None:
        raise last_exc
    by_tile: dict[str, list[Any]] = {}
    for it in items:
        tile = str(it.properties.get("s2:mgrs_tile") or it.id.split("_")[-2])
        by_tile.setdefault(tile, []).append(it)
    selected: list[Any] = []
    for tile_items in by_tile.values():
        tile_items.sort(key=lambda x: float(x.properties.get("eo:cloud_cover", 100.0)))
        selected.extend(tile_items[:max_per_tile])
    return selected


def _read_single_scene_nbr_dual(
    it: Any,
    dst_transform: Any,
    h: int,
    w: int,
) -> tuple[str, tuple[int, int, int, int] | None, np.ndarray | None, np.ndarray | None]:
    """Read B08, B12, SCL once and return NBR arrays for both SCL {4,5} and SCL {4,5,7}."""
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
                return it.id, None, None, None
            r0, c0 = int(win.row_off), int(win.col_off)
            wh, ww = int(win.height), int(win.width)
            if wh <= 0 or ww <= 0:
                return it.id, None, None, None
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
        return it.id, None, None, None

    pos_dn = (b8_dn > 0.0) & (b12_dn > 0.0)
    clear_45 = np.isin(scl, SCL_STRICT) & pos_dn
    clear_457 = np.isin(scl, SCL_INCL7) & pos_dn
    if not np.any(clear_457):
        return it.id, None, None, None

    b8 = np.clip((b8_dn - offset) / 10000.0, 0.0, 1.0)
    b12 = np.clip((b12_dn - offset) / 10000.0, 0.0, 1.0)
    denom = b8 + b12
    ok_d = denom > 1e-4
    nbr_raw = np.where(ok_d, (b8 - b12) / np.where(ok_d, denom, 1.0), np.nan).astype(np.float32)
    nbr_45 = np.where(clear_45 & ok_d, nbr_raw, np.nan).astype(np.float32)
    nbr_457 = np.where(clear_457 & ok_d, nbr_raw, np.nan).astype(np.float32)
    return it.id, (r0, c0, r0 + wh, c0 + ww), nbr_45, nbr_457


def sort_sentinel2_items_deterministically(items: list[Any]) -> list[Any]:
    """Sort Sentinel-2 STAC items deterministically by (cloud cover, item ID)."""
    return sorted(
        items,
        key=lambda it: (float(it.properties.get("eo:cloud_cover", 100.0)), str(it.id)),
    )


def _build_nbr_median_mosaic_dual(
    items: list[Any],
    dst_transform: Any,
    dst_shape: tuple[int, int],
    label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Build cloud-masked median NBR mosaics for SCL {4,5} and SCL {4,5,7} in one deterministic pass."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    h, w = dst_shape
    if not items:
        empty = np.full((h, w), np.nan, dtype=np.float32)
        return empty, empty.copy()

    sorted_items = sort_sentinel2_items_deterministically(items)
    max_layers = 10
    stack_45 = np.full((max_layers, h, w), np.nan, dtype=np.float32)
    counts_45 = np.zeros((h, w), dtype=np.int16)
    stack_457 = np.full((max_layers, h, w), np.nan, dtype=np.float32)
    counts_457 = np.zeros((h, w), dtype=np.int16)

    done = 0
    total = len(sorted_items)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_read_single_scene_nbr_dual, it, dst_transform, h, w) for it in sorted_items]
        # Consume futures strictly in sorted_items order so layer stacking never depends on thread timing.
        for fut in futs:
            done += 1
            _, box, nbr_45, nbr_457 = fut.result()
            if box is not None:
                r0, c0, r1, c1 = box
                if nbr_45 is not None:
                    c_sub = counts_45[r0:r1, c0:c1]
                    rem = np.isfinite(nbr_45) & (c_sub < max_layers)
                    if np.any(rem):
                        rr, cc = np.nonzero(rem)
                        stack_45[c_sub[rr, cc], r0 + rr, c0 + cc] = nbr_45[rr, cc]
                        c_sub[rr, cc] += 1
                if nbr_457 is not None:
                    c_sub = counts_457[r0:r1, c0:c1]
                    rem = np.isfinite(nbr_457) & (c_sub < max_layers)
                    if np.any(rem):
                        rr, cc = np.nonzero(rem)
                        stack_457[c_sub[rr, cc], r0 + rr, c0 + cc] = nbr_457[rr, cc]
                        c_sub[rr, cc] += 1
            if done == 1 or done % 10 == 0 or done == total:
                print(f"    [S2 {label}] {done}/{total} scenes processed", flush=True)

    def _collapse(stack: np.ndarray) -> np.ndarray:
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

    return _collapse(stack_45), _collapse(stack_457)


def _aggregate_dnbr_to_grid(dnbr: np.ndarray, px_area_km2: float, prefix: str) -> dict[str, np.ndarray]:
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

    return {
        f"{prefix}_s2_valid": s2_valid.astype(np.uint8),
        f"{prefix}_valid_frac": valid_frac.astype(np.float32),
        f"{prefix}_dnbr_p95": dnbr_p95,
        f"{prefix}_dnbr_max": dnbr_max,
        f"{prefix}_s2_burned_015": (s2_valid & (area_015 >= 0.25)).astype(np.uint8),
        f"{prefix}_s2_burned_020": (s2_valid & (area_020 >= 0.25)).astype(np.uint8),
        f"{prefix}_area_015_km2": area_015,
        f"{prefix}_area_020_km2": area_020,
    }


def _compute_episode_s2_dual_labels(
    catalog: Any,
    reg: dict[str, Any],
    ym: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    from rasterio.transform import from_bounds

    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    bbox = [lon_min, lat_min, lon_max, lat_max]
    m_start, m_end = _month_bounds(ym)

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
    pre_45, pre_457 = _build_nbr_median_mosaic_dual(pre_items, dst_transform, (RAST_N, RAST_N), label=f"{reg['slug']} {ym} pre")
    post_45, post_457 = _build_nbr_median_mosaic_dual(post_items, dst_transform, (RAST_N, RAST_N), label=f"{reg['slug']} {ym} post")

    dlat_km = 111.32 * (lat_max - lat_min) / GRID_N
    dlon_km = 111.32 * np.cos(np.radians(0.5 * (lat_min + lat_max))) * (lon_max - lon_min) / GRID_N
    px_area_km2 = float((dlat_km * dlon_km) / float(SUB_PER_CELL * SUB_PER_CELL))

    out: dict[str, np.ndarray] = {}
    out.update(_aggregate_dnbr_to_grid(pre_45 - post_45, px_area_km2, "scl45"))
    out.update(_aggregate_dnbr_to_grid(pre_457 - post_457, px_area_km2, "scl457"))
    meta = {
        "episode_ym": ym,
        "pre_scenes": len(pre_items),
        "post_scenes": len(post_items),
        "n_valid_scl45": int(out["scl45_s2_valid"].sum()),
        "n_valid_scl457": int(out["scl457_s2_valid"].sum()),
        "mean_valid_frac_scl45": float(out["scl45_valid_frac"].mean()),
        "mean_valid_frac_scl457": float(out["scl457_valid_frac"].mean()),
        "px_area_km2": px_area_km2,
    }
    return out, meta


def _f1_bin(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, float, float, float]:
    ov = int(((y_true == 1) & (y_pred == 1)).sum())
    prec = ov / max(1, int(y_pred.sum()))
    rec = ov / max(1, int(y_true.sum()))
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return ov, prec, rec, f1


def _agreement_row_dual(
    biome: str,
    slug: str,
    episode: str,
    scl_mode: str,
    viirs_detections: int,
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
    b35 = (p95 >= 0.35).astype(int)
    b40 = (p95 >= 0.40).astype(int)

    ov15, prec15, rec15, f1_15 = _f1_bin(m, b15)
    ov20, _, _, f1_20 = _f1_bin(m, b20)
    _, _, _, f1_35 = _f1_bin(m, b35)
    _, _, _, f1_40 = _f1_bin(m, b40)

    has_both = (m.sum() > 0) and ((1 - m).sum() > 0)
    auc = float(roc_auc_score(m, p95)) if has_both else np.nan
    med_b = float(np.median(p95[m == 1])) if m.sum() > 0 else np.nan
    med_u = float(np.median(p95[m == 0])) if (1 - m).sum() > 0 else np.nan
    mw_p = float(mannwhitneyu(p95[m == 1], p95[m == 0], alternative="greater").pvalue) if has_both else np.nan

    return {
        "biome": biome,
        "slug": slug,
        "episode": episode,
        "scl_mode": scl_mode,
        "selection_basis": SELECTION_BASIS,
        "viirs_detections": int(viirs_detections),
        "n_valid_cells": int(v.sum()),
        "mcd_burned_cells": int(m.sum()),
        "s2_burned_015": int(b15.sum()),
        "s2_burned_020": int(b20.sum()),
        "s2_burned_p95_035": int(b35.sum()),
        "s2_burned_p95_040": int(b40.sum()),
        "overlap_015": ov15,
        "precision_015": prec15,
        "recall_015": rec15,
        "f1_015": f1_15,
        "overlap_020": ov20,
        "f1_020": f1_20,
        "f1_035": f1_35,
        "f1_040": f1_40,
        "roc_auc_dnbr_p95_vs_mcd": auc,
        "median_dnbr_p95_burned": med_b,
        "median_dnbr_p95_unburned": med_u,
        "mannwhitney_p": mw_p,
    }


def _rank_months_by_viirs(v_df: pd.DataFrame, start_ym: str = "2022-01", end_ym: str = "2024-12") -> pd.Series:
    dt = pd.to_datetime(v_df["acq_date"], errors="coerce")
    ym = dt.dt.strftime("%Y-%m")
    in_wf = (ym >= start_ym) & (ym <= end_ym)
    return ym[in_wf].value_counts().sort_values(ascending=False)


def _train_or_load_viirs_only_wf_preds(
    cfg: dict[str, Any],
    rkey: str,
    slug: str,
    base: Any,
    device: torch.device,
    tables_dir: Path,
    raw_dir: Path,
    v_df: pd.DataFrame | None = None,
) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex]:
    """Train strictly VIIRS-only (zero-MODIS) 5-seed WF 2022-2024 models (cached to disk)."""
    pred_cache_dir = raw_dir / "b5_preds_cache"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pred_cache_dir / f"b5_viirs_wf_{slug}.npz"
    model_names = [
        "lightgbm_dayt", "lightgbm_hist",
        "xgboost_dayt", "xgboost_hist",
        "cnn_3x3_dayt", "cnn_3x3_hist",
        "gatv2_full_dayt", "gatv2_full_hist",
    ]
    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        if all(m in z.files for m in model_names) and "d_pool_ns" in z.files:
            print(f"  [B5 VIIRS-only {slug}] Loaded cached predictions from {cache_path.name}", flush=True)
            return {m: z[m].astype(np.float32) for m in model_names}, pd.DatetimeIndex(z["d_pool_ns"])

    seeds_5 = [int(s) for s in cfg["evaluation"]["seeds"]]
    years = [2022, 2023, 2024]
    ev_cfg = cfg["evaluation"]
    base_gnn_hp = dict(cfg["hyperparameters"]["gnn"])
    bs_cuda = 64 if device.type == "cuda" else 8
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])

    empty_m = pd.DataFrame(columns=["acq_date", "acq_time", "latitude", "longitude", "frp", "confidence"])
    if v_df is None:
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

    np.savez_compressed(cache_path, d_pool_ns=d_pool.asi8, **ens_preds)
    return ens_preds, d_pool


def evaluate_dual_scl_tables(
    rkey: str,
    slug: str,
    selected_eps: list[tuple[str, dict[str, np.ndarray], np.ndarray, int]],
    ens_preds: dict[str, np.ndarray],
    d_pool: pd.DatetimeIndex,
    n_boot: int = 10000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame], list[pd.DataFrame]]:
    """Compute agreement, baseline-015/020, and refined-035/040 tables with 5x5 spatial-block bootstrap."""
    agr_rows: list[dict[str, Any]] = []
    mod_base_rows: list[dict[str, Any]] = []
    mod_ref_rows: list[dict[str, Any]] = []
    boot_base_dfs: list[pd.DataFrame] = []
    boot_ref_dfs: list[pd.DataFrame] = []

    for scl_mode in SCL_MODES:
        # Per-episode agreement rows + detect clean single R4 episodes (AUC >= 0.65 under scl45)
        for ym, s2_d, mcd_ep, v_cnt in selected_eps:
            r_ep = _agreement_row_dual(
                rkey, slug, ym, scl_mode, v_cnt,
                s2_d[f"{scl_mode}_s2_valid"], mcd_ep,
                s2_d[f"{scl_mode}_s2_burned_015"], s2_d[f"{scl_mode}_s2_burned_020"],
                s2_d[f"{scl_mode}_dnbr_p95"],
            )
            agr_rows.append(r_ep)
            print(
                f"  [B5 {slug} | {scl_mode} | {ym}] viirs={v_cnt:,} valid={r_ep['n_valid_cells']} mcd={r_ep['mcd_burned_cells']} "
                f"p95>=0.35:{r_ep['s2_burned_p95_035']} F1_35={r_ep['f1_035']:.3f} AUC={r_ep['roc_auc_dnbr_p95_vs_mcd']:.3f} p={r_ep['mannwhitney_p']:.2e}",
                flush=True,
            )

        pool_v = np.concatenate([e[1][f"{scl_mode}_s2_valid"] for e in selected_eps])
        pool_mcd = np.concatenate([e[2] for e in selected_eps])
        pool_015 = np.concatenate([e[1][f"{scl_mode}_s2_burned_015"] for e in selected_eps])
        pool_020 = np.concatenate([e[1][f"{scl_mode}_s2_burned_020"] for e in selected_eps])
        pool_p95 = np.concatenate([e[1][f"{scl_mode}_dnbr_p95"] for e in selected_eps])
        tot_viirs = int(sum(e[3] for e in selected_eps))
        r_pool = _agreement_row_dual(rkey, slug, "POOLED_3EP", scl_mode, tot_viirs, pool_v, pool_mcd, pool_015, pool_020, pool_p95)
        agr_rows.append(r_pool)
        print(
            f"  [B5 {slug} | {scl_mode} | POOLED_3EP] valid={r_pool['n_valid_cells']} mcd={r_pool['mcd_burned_cells']} "
            f"p95>=0.35:{r_pool['s2_burned_p95_035']} F1_35={r_pool['f1_035']:.3f} AUC={r_pool['roc_auc_dnbr_p95_vs_mcd']:.3f} "
            f"med_b={r_pool['median_dnbr_p95_burned']:.3f} med_u={r_pool['median_dnbr_p95_unburned']:.3f} p={r_pool['mannwhitney_p']:.2e}",
            flush=True,
        )

        # Build subsets: POOLED_3EP + individual episodes for R4 (so clean winter episode is always evaluated)
        subsets: list[tuple[str, list[tuple[str, dict[str, np.ndarray], np.ndarray, int]]]] = [("POOLED_3EP", selected_eps)]
        if slug == "delta_parana":
            for ep in selected_eps:
                subsets.append((f"EP_{ep[0].replace('-', '_')}", [ep]))

        for sub_name, eps_sub in subsets:
            pv = np.concatenate([e[1][f"{scl_mode}_s2_valid"] for e in eps_sub]).astype(bool)
            pblk = np.tile(BLOCK_IDS_625, len(eps_sub))[pv]
            pmcd = np.concatenate([e[2] for e in eps_sub])[pv].astype(np.uint8)
            p015 = np.concatenate([e[1][f"{scl_mode}_s2_burned_015"] for e in eps_sub])[pv].astype(np.uint8)
            p020 = np.concatenate([e[1][f"{scl_mode}_s2_burned_020"] for e in eps_sub])[pv].astype(np.uint8)
            pp95 = np.concatenate([e[1][f"{scl_mode}_dnbr_p95"] for e in eps_sub])[pv].astype(np.float64)

            ep_p: dict[str, np.ndarray] = {}
            for mname, parr in ens_preds.items():
                plist = []
                for ym, _, _, _ in eps_sub:
                    ms, me = _month_bounds(ym)
                    em = (d_pool >= ms) & (d_pool <= me)
                    pc = np.clip(parr[em].astype(np.float64), 0.0, 1.0)
                    plist.append((1.0 - np.prod(1.0 - pc, axis=0)).astype(np.float32))
                ep_p[mname] = np.concatenate(plist)[pv]

            if sub_name == "POOLED_3EP":
                for mname, pvec in ep_p.items():
                    mod_base_rows.append({
                        "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                        "selection_basis": SELECTION_BASIS,
                        "n_valid_ep_cells": int(pv.sum()),
                        "s2_pos_015": int(p015.sum()), "s2_pos_020": int(p020.sum()), "mcd_pos": int(pmcd.sum()),
                        "model": mname,
                        "ap_s2_015": float(average_precision_score(p015, pvec)) if p015.sum() > 0 else np.nan,
                        "roc_s2_015": float(roc_auc_score(p015, pvec)) if (0 < p015.sum() < len(p015)) else np.nan,
                        "ap_s2_020": float(average_precision_score(p020, pvec)) if p020.sum() > 0 else np.nan,
                        "roc_s2_020": float(roc_auc_score(p020, pvec)) if (0 < p020.sum() < len(p020)) else np.nan,
                        "ap_mcd": float(average_precision_score(pmcd, pvec)) if pmcd.sum() > 0 else np.nan,
                    })
                if 0 < p015.sum() < len(p015):
                    bl = []
                    for ma, mb in CONTRASTS_8:
                        bt = paired_spatial_block_bootstrap(p015, ep_p[ma], ep_p[mb], pblk, n_boot=n_boot, seed=42)
                        bl.append({
                            "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                            "selection_basis": SELECTION_BASIS,
                            "bootstrap_unit": "spatial_block_5x5",
                            "target": "s2_burned_015", "model_a": ma, "model_b": mb, **bt,
                        })
                    dfb = pd.DataFrame(bl)
                    dfb["p_holm_ap"] = holm_bonferroni(dfb["p_ap"].to_numpy())
                    boot_base_dfs.append(dfb)

            t_map = {
                "s2_p95_ge_035": (pp95 >= 0.35).astype(np.uint8),
                "s2_p95_ge_040": (pp95 >= 0.40).astype(np.uint8),
                "mcd_ep": pmcd,
            }
            for mname, pvec in ep_p.items():
                rho, rho_p = spearmanr(pvec, pp95)
                row: dict[str, Any] = {
                    "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                    "selection_basis": SELECTION_BASIS,
                    "subset": sub_name, "n_valid_cells": int(len(pp95)), "model": mname,
                    "spearman_dnbr_p95": float(rho), "spearman_p": float(rho_p),
                }
                for tname, yvec in t_map.items():
                    row[f"pos_{tname}"] = int(yvec.sum())
                    row[f"ap_{tname}"] = float(average_precision_score(yvec, pvec)) if yvec.sum() > 0 else np.nan
                    row[f"roc_{tname}"] = float(roc_auc_score(yvec, pvec)) if (0 < yvec.sum() < len(yvec)) else np.nan
                mod_ref_rows.append(row)

            for tname in ("s2_p95_ge_035", "s2_p95_ge_040"):
                yvec = t_map[tname]
                if yvec.sum() == 0 or yvec.sum() == len(yvec):
                    continue
                bl = []
                for ma, mb in CONTRASTS_8:
                    bt = paired_spatial_block_bootstrap(yvec, ep_p[ma], ep_p[mb], pblk, n_boot=n_boot, seed=42)
                    bl.append({
                        "biome": rkey, "slug": slug, "scl_mode": scl_mode,
                        "selection_basis": SELECTION_BASIS,
                        "bootstrap_unit": "spatial_block_5x5",
                        "subset": sub_name, "target": tname, "model_a": ma, "model_b": mb, **bt,
                    })
                dfb = pd.DataFrame(bl)
                dfb["p_holm_ap"] = holm_bonferroni(dfb["p_ap"].to_numpy())
                boot_ref_dfs.append(dfb)

    return agr_rows, mod_base_rows, mod_ref_rows, boot_base_dfs, boot_ref_dfs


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

    agr_all: list[dict[str, Any]] = []
    mod_base_all: list[dict[str, Any]] = []
    mod_ref_all: list[dict[str, Any]] = []
    boot_base_all: list[pd.DataFrame] = []
    boot_ref_all: list[pd.DataFrame] = []

    for rkey in ("region2_corrientes", "region4_delta_parana"):
        slug = BIOME_SLUGS[rkey]
        reg = cfg[rkey]
        print(f"\n================ AUDIT B5 v1.3.0: Ex-Ante VIIRS + Dual-SCL S2 dNBR ({slug}) ================", flush=True)
        base, _, _ = build_open_region_dataset(cfg, rkey, raw_dir, proc_dir)
        _, v_df = _fetch_firms_range(list(range(2018, 2025)), raw_dir, reg, include_modis=False)
        viirs_monthly = _rank_months_by_viirs(v_df, "2022-01", "2024-12")
        print(f"  [B5 {slug}] Top 10 ex-ante VIIRS months (2022-2024):\n{viirs_monthly.head(10).to_string()}", flush=True)

        wf_mask = (base.target_dates >= pd.Timestamp("2022-01-01")) & (base.target_dates <= pd.Timestamp("2024-12-31"))
        wf_dates = base.target_dates[wf_mask]
        wf_y = base.y[wf_mask]

        selected_eps: list[tuple[str, dict[str, np.ndarray], np.ndarray, int]] = []
        for ym, v_cnt in viirs_monthly.head(10).items():
            if len(selected_eps) >= 3:
                break
            ep_cache = cache_dir / f"s2_dual_{slug}_{ym}.npz"
            if ep_cache.is_file():
                z = np.load(ep_cache, allow_pickle=False)
                s2_d = {k: z[k] for k in z.files}
                n_val_45 = int(s2_d["scl45_s2_valid"].sum())
                n_val_457 = int(s2_d["scl457_s2_valid"].sum())
                print(f"  [B5 {slug} {ym}] Loaded dual-SCL cache (valid45={n_val_45}/625, valid457={n_val_457}/625)", flush=True)
            else:
                res = _compute_episode_s2_dual_labels(catalog, reg, ym)
                if res is None:
                    continue
                s2_d, meta = res
                n_val_45 = meta["n_valid_scl45"]
                n_val_457 = meta["n_valid_scl457"]
                np.savez_compressed(ep_cache, **s2_d)
                print(f"  [B5 {slug} {ym}] Built dual-SCL mosaic (valid45={n_val_45}/625, valid457={n_val_457}/625)", flush=True)

            if n_val_45 < int(0.50 * 625):
                print(f"  [B5 {slug} {ym}] Skipping: only {n_val_45}/625 strict SCL{{4,5}} clear cells (<50%).", flush=True)
                continue

            m_start, m_end = _month_bounds(ym)
            ep_mask = (wf_dates >= m_start) & (wf_dates <= m_end)
            mcd_ep = (wf_y[ep_mask].sum(axis=0) > 0).astype(np.uint8)
            selected_eps.append((ym, s2_d, mcd_ep, int(v_cnt)))

        if len(selected_eps) < 3:
            print(f"  [B5 WARNING] {slug}: found only {len(selected_eps)}/3 ex-ante VIIRS months with >=50% strict SCL{{4,5}} coverage!", flush=True)
        if not selected_eps:
            continue

        ens_preds, d_pool = _train_or_load_viirs_only_wf_preds(cfg, rkey, slug, base, device, tables_dir, raw_dir, v_df=v_df)
        agr_r, mb_r, mr_r, bb_d, br_d = evaluate_dual_scl_tables(rkey, slug, selected_eps, ens_preds, d_pool, n_boot=10000)
        agr_all.extend(agr_r)
        mod_base_all.extend(mb_r)
        mod_ref_all.extend(mr_r)
        boot_base_all.extend(bb_d)
        boot_ref_all.extend(br_d)

        # Incremental checkpoints
        pd.DataFrame(agr_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_agreement.csv", index=False)
        pd.DataFrame(mod_base_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_models.csv", index=False)
        if boot_base_all:
            pd.concat(boot_base_all, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_bootstrap.csv", index=False)
        pd.DataFrame(mod_ref_all).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_models.csv", index=False)
        if boot_ref_all:
            pd.concat(boot_ref_all, ignore_index=True).to_csv(tables_dir / "bulletproof_b5_sentinel2_refined_bootstrap.csv", index=False)

    print(f"\nAUDIT_B5_V13_COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
