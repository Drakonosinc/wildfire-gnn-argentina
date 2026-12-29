"""Credential-free ingestion of Region 2 (Corrientes, Argentina) from open NASA & Planetary Computer APIs."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_gnn.data import (
    WildfireBaseData,
    assign_grid_cell,
    build_firms_features_from_frames,
)


PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _download_with_retry(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
                out.write(resp.read())
            return dest
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2.0 * attempt)
    return dest


def _fetch_firms_country(
    years: list[int], raw_dir: Path, reg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    modis_parts, viirs_parts = [], []
    # Reuse shared national FIRMS cache if present so multi-biome runs download once.
    legacy_dir = raw_dir / "region2_firms"
    firms_dir = legacy_dir if legacy_dir.is_dir() else (raw_dir / "argentina_firms")

    for y in years:
        m_url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{y}/modis_{y}_Argentina.csv"
        v_url = f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_Argentina.csv"
        m_path = _download_with_retry(m_url, firms_dir / f"modis_{y}_Argentina.csv")
        v_path = _download_with_retry(v_url, firms_dir / f"viirs_snpp_{y}_Argentina.csv")

        for p, acc in ((m_path, modis_parts), (v_path, viirs_parts)):
            df = pd.read_csv(p, low_memory=False)
            mask = df["latitude"].between(lat_min, lat_max) & df["longitude"].between(lon_min, lon_max)
            acc.append(df.loc[mask].copy())

    return pd.concat(modis_parts, ignore_index=True), pd.concat(viirs_parts, ignore_index=True)


def _fetch_nasa_power_grid(
    all_dates: pd.DatetimeIndex,
    reg: dict[str, Any],
    cache_path: Path,
    time_standard: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fetch 25 block-center daily meteorology series from NASA POWER."""
    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    n_blocks_axis = 5
    n_blocks = n_blocks_axis * n_blocks_axis
    dlat = (lat_max - lat_min) / grid_n
    dlon = (lon_max - lon_min) / grid_n

    if cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        return npz["met_block"], npz["is_imputed_block"], npz["wind_uv"]

    start_s = all_dates.min().strftime("%Y%m%d")
    end_s = all_dates.max().strftime("%Y%m%d")
    date_strs = [d.strftime("%Y%m%d") for d in all_dates]
    n_days = len(all_dates)
    ts_param = f"&time-standard={time_standard}" if time_standard else ""

    # [T2M, RH2M, PRECTOTCORR, wind_u, wind_v] per block
    met_block = np.zeros((n_days, n_blocks, 5), dtype=np.float32)
    imp_block = np.zeros((n_days, n_blocks), dtype=np.float32)
    wind_uv = np.zeros((n_days, n_blocks, 2), dtype=np.float32)

    for br in range(n_blocks_axis):
        for bc in range(n_blocks_axis):
            bid = br * n_blocks_axis + bc
            c_lat = lat_max - (br * 5 + 2.5) * dlat
            c_lon = lon_min + (bc * 5 + 2.5) * dlon
            url = (
                "https://power.larc.nasa.gov/api/temporal/daily/point?"
                f"parameters=T2M,RH2M,WS10M,WD10M,PRECTOTCORR&community=RE"
                f"&longitude={c_lon:.4f}&latitude={c_lat:.4f}"
                f"&start={start_s}&end={end_s}{ts_param}&format=JSON"
            )
            payload = None
            for attempt in range(1, 4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"NASA POWER failed at block {bid}: {exc}") from exc
                    time.sleep(2.0 * attempt)

            params = payload["properties"]["parameter"]
            df_b = pd.DataFrame(
                {
                    "T2M": [params["T2M"].get(ds, np.nan) for ds in date_strs],
                    "RH2M": [params["RH2M"].get(ds, np.nan) for ds in date_strs],
                    "PRECTOTCORR": [params["PRECTOTCORR"].get(ds, np.nan) for ds in date_strs],
                    "WS10M": [params["WS10M"].get(ds, np.nan) for ds in date_strs],
                    "WD10M": [params["WD10M"].get(ds, np.nan) for ds in date_strs],
                }
            )
            df_b = df_b.mask(df_b < -900.0)
            imputed = df_b.isna().any(axis=1).to_numpy(dtype=np.float32)
            df_b = df_b.ffill().bfill()

            rad = np.radians(df_b["WD10M"].to_numpy(dtype=np.float64))
            spd = df_b["WS10M"].to_numpy(dtype=np.float64)
            wu = (-spd * np.sin(rad)).astype(np.float32)
            wv = (-spd * np.cos(rad)).astype(np.float32)

            met_block[:, bid, 0] = df_b["T2M"].to_numpy(dtype=np.float32)
            met_block[:, bid, 1] = df_b["RH2M"].to_numpy(dtype=np.float32)
            met_block[:, bid, 2] = df_b["PRECTOTCORR"].to_numpy(dtype=np.float32)
            met_block[:, bid, 3] = wu
            met_block[:, bid, 4] = wv
            imp_block[:, bid] = imputed
            wind_uv[:, bid, 0] = wu
            wind_uv[:, bid, 1] = wv
            time.sleep(0.2)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, met_block=met_block, is_imputed_block=imp_block, wind_uv=wind_uv)
    return met_block, imp_block, wind_uv


def _fetch_mcd64a1_events(
    all_dates: pd.DatetimeIndex, reg: dict[str, Any], cache_path: Path
) -> np.ndarray:
    """Fetch daily MODIS MCD64A1 new-burn indicators (D, 625) from Planetary Computer STAC."""
    if cache_path.is_file():
        return np.load(cache_path, allow_pickle=False)["burn_grid"]

    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import from_bounds

    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    n_nodes = grid_n * grid_n

    catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["modis-64A1-061"],
        bbox=[lon_min, lat_min, lon_max, lat_max],
        datetime=f"{all_dates.min().date()}/{all_dates.max().date()}",
    )
    items = list(search.items())
    print(f"  [Region 2 MCD64A1] Found {len(items)} monthly tiles on Planetary Computer.", flush=True)

    burn_grid = np.zeros((len(all_dates), n_nodes), dtype=np.uint8)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    for item in items:
        start_dt = pd.Timestamp(item.properties["start_datetime"]).tz_localize(None).normalize()
        item_year = int(start_dt.year)
        href = item.assets["Burn_Date"].href
        with rasterio.open(href) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, lon_min, lat_min, lon_max, lat_max)
            win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
            try:
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            except WindowError:
                continue
            if win.width <= 0 or win.height <= 0:
                continue
            arr = src.read(1, window=win)
            rr, cc = np.nonzero((arr >= 1) & (arr <= 366))
            if len(rr) == 0:
                continue
            doys = arr[rr, cc].astype(np.int64)
            xs, ys = src.xy(rr + int(win.row_off), cc + int(win.col_off))
            lons, lats = transform(src.crs, "EPSG:4326", xs, ys)
            lons = np.asarray(lons, dtype=np.float64)
            lats = np.asarray(lats, dtype=np.float64)

        in_box = (lats >= lat_min) & (lats <= lat_max) & (lons >= lon_min) & (lons <= lon_max)
        if not np.any(in_box):
            continue
        lons, lats, doys = lons[in_box], lats[in_box], doys[in_box]
        cids = assign_grid_cell(lats, lons, lat_min, lat_max, lon_min, lon_max, grid_n)

        for doy in np.unique(doys):
            if start_dt.month == 1 and doy > 300:
                b_year = item_year - 1
            elif start_dt.month == 12 and doy < 60:
                b_year = item_year + 1
            else:
                b_year = item_year
            b_date = pd.Timestamp(f"{b_year}-01-01") + pd.Timedelta(days=int(doy) - 1)
            d_idx = date_to_idx.get(b_date)
            if d_idx is not None:
                burn_grid[d_idx, np.unique(cids[doys == doy])] = 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, burn_grid=burn_grid)
    return burn_grid


def _fetch_nasadem_terrain(reg: dict[str, Any], cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fetch cell-averaged elevation_m and slope_deg (625,) from Planetary Computer NASADEM."""
    if cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        return npz["elevation_m"], npz["slope_deg"]

    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import WindowError
    from rasterio.windows import from_bounds

    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    n_nodes = grid_n * grid_n

    catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
    items = list(catalog.search(collections=["nasadem"], bbox=[lon_min, lat_min, lon_max, lat_max]).items())
    print(f"  [Region 2 NASADEM] Found {len(items)} DEM tiles.", flush=True)

    elev_sum = np.zeros(n_nodes, dtype=np.float64)
    slope_sum = np.zeros(n_nodes, dtype=np.float64)
    counts = np.zeros(n_nodes, dtype=np.int64)

    for item in items:
        href = item.assets["elevation"].href
        with rasterio.open(href) as src:
            win = from_bounds(lon_min, lat_min, lon_max, lat_max, src.transform)
            try:
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            except WindowError:
                continue
            if win.width <= 1 or win.height <= 1:
                continue
            out_h = max(50, min(500, int(win.height // 8)))
            out_w = max(50, min(500, int(win.width // 8)))
            dem = src.read(1, window=win, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(np.float64)
            if src.nodata is not None:
                dem[dem == src.nodata] = np.nan
            dem[dem < -500] = np.nan

            w_bounds = src.window_bounds(win)
            lons_1d = np.linspace(w_bounds[0], w_bounds[2], out_w, endpoint=False) + (w_bounds[2] - w_bounds[0]) / (2 * out_w)
            lats_1d = np.linspace(w_bounds[3], w_bounds[1], out_h, endpoint=False) - (w_bounds[3] - w_bounds[1]) / (2 * out_h)
            lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)

            dlat_m = 111_320.0 * abs(w_bounds[3] - w_bounds[1]) / out_h
            dlon_m = 111_320.0 * np.cos(np.radians(0.5 * (lat_min + lat_max))) * abs(w_bounds[2] - w_bounds[0]) / out_w
            gy, gx = np.gradient(dem, dlat_m, dlon_m)
            slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

            valid = np.isfinite(dem) & np.isfinite(slope_deg)
            if not np.any(valid):
                continue
            cids = assign_grid_cell(lat_g[valid], lon_g[valid], lat_min, lat_max, lon_min, lon_max, grid_n)
            np.add.at(elev_sum, cids, dem[valid])
            np.add.at(slope_sum, cids, slope_deg[valid])
            np.add.at(counts, cids, 1)

    elev = np.where(counts > 0, elev_sum / np.maximum(counts, 1), np.nan)
    slope = np.where(counts > 0, slope_sum / np.maximum(counts, 1), np.nan)
    elev = np.nan_to_num(elev, nan=float(np.nanmedian(elev))).astype(np.float32)
    slope = np.nan_to_num(slope, nan=float(np.nanmedian(slope))).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, elevation_m=elev, slope_deg=slope)
    return elev, slope


def _build_static_graph(reg: dict[str, Any], elevation: np.ndarray) -> dict[str, np.ndarray]:
    """Construct 8-neighbor directed graph with Haversine distance, delta_elev, and unit vectors."""
    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    dlat = (lat_max - lat_min) / grid_n
    dlon = (lon_max - lon_min) / grid_n

    lat_centers = np.zeros(grid_n * grid_n, dtype=np.float64)
    lon_centers = np.zeros(grid_n * grid_n, dtype=np.float64)
    block_ids = np.zeros(grid_n * grid_n, dtype=np.int64)
    for r in range(grid_n):
        for c in range(grid_n):
            cid = r * grid_n + c
            lat_centers[cid] = lat_max - (r + 0.5) * dlat
            lon_centers[cid] = lon_min + (c + 0.5) * dlon
            block_ids[cid] = (r // 5) * 5 + (c // 5)

    src_list, dst_list = [], []
    for r in range(grid_n):
        for c in range(grid_n):
            u = r * grid_n + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_n and 0 <= nc < grid_n:
                        src_list.append(u)
                        dst_list.append(nr * grid_n + nc)

    src_np = np.asarray(src_list, dtype=np.int64)
    dst_np = np.asarray(dst_list, dtype=np.int64)

    r_earth = 6371.0088
    lat1 = np.radians(lat_centers[src_np])
    lat2 = np.radians(lat_centers[dst_np])
    dlat_r = lat2 - lat1
    dlon_r = np.radians(lon_centers[dst_np] - lon_centers[src_np])
    a = np.clip(np.sin(dlat_r / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon_r / 2.0) ** 2, 0.0, 1.0)
    dist_km = (2.0 * r_earth * np.arcsin(np.sqrt(a))).astype(np.float32)
    delta_elev = (elevation[dst_np] - elevation[src_np]).astype(np.float32)
    edge_static = np.column_stack([dist_km, delta_elev]).astype(np.float32)

    east_km = (np.cos(0.5 * (lat1 + lat2)) * dlon_r * r_earth).astype(np.float64)
    north_km = (dlat_r * r_earth).astype(np.float64)
    norm = np.maximum(np.hypot(east_km, north_km), 1e-8)
    dir_east = (east_km / norm).astype(np.float32)
    dir_north = (north_km / norm).astype(np.float32)

    return {
        "edge_index": np.stack([src_np, dst_np], axis=0),
        "edge_static": edge_static,
        "edge_src_point": block_ids[src_np],
        "dir_east": dir_east,
        "dir_north": dir_north,
        "cell_block_ids": block_ids,
    }


def build_open_region_dataset(
    cfg: dict[str, Any],
    region_key: str,
    raw_dir: str | Path,
    proc_dir: str | Path,
) -> tuple[WildfireBaseData, np.ndarray, dict[str, Any]]:
    """Build or load aligned base & FIRMS tensors for any open-endpoint Argentine region in config."""
    raw_p = Path(raw_dir)
    proc_p = Path(proc_dir)
    proc_p.mkdir(parents=True, exist_ok=True)
    reg = cfg[region_key]
    slug = str(reg.get("slug", region_key))
    cache_subdir = "region2_cache" if slug == "corrientes" else f"{slug}_cache"
    bundle_path = proc_p / f"{slug}_bundle.npz"
    manifest_path = proc_p / f"{slug}_dataset_manifest.json"

    if bundle_path.is_file() and manifest_path.is_file():
        z = np.load(bundle_path, allow_pickle=False)
        input_dates = pd.DatetimeIndex(pd.to_datetime(z["input_dates_ns"], unit="ns")).normalize()
        target_dates = input_dates + pd.Timedelta(days=1)
        base = WildfireBaseData(
            X_base=z["X_base"].astype(np.float32),
            y=z["y"].astype(np.uint8),
            wind_uv=z["wind_uv"].astype(np.float32),
            input_dates=input_dates,
            target_dates=target_dates,
            edge_index=z["edge_index"].astype(np.int64),
            edge_static=z["edge_static"].astype(np.float32),
            edge_src_point=z["edge_src_point"].astype(np.int64),
            dir_east=z["dir_east"].astype(np.float32),
            dir_north=z["dir_north"].astype(np.float32),
            base_feature_names=list(cfg["features"]["base_25"]),
            raw_metadata={"region": reg["name"], "slug": slug},
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return base, z["X_firms"].astype(np.float32), manifest

    start_y, end_y = int(reg["start_year"]), int(reg["end_year"])
    years = list(range(start_y, end_y + 1))
    all_dates = pd.date_range(f"{start_y}-01-01", f"{end_y}-12-31", freq="D")

    print(f"\n=== Building {reg['name']} ({slug}) Dataset ===", flush=True)
    modis_df, viirs_df = _fetch_firms_country(years, raw_p, reg)
    met_block, imp_block, wind_uv_all = _fetch_nasa_power_grid(
        all_dates, reg, raw_p / cache_subdir / f"power_{slug}.npz"
    )
    burn_grid = _fetch_mcd64a1_events(all_dates, reg, raw_p / cache_subdir / f"mcd64a1_{slug}.npz")
    elev, slope = _fetch_nasadem_terrain(reg, raw_p / cache_subdir / f"nasadem_{slug}.npz")
    graph = _build_static_graph(reg, elev)

    # Valid input days start at index 7 (for 7-day weather lags) and end at len-2 (for t+1 target)
    valid_idx = np.arange(7, len(all_dates) - 1, dtype=np.int64)
    input_dates = all_dates[valid_idx]
    target_dates = input_dates + pd.Timedelta(days=1)
    n_days = len(input_dates)
    n_nodes = int(reg["n_nodes"])
    cell_blocks = graph["cell_block_ids"]

    X_base = np.zeros((n_days, n_nodes, 25), dtype=np.float32)
    # 0..4: lag0, 5..9: lag1, 10..14: lag3, 15..19: lag7
    for lag_k, offset in enumerate((0, 1, 3, 7)):
        b_vals = met_block[valid_idx - offset]  # (D, 25, 5)
        X_base[:, :, lag_k * 5 : (lag_k + 1) * 5] = b_vals[:, cell_blocks, :]

    X_base[:, :, 20] = elev[None, :]
    X_base[:, :, 21] = slope[None, :]
    X_base[:, :, 22] = imp_block[valid_idx][:, cell_blocks]

    doy = input_dates.dayofyear.to_numpy(dtype=np.float64)
    yr_len = np.where(input_dates.is_leap_year, 366.0, 365.0)
    angle = 2.0 * np.pi * doy / yr_len
    X_base[:, :, 23] = np.sin(angle).astype(np.float32)[:, None]
    X_base[:, :, 24] = np.cos(angle).astype(np.float32)[:, None]

    y = burn_grid[valid_idx + 1].astype(np.uint8)
    wind_uv = wind_uv_all[valid_idx].astype(np.float32)

    X_firms, firms_stats = build_firms_features_from_frames(
        modis_df, viirs_df, input_dates, cfg, region_cfg=reg
    )

    np.savez_compressed(
        bundle_path,
        X_base=X_base,
        X_firms=X_firms,
        y=y,
        wind_uv=wind_uv,
        input_dates_ns=input_dates.asi8,
        edge_index=graph["edge_index"],
        edge_static=graph["edge_static"],
        edge_src_point=graph["edge_src_point"],
        dir_east=graph["dir_east"],
        dir_north=graph["dir_north"],
    )

    manifest = {
        "region_key": region_key,
        "slug": slug,
        "region_name": reg["name"],
        "bbox": [float(reg["lon_min"]), float(reg["lat_min"]), float(reg["lon_max"]), float(reg["lat_max"])],
        "n_days": int(n_days),
        "n_nodes": int(n_nodes),
        "n_edges": int(graph["edge_index"].shape[1]),
        "input_date_min": str(input_dates.min().date()),
        "input_date_max": str(input_dates.max().date()),
        "target_date_min": str(target_dates.min().date()),
        "target_date_max": str(target_dates.max().date()),
        "total_positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "firms_stats": firms_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [{slug} Manifest]:\n" + json.dumps(manifest, indent=2), flush=True)

    base = WildfireBaseData(
        X_base=X_base,
        y=y,
        wind_uv=wind_uv,
        input_dates=input_dates,
        target_dates=target_dates,
        edge_index=graph["edge_index"],
        edge_static=graph["edge_static"],
        edge_src_point=graph["edge_src_point"],
        dir_east=graph["dir_east"],
        dir_north=graph["dir_north"],
        base_feature_names=list(cfg["features"]["base_25"]),
        raw_metadata={"region": reg["name"], "slug": slug},
    )
    return base, X_firms, manifest


def build_corrientes_dataset(
    cfg: dict[str, Any], raw_dir: str | Path, proc_dir: str | Path
) -> tuple[WildfireBaseData, np.ndarray, dict[str, Any]]:
    """Backward-compatible wrapper for Region 2 (Corrientes)."""
    return build_open_region_dataset(cfg, "region2_corrientes", raw_dir, proc_dir)


def filter_mcd64a1_qa_uncertainty(
    burn_grid: np.ndarray,
    min_unc_grid: np.ndarray,
    qa_valid_grid: np.ndarray,
    max_uncertainty_days: int = 3,
) -> tuple[np.ndarray, dict[str, int]]:
    """Filter burned cell-days by MCD64A1 QA bits (0x03) and minimum Burn_Date_Uncertainty.

    Per MODIS MCD64A1 Collection 6.1 User Guide:
      - QA bit 0 (0x01): 1 = valid land pixel
      - QA bit 1 (0x02): 1 = valid data (sufficient observations)
    Note: ``fetch_mcd64a1_qa_uncertainty`` computes ``min_unc_grid`` strictly over
    QA-valid pixels (joint pixel-level aggregation) so invalid low-uncertainty pixels
    can never pair with valid high-uncertainty pixels in the same cell.
    """
    b = burn_grid.astype(bool)
    q = qa_valid_grid.astype(bool)
    u = min_unc_grid.astype(np.int16)
    filtered = (b & q & (u <= int(max_uncertainty_days))).astype(np.uint8)
    stats = {
        "total_burned_cell_days": int(b.sum()),
        "qa_valid_burned": int((b & q).sum()),
        "qa_invalid_burned": int((b & ~q).sum()),
        "unc_le_1d": int((b & q & (u <= 1)).sum()),
        "unc_le_2d": int((b & q & (u <= 2)).sum()),
        "unc_le_3d": int((b & q & (u <= 3)).sum()),
        "unc_le_5d": int((b & q & (u <= 5)).sum()),
        "unc_gt_5d": int((b & q & (u > 5)).sum()),
        "filtered_positives": int(filtered.sum()),
    }
    return filtered, stats


def mcd64a1_qa_valid_mask(qa_arr: np.ndarray) -> np.ndarray:
    """Return boolean mask where MCD64A1 QA bit 0 (land) and bit 1 (valid data) are both set."""
    return (np.asarray(qa_arr, dtype=np.uint8) & 0x03) == 0x03


def aggregate_mcd64a1_pixels_for_day(
    cids: np.ndarray,
    unc_vals: np.ndarray,
    qa_vals: np.ndarray,
    burn_row: np.ndarray,
    min_unc_row: np.ndarray,
    qa_valid_row: np.ndarray,
) -> dict[str, int]:
    """Jointly aggregate burned MCD64A1 pixels for one day onto grid rows.

    Applies ``(QA & 0x03) == 0x03`` at the 500 m pixel level BEFORE computing the
    cell-level minimum ``Burn_Date_Uncertainty`` so an invalid low-uncertainty pixel
    cannot satisfy the threshold on behalf of a valid high-uncertainty pixel.
    Also returns pixel-level QA bit 0--3 diagnostic counts.
    """
    c_arr = np.asarray(cids, dtype=np.int64)
    u_arr = np.asarray(unc_vals, dtype=np.uint8)
    q_arr = np.asarray(qa_vals, dtype=np.uint8)
    if c_arr.size == 0:
        return {
            "total_burned_pixels": 0,
            "qa_valid_pixels": 0,
            "qa_invalid_pixels": 0,
            "qa_bit2_shortened_period_pixels": 0,
            "qa_bit3_relabelled_pixels": 0,
        }

    burn_row[np.unique(c_arr)] = 1
    q_ok = mcd64a1_qa_valid_mask(q_arr)
    if np.any(q_ok):
        c_ok = c_arr[q_ok]
        u_ok = u_arr[q_ok]
        qa_valid_row[np.unique(c_ok)] = 1
        np.minimum.at(min_unc_row, c_ok, u_ok)

    n_total = int(c_arr.size)
    n_valid = int(q_ok.sum())
    return {
        "total_burned_pixels": n_total,
        "qa_valid_pixels": n_valid,
        "qa_invalid_pixels": n_total - n_valid,
        "qa_bit2_shortened_period_pixels": int(((q_arr & 0x04) != 0).sum()),
        "qa_bit3_relabelled_pixels": int(((q_arr & 0x08) != 0).sum()),
    }


def fetch_mcd64a1_qa_uncertainty(
    all_dates: pd.DatetimeIndex,
    reg: dict[str, Any],
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Fetch MCD64A1 Burn_Date, Burn_Date_Uncertainty, and QA layers on the (D, 625) grid.

    Applies joint pixel-level QA+uncertainty aggregation (``schema_version == 2``):
      - ``min_unc_grid[d, c]``: minimum ``Burn_Date_Uncertainty`` strictly across
        burned pixels passing ``(QA & 0x03) == 0x03`` (255 if none pass)
      - ``qa_valid_grid[d, c]``: 1 if at least one burned pixel passes ``(QA & 0x03) == 0x03``
      - Also tracks pixel-level QA bits 0--3 (valid/invalid, bit 2 shortened period,
        bit 3 contextual relabelling). Older caches without ``schema_version == 2``
        are rebuilt automatically.
    """
    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        schema_ver = int(z["schema_version"]) if "schema_version" in z.files else 1
        if schema_ver == 2 and "pixel_stats_json" in z.files:
            burn_grid = z["burn_grid"].astype(np.uint8)
            min_unc = z["min_unc_grid"].astype(np.uint8)
            qa_valid = z["qa_valid_grid"].astype(np.uint8)
            pixel_stats = json.loads(str(z["pixel_stats_json"].item()))
            _, stats = filter_mcd64a1_qa_uncertainty(burn_grid, min_unc, qa_valid, max_uncertainty_days=3)
            stats.update(pixel_stats)
            return burn_grid, min_unc, qa_valid, stats
        print(f"  [MCD64A1 QA] Rebuilding legacy cache (schema_version={schema_ver}): {cache_path}", flush=True)

    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import from_bounds

    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    n_nodes = grid_n * grid_n

    catalog = pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["modis-64A1-061"],
        bbox=[lon_min, lat_min, lon_max, lat_max],
        datetime=f"{all_dates.min().date()}/{all_dates.max().date()}",
    )
    items = list(search.items())
    print(f"  [MCD64A1 QA v2] Found {len(items)} monthly tiles for {reg.get('slug', '')}.", flush=True)

    burn_grid = np.zeros((len(all_dates), n_nodes), dtype=np.uint8)
    min_unc = np.full((len(all_dates), n_nodes), 255, dtype=np.uint8)
    qa_valid = np.zeros((len(all_dates), n_nodes), dtype=np.uint8)
    pixel_stats = {
        "total_burned_pixels": 0,
        "qa_valid_pixels": 0,
        "qa_invalid_pixels": 0,
        "qa_bit2_shortened_period_pixels": 0,
        "qa_bit3_relabelled_pixels": 0,
    }
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    for item in items:
        start_dt = pd.Timestamp(item.properties["start_datetime"]).tz_localize(None).normalize()
        item_year = int(start_dt.year)
        href_bd = item.assets["Burn_Date"].href
        href_unc = item.assets["Burn_Date_Uncertainty"].href
        href_qa = item.assets["QA"].href
        with rasterio.open(href_bd) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, lon_min, lat_min, lon_max, lat_max)
            win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
            try:
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            except WindowError:
                continue
            if win.width <= 0 or win.height <= 0:
                continue
            arr = src.read(1, window=win)
            rr, cc = np.nonzero((arr >= 1) & (arr <= 366))
            if len(rr) == 0:
                continue
            doys = arr[rr, cc].astype(np.int64)
            xs, ys = src.xy(rr + int(win.row_off), cc + int(win.col_off))
            lons, lats = transform(src.crs, "EPSG:4326", xs, ys)
            lons = np.asarray(lons, dtype=np.float64)
            lats = np.asarray(lats, dtype=np.float64)
        with rasterio.open(href_unc) as src_u:
            unc_vals = src_u.read(1, window=win)[rr, cc].astype(np.uint8)
        with rasterio.open(href_qa) as src_q:
            qa_vals = src_q.read(1, window=win)[rr, cc].astype(np.uint8)

        in_box = (lats >= lat_min) & (lats <= lat_max) & (lons >= lon_min) & (lons <= lon_max)
        if not np.any(in_box):
            continue
        doys = doys[in_box]
        cids = assign_grid_cell(lats[in_box], lons[in_box], lat_min, lat_max, lon_min, lon_max, grid_n)
        unc_vals = unc_vals[in_box]
        qa_sub_all = qa_vals[in_box]

        for doy in np.unique(doys):
            if start_dt.month == 1 and doy > 300:
                b_year = item_year - 1
            elif start_dt.month == 12 and doy < 60:
                b_year = item_year + 1
            else:
                b_year = item_year
            b_date = pd.Timestamp(f"{b_year}-01-01") + pd.Timedelta(days=int(doy) - 1)
            d_idx = date_to_idx.get(b_date)
            if d_idx is None:
                continue
            dm = doys == doy
            day_px = aggregate_mcd64a1_pixels_for_day(
                cids[dm],
                unc_vals[dm],
                qa_sub_all[dm],
                burn_grid[d_idx],
                min_unc[d_idx],
                qa_valid[d_idx],
            )
            for k, v in day_px.items():
                pixel_stats[k] += v

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        schema_version=np.int32(2),
        pixel_stats_json=np.array(json.dumps(pixel_stats)),
        burn_grid=burn_grid,
        min_unc_grid=min_unc,
        qa_valid_grid=qa_valid,
    )
    _, stats = filter_mcd64a1_qa_uncertainty(burn_grid, min_unc, qa_valid, max_uncertainty_days=3)
    stats.update(pixel_stats)
    return burn_grid, min_unc, qa_valid, stats


def build_open_region_dataset_extended(
    cfg: dict[str, Any],
    region_key: str,
    raw_dir: str | Path,
    proc_dir: str | Path,
    end_year: int = 2025,
    time_standard: str | None = None,
    viirs_only: bool = False,
) -> tuple[WildfireBaseData, np.ndarray, dict[str, Any]]:
    """Build or load extended open-endpoint dataset (e.g. through 2025, UTC POWER, or VIIRS-only)."""
    raw_p = Path(raw_dir)
    proc_p = Path(proc_dir)
    proc_p.mkdir(parents=True, exist_ok=True)
    reg = cfg[region_key]
    slug = str(reg.get("slug", region_key))
    ts_tag = f"_{time_standard.lower()}" if time_standard else ""
    v_tag = "_viirsonly" if viirs_only else ""
    bundle_tag = f"{slug}_{end_year}{ts_tag}{v_tag}"
    cache_subdir = f"{slug}_ext_cache"
    bundle_path = proc_p / f"{bundle_tag}_bundle.npz"
    manifest_path = proc_p / f"{bundle_tag}_manifest.json"

    if bundle_path.is_file() and manifest_path.is_file():
        z = np.load(bundle_path, allow_pickle=False)
        input_dates = pd.DatetimeIndex(pd.to_datetime(z["input_dates_ns"], unit="ns")).normalize()
        target_dates = input_dates + pd.Timedelta(days=1)
        base = WildfireBaseData(
            X_base=z["X_base"].astype(np.float32),
            y=z["y"].astype(np.uint8),
            wind_uv=z["wind_uv"].astype(np.float32),
            input_dates=input_dates,
            target_dates=target_dates,
            edge_index=z["edge_index"].astype(np.int64),
            edge_static=z["edge_static"].astype(np.float32),
            edge_src_point=z["edge_src_point"].astype(np.int64),
            dir_east=z["dir_east"].astype(np.float32),
            dir_north=z["dir_north"].astype(np.float32),
            base_feature_names=list(cfg["features"]["base_25"]),
            raw_metadata={"region": reg["name"], "slug": bundle_tag},
        )
        return base, z["X_firms"].astype(np.float32), json.loads(manifest_path.read_text(encoding="utf-8"))

    start_y = int(reg["start_year"])
    years = list(range(start_y, int(end_year) + 1))
    all_dates = pd.date_range(f"{start_y}-01-01", f"{end_year}-12-31", freq="D")

    print(f"\n=== Building Extended {reg['name']} ({bundle_tag}) ===", flush=True)
    modis_df, viirs_df = _fetch_firms_country(years, raw_p, reg)
    if viirs_only:
        modis_df = modis_df.iloc[0:0].copy()

    power_cache = raw_p / cache_subdir / f"power_{slug}_{end_year}{ts_tag}.npz"
    met_block, imp_block, wind_uv_all = _fetch_nasa_power_grid(
        all_dates, reg, power_cache, time_standard=time_standard
    )
    mcd_cache = raw_p / cache_subdir / f"mcd64a1_{slug}_{end_year}.npz"
    burn_grid = _fetch_mcd64a1_events(all_dates, reg, mcd_cache)
    dem_cache = raw_p / ("region2_cache" if slug == "corrientes" else f"{slug}_cache") / f"nasadem_{slug}.npz"
    elev, slope = _fetch_nasadem_terrain(reg, dem_cache)
    graph = _build_static_graph(reg, elev)

    valid_idx = np.arange(7, len(all_dates) - 1, dtype=np.int64)
    input_dates = all_dates[valid_idx]
    target_dates = input_dates + pd.Timedelta(days=1)
    n_days = len(input_dates)
    n_nodes = int(reg["n_nodes"])
    cell_blocks = graph["cell_block_ids"]

    X_base = np.zeros((n_days, n_nodes, 25), dtype=np.float32)
    for lag_k, offset in enumerate((0, 1, 3, 7)):
        b_vals = met_block[valid_idx - offset]
        X_base[:, :, lag_k * 5 : (lag_k + 1) * 5] = b_vals[:, cell_blocks, :]
    X_base[:, :, 20] = elev[None, :]
    X_base[:, :, 21] = slope[None, :]
    X_base[:, :, 22] = imp_block[valid_idx][:, cell_blocks]
    doy = input_dates.dayofyear.to_numpy(dtype=np.float64)
    yr_len = np.where(input_dates.is_leap_year, 366.0, 365.0)
    angle = 2.0 * np.pi * doy / yr_len
    X_base[:, :, 23] = np.sin(angle).astype(np.float32)[:, None]
    X_base[:, :, 24] = np.cos(angle).astype(np.float32)[:, None]

    y = burn_grid[valid_idx + 1].astype(np.uint8)
    wind_uv = wind_uv_all[valid_idx].astype(np.float32)
    X_firms, firms_stats = build_firms_features_from_frames(
        modis_df, viirs_df, input_dates, cfg, region_cfg=reg
    )

    np.savez_compressed(
        bundle_path,
        X_base=X_base,
        X_firms=X_firms,
        y=y,
        wind_uv=wind_uv,
        input_dates_ns=input_dates.asi8,
        edge_index=graph["edge_index"],
        edge_static=graph["edge_static"],
        edge_src_point=graph["edge_src_point"],
        dir_east=graph["dir_east"],
        dir_north=graph["dir_north"],
    )
    manifest = {
        "region_key": region_key,
        "bundle_tag": bundle_tag,
        "end_year": int(end_year),
        "time_standard": time_standard or "LST",
        "viirs_only": bool(viirs_only),
        "n_days": int(n_days),
        "n_nodes": int(n_nodes),
        "total_positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "firms_stats": firms_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    base = WildfireBaseData(
        X_base=X_base,
        y=y,
        wind_uv=wind_uv,
        input_dates=input_dates,
        target_dates=target_dates,
        edge_index=graph["edge_index"],
        edge_static=graph["edge_static"],
        edge_src_point=graph["edge_src_point"],
        dir_east=graph["dir_east"],
        dir_north=graph["dir_north"],
        base_feature_names=list(cfg["features"]["base_25"]),
        raw_metadata={"region": reg["name"], "slug": bundle_tag},
    )
    return base, X_firms, manifest
