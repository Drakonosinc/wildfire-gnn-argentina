"""Data loading, FIRMS grid feature construction, leak-free splits, and scaling."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdown
import numpy as np
import pandas as pd
import yaml


VIIRS_CONFIDENCE_MAP = {
    "l": 30.0,
    "low": 30.0,
    "n": 70.0,
    "nominal": 70.0,
    "h": 95.0,
    "high": 95.0,
}


@dataclass(frozen=True)
class WildfireBaseData:
    """Immutable container for base spatiotemporal tensors and static graph topology."""

    X_base: np.ndarray  # (D, N, 25) float32 ordered by cfg["features"]["base_25"]
    y: np.ndarray  # (D, N) uint8
    wind_uv: np.ndarray  # (D, W, 2) float32
    input_dates: pd.DatetimeIndex
    target_dates: pd.DatetimeIndex
    edge_index: np.ndarray  # (2, E) int64
    edge_static: np.ndarray  # (E, 2) float32
    edge_src_point: np.ndarray  # (E,) int64
    dir_east: np.ndarray  # (E,) float32
    dir_north: np.ndarray  # (E,) float32
    base_feature_names: list[str]
    raw_metadata: dict[str, Any]


@dataclass(frozen=True)
class FoldSplits:
    """Day-index splits for one expanding Walk-Forward fold."""

    year: int
    train_days: np.ndarray
    val_days: np.ndarray
    eval_days: np.ndarray


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_drive_file(file_id: str, dest_path: str | Path, force: bool = False) -> Path:
    """Download a shared Google Drive file via gdown if not already cached locally."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return dest
    url = f"https://drive.google.com/uc?id={file_id}"
    out = gdown.download(url, str(dest), quiet=False, fuzzy=True)
    if out is None or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"Failed to download Google Drive file {file_id} to {dest}")
    return dest


def extract_zip_if_needed(archive_path: str | Path, extract_dir: str | Path) -> Path:
    """Extract a ZIP archive into extract_dir if it is a valid ZIP file."""
    archive = Path(archive_path)
    target = Path(extract_dir)
    target.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target)
    return target


def _find_file(root: Path, filename: str) -> Path:
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def load_gnn_base(gnn_dir: str | Path, cfg: dict[str, Any]) -> WildfireBaseData:
    """Load base tensors, dates, and directed graph topology from extracted gnn_model bundle."""
    root = Path(gnn_dir)
    meta_path = _find_file(root, "metadata.json")
    base_dir = meta_path.parent
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    base_25 = list(cfg["features"]["base_25"])
    raw_cols = list(meta["feature_cols"])
    if set(raw_cols) != set(base_25):
        raise ValueError("metadata.json feature_cols do not match cfg['features']['base_25']")
    col_order = np.asarray([raw_cols.index(c) for c in base_25], dtype=np.int64)

    X_raw = np.load(base_dir / "X_raw.npy", allow_pickle=False).astype(np.float32)
    X_base = np.ascontiguousarray(X_raw[:, :, col_order], dtype=np.float32)
    y = np.load(base_dir / "y.npy", allow_pickle=False).astype(np.uint8)
    wind_uv = np.load(base_dir / "wind_uv.npy", allow_pickle=False).astype(np.float32)

    dates_raw = np.load(base_dir / "dates.npy", allow_pickle=False)
    input_dates = pd.DatetimeIndex(pd.to_datetime(dates_raw, unit="ns")).normalize()
    target_dates = input_dates + pd.Timedelta(days=1)

    if input_dates.has_duplicates or not input_dates.is_monotonic_increasing:
        raise ValueError("Input dates must be strictly increasing without duplicates.")

    src = np.load(base_dir / "edge_index_src.npy", allow_pickle=False).astype(np.int64)
    dst = np.load(base_dir / "edge_index_dst.npy", allow_pickle=False).astype(np.int64)
    edge_index = np.stack([src, dst], axis=0)
    edge_static = np.load(base_dir / "edge_static.npy", allow_pickle=False).astype(np.float32)
    edge_src_point = np.load(base_dir / "edge_src_point.npy", allow_pickle=False).astype(np.int64)
    dir_east = np.load(base_dir / "dir_east.npy", allow_pickle=False).astype(np.float32)
    dir_north = np.load(base_dir / "dir_north.npy", allow_pickle=False).astype(np.float32)

    n_days, n_nodes, n_feats = X_base.shape
    if n_nodes != int(cfg["region"]["n_nodes"]) or n_feats != 25:
        raise ValueError(f"Unexpected X_base shape: {X_base.shape}")
    if y.shape != (n_days, n_nodes):
        raise ValueError(f"Unexpected y shape: {y.shape}")
    if edge_index.shape != (2, int(cfg["region"]["n_edges"])):
        raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")

    return WildfireBaseData(
        X_base=X_base,
        y=y,
        wind_uv=wind_uv,
        input_dates=input_dates,
        target_dates=target_dates,
        edge_index=edge_index,
        edge_static=edge_static,
        edge_src_point=edge_src_point,
        dir_east=dir_east,
        dir_north=dir_north,
        base_feature_names=base_25,
        raw_metadata=meta,
    )


def _read_firms_table(path: str | Path, sensor_label: str) -> pd.DataFrame:
    """Read raw MODIS or VIIRS FIRMS file (CSV, CSV.GZ, Parquet, or ZIP containing CSV)."""
    p = Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p, "r") as zf:
            csv_members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".csv.gz"))]
            if not csv_members:
                raise ValueError(f"No CSV found inside {p}")
            with zf.open(csv_members[0]) as fh:
                df = pd.read_csv(fh, low_memory=False)
    elif p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, low_memory=False)

    df = df.copy()
    df["sensor"] = sensor_label
    return df


def _harmonize_confidence(series: pd.Series, sensor_label: str) -> np.ndarray:
    if sensor_label == "MODIS":
        vals = pd.to_numeric(series, errors="coerce")
    else:
        mapped = series.astype(str).str.strip().str.lower().map(VIIRS_CONFIDENCE_MAP)
        numeric_fallback = pd.to_numeric(series, errors="coerce")
        vals = mapped.fillna(numeric_fallback)
    return vals.fillna(50.0).to_numpy(dtype=np.float64)


def sum_eight_neighbors(grid_3d: np.ndarray) -> np.ndarray:
    """Sum the 8 Moore neighbors (zero-padded at boundaries, excluding self) for shape (D, H, W)."""
    padded = np.pad(grid_3d, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    h, w = grid_3d.shape[1], grid_3d.shape[2]
    acc = np.zeros_like(grid_3d, dtype=np.float64)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            acc += padded[:, 1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
    return acc


def assign_grid_cell(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_n: int,
) -> np.ndarray:
    """Map (lat, lon) coordinates to cell_id using exact notebook indexing."""
    rows = np.floor((lat_max - latitudes) / (lat_max - lat_min) * grid_n).astype(np.int64)
    cols = np.floor((longitudes - lon_min) / (lon_max - lon_min) * grid_n).astype(np.int64)
    rows = np.clip(rows, 0, grid_n - 1)
    cols = np.clip(cols, 0, grid_n - 1)
    return rows * grid_n + cols


def build_firms_features_from_frames(
    modis_df: pd.DataFrame,
    viirs_df: pd.DataFrame,
    input_dates: pd.DatetimeIndex,
    cfg: dict[str, Any],
    region_cfg: dict[str, Any] | None = None,
    max_acq_time_utc: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build exact (D, N, 10) FIRMS feature tensor with optional UTC cutoff filtering."""
    reg = region_cfg if region_cfg is not None else cfg["region"]
    lat_min, lat_max = float(reg["lat_min"]), float(reg["lat_max"])
    lon_min, lon_max = float(reg["lon_min"]), float(reg["lon_max"])
    grid_n = int(reg["grid_n"])
    n_nodes = grid_n * grid_n
    n_days = len(input_dates)

    frames = []
    for df_raw, sensor_label in ((modis_df, "MODIS"), (viirs_df, "VIIRS")):
        df = df_raw.copy()
        df["confidence_numeric"] = _harmonize_confidence(
            df["confidence"] if "confidence" in df.columns else pd.Series(50.0, index=df.index),
            sensor_label,
        )
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce").dt.normalize()
        if "acq_time" in df.columns:
            df["acq_time_num"] = pd.to_numeric(df["acq_time"], errors="coerce")
        else:
            df["acq_time_num"] = np.nan
        for col in ("latitude", "longitude", "frp"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["sensor"] = sensor_label
        frames.append(df[["acq_date", "acq_time_num", "latitude", "longitude", "frp", "confidence_numeric", "sensor"]])

    all_firms = pd.concat(frames, ignore_index=True)
    source_rows = len(all_firms)
    valid_mask = (
        all_firms["acq_date"].notna()
        & all_firms["latitude"].between(lat_min, lat_max, inclusive="both")
        & all_firms["longitude"].between(lon_min, lon_max, inclusive="both")
        & all_firms["frp"].notna()
    )
    if max_acq_time_utc is not None:
        valid_mask = valid_mask & all_firms["acq_time_num"].notna() & (all_firms["acq_time_num"] <= float(max_acq_time_utc))
    all_firms = all_firms.loc[valid_mask].copy()

    date_to_idx = {d: i for i, d in enumerate(input_dates)}
    all_firms["day_idx"] = all_firms["acq_date"].map(date_to_idx)
    all_firms = all_firms.loc[all_firms["day_idx"].notna()].copy()
    all_firms["day_idx"] = all_firms["day_idx"].astype(np.int64)
    all_firms["cell_id"] = assign_grid_cell(
        all_firms["latitude"].to_numpy(dtype=np.float64),
        all_firms["longitude"].to_numpy(dtype=np.float64),
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        grid_n,
    )
    all_firms["frp_pos"] = np.clip(all_firms["frp"].to_numpy(dtype=np.float64), 0.0, None)
    all_firms["is_modis"] = (all_firms["sensor"] == "MODIS").astype(np.float64)
    all_firms["is_viirs"] = (all_firms["sensor"] == "VIIRS").astype(np.float64)

    grouped = all_firms.groupby(["day_idx", "cell_id"], as_index=False).agg(
        det_count=("frp_pos", "size"),
        frp_sum=("frp_pos", "sum"),
        frp_max=("frp_pos", "max"),
        modis_count=("is_modis", "sum"),
        viirs_count=("is_viirs", "sum"),
        conf_mean=("confidence_numeric", "mean"),
    )

    det_count = np.zeros((n_days, n_nodes), dtype=np.float64)
    frp_sum = np.zeros((n_days, n_nodes), dtype=np.float64)
    frp_max = np.zeros((n_days, n_nodes), dtype=np.float64)
    modis_count = np.zeros((n_days, n_nodes), dtype=np.float64)
    viirs_count = np.zeros((n_days, n_nodes), dtype=np.float64)
    conf_mean = np.zeros((n_days, n_nodes), dtype=np.float64)

    d_idx = grouped["day_idx"].to_numpy(dtype=np.int64)
    c_idx = grouped["cell_id"].to_numpy(dtype=np.int64)
    det_count[d_idx, c_idx] = grouped["det_count"].to_numpy(dtype=np.float64)
    frp_sum[d_idx, c_idx] = grouped["frp_sum"].to_numpy(dtype=np.float64)
    frp_max[d_idx, c_idx] = grouped["frp_max"].to_numpy(dtype=np.float64)
    modis_count[d_idx, c_idx] = grouped["modis_count"].to_numpy(dtype=np.float64)
    viirs_count[d_idx, c_idx] = grouped["viirs_count"].to_numpy(dtype=np.float64)
    conf_mean[d_idx, c_idx] = grouped["conf_mean"].to_numpy(dtype=np.float64)

    active = (det_count > 0).astype(np.float64)
    active_3d = active.reshape(n_days, grid_n, grid_n)
    det_3d = det_count.reshape(n_days, grid_n, grid_n)
    frp_sum_3d = frp_sum.reshape(n_days, grid_n, grid_n)

    neigh_active = sum_eight_neighbors(active_3d).reshape(n_days, n_nodes)
    neigh_det = sum_eight_neighbors(det_3d).reshape(n_days, n_nodes)
    neigh_frp_sum = sum_eight_neighbors(frp_sum_3d).reshape(n_days, n_nodes)

    feature_map = {
        "firms_active_t": active,
        "firms_detection_count_log1p_t": np.log1p(det_count),
        "firms_frp_sum_log1p_t": np.log1p(frp_sum),
        "firms_frp_max_log1p_t": np.log1p(frp_max),
        "firms_modis_count_log1p_t": np.log1p(modis_count),
        "firms_viirs_count_log1p_t": np.log1p(viirs_count),
        "firms_confidence_mean_t": conf_mean,
        "firms_neighbor_active_cells_t": neigh_active,
        "firms_neighbor_detection_count_log1p_t": np.log1p(neigh_det),
        "firms_neighbor_frp_sum_log1p_t": np.log1p(neigh_frp_sum),
    }

    ordered_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    X_firms = np.stack([feature_map[name] for name in ordered_names], axis=-1).astype(np.float32)

    stats = {
        "source_rows_total": int(source_rows),
        "panel_matched_detections": int(len(all_firms)),
        "active_cell_days": int(active.sum()),
        "neighbor_active_cell_days": int((neigh_active > 0).sum()),
        "firms_feature_names": ordered_names,
    }
    return X_firms, stats


def build_firms_features(
    modis_path: str | Path,
    viirs_path: str | Path,
    input_dates: pd.DatetimeIndex,
    cfg: dict[str, Any],
    region_cfg: dict[str, Any] | None = None,
    max_acq_time_utc: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raw MODIS/VIIRS files and construct the aligned (D, N, 10) FIRMS tensor."""
    modis_df = _read_firms_table(modis_path, "MODIS")
    viirs_df = _read_firms_table(viirs_path, "VIIRS")
    return build_firms_features_from_frames(
        modis_df,
        viirs_df,
        input_dates,
        cfg,
        region_cfg=region_cfg,
        max_acq_time_utc=max_acq_time_utc,
    )


def shift_firms_lag(X_firms: np.ndarray, lag_days: int) -> np.ndarray:
    """Shift FIRMS tensor backward by lag_days (zero-filled for early boundary days)."""
    if lag_days < 0:
        raise ValueError("lag_days must be >= 0 (positive lag looks backward in time).")
    if lag_days == 0:
        return X_firms
    out = np.zeros_like(X_firms, dtype=np.float32)
    out[lag_days:] = X_firms[:-lag_days]
    return out


def select_regime_features(
    X_base: np.ndarray,
    X_firms: np.ndarray,
    regime: str,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Assemble (D, N, F) feature tensor and names for regime in {'base_25', 'local_32', 'full_35'}."""
    base_names = list(cfg["features"]["base_25"])
    own_names = list(cfg["features"]["firms_own_7"])
    neigh_names = list(cfg["features"]["firms_neighbor_3"])

    if regime == "base_25":
        return X_base, base_names
    if regime == "local_32":
        X = np.concatenate([X_base, X_firms[:, :, : len(own_names)]], axis=-1)
        return np.ascontiguousarray(X, dtype=np.float32), base_names + own_names
    if regime == "full_35":
        X = np.concatenate([X_base, X_firms], axis=-1)
        return np.ascontiguousarray(X, dtype=np.float32), base_names + own_names + neigh_names
    raise ValueError(f"Unknown feature regime: {regime}")


def get_walkforward_splits(
    target_dates: pd.DatetimeIndex,
    year: int,
    inner_val_days: int = 180,
    test_start: str = "2025-02-05",
) -> FoldSplits:
    """Return strictly causal day-index splits excluding held-out test_start onward."""
    test_cutoff = pd.Timestamp(test_start)
    dev_mask = target_dates < test_cutoff

    eval_start = pd.Timestamp(f"{year}-01-01")
    eval_end = pd.Timestamp(f"{year + 1}-01-01")
    eval_mask = dev_mask & (target_dates >= eval_start) & (target_dates < eval_end)
    eval_days = np.flatnonzero(eval_mask).astype(np.int64)
    if len(eval_days) == 0:
        raise ValueError(f"No evaluation days found for fold year {year}")

    pre_eval_days = np.flatnonzero(dev_mask & (target_dates < eval_start)).astype(np.int64)
    if len(pre_eval_days) <= inner_val_days:
        raise ValueError(f"Insufficient history before {year}-01-01 for {inner_val_days}-day val.")

    val_days = pre_eval_days[-inner_val_days:]
    train_days = pre_eval_days[:-inner_val_days]

    if np.intersect1d(train_days, val_days).size or np.intersect1d(val_days, eval_days).size:
        raise AssertionError("Split overlap detected.")
    if target_dates[train_days].max() >= target_dates[val_days].min():
        raise AssertionError("Temporal leakage between train and val.")
    if target_dates[val_days].max() >= target_dates[eval_days].min():
        raise AssertionError("Temporal leakage between val and eval.")
    if target_dates[eval_days].max() >= test_cutoff:
        raise AssertionError("Held-out test_start leaked into walk-forward fold.")

    return FoldSplits(year=year, train_days=train_days, val_days=val_days, eval_days=eval_days)


def get_frozen_oot_splits(
    target_dates: pd.DatetimeIndex,
    inner_val_days: int = 180,
    test_start: str = "2025-02-05",
) -> FoldSplits:
    """Return single frozen out-of-time split for target_dates >= test_start."""
    test_cutoff = pd.Timestamp(test_start)
    pre_days = np.flatnonzero(target_dates < test_cutoff).astype(np.int64)
    eval_days = np.flatnonzero(target_dates >= test_cutoff).astype(np.int64)
    if len(pre_days) <= inner_val_days or len(eval_days) == 0:
        raise ValueError("Insufficient pre-test or post-test days for frozen OOT split.")
    val_days = pre_days[-inner_val_days:]
    train_days = pre_days[:-inner_val_days]
    if target_dates[train_days].max() >= target_dates[val_days].min():
        raise AssertionError("Temporal leakage between OOT train and val.")
    if target_dates[val_days].max() >= target_dates[eval_days].min():
        raise AssertionError("Temporal leakage between OOT val and eval.")
    return FoldSplits(year=2025, train_days=train_days, val_days=val_days, eval_days=eval_days)


def fit_feature_scaler(
    X: np.ndarray,
    train_days: np.ndarray,
    feature_names: list[str],
    unscaled_cols: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free mean/std on train_days for continuous features only."""
    scale_idx = np.asarray(
        [i for i, name in enumerate(feature_names) if name not in unscaled_cols],
        dtype=np.int64,
    )
    vals = X[train_days][:, :, scale_idx].reshape(-1, len(scale_idx)).astype(np.float64)
    mean = vals.mean(axis=0)
    std = np.sqrt(np.maximum(vals.var(axis=0), 0.0))
    std = np.where(std < 1e-8, 1.0, std)
    return scale_idx, mean.astype(np.float32), std.astype(np.float32)


def fit_edge_scaler(
    base: WildfireBaseData,
    train_days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free edge_attr mean/std across [distance, wind_projection, elev_diff]."""
    wind_train = base.wind_uv[train_days]  # (D_tr, W, 2)
    proj = (
        wind_train[:, base.edge_src_point, 0] * base.dir_east[None, :]
        + wind_train[:, base.edge_src_point, 1] * base.dir_north[None, :]
    ).astype(np.float64)
    w_mean = float(proj.mean())
    w_std = float(np.sqrt(max(0.0, proj.var())))
    stat = base.edge_static.astype(np.float64)
    mean = np.asarray([stat[:, 0].mean(), w_mean, stat[:, 1].mean()], dtype=np.float32)
    std = np.asarray([stat[:, 0].std(), w_std, stat[:, 1].std()], dtype=np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return mean, std
