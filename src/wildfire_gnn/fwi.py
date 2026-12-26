"""Canadian Fire Weather Index (Van Wagner, 1987) and causal burn-persistence baseline."""

from __future__ import annotations

import numpy as np


# Monthly effective day-length factors (Southern Hemisphere = Northern shifted 6 months).
_LE_SOUTH = np.array([11.5, 10.5, 9.2, 7.9, 6.8, 6.2, 6.5, 7.4, 8.7, 10.0, 11.2, 11.8], dtype=np.float64)
_LF_SOUTH = np.array([6.4, 5.0, 2.4, 0.4, -1.6, -1.6, -1.6, -1.6, -1.6, 0.9, 3.8, 5.8], dtype=np.float64)
_LE_NORTH = np.roll(_LE_SOUTH, 6)
_LF_NORTH = np.roll(_LF_SOUTH, 6)


def compute_fwi_grid(
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    rain_mm: np.ndarray,
    wind_kmh: np.ndarray,
    months: np.ndarray,
    southern_hemisphere: bool = True,
    ffmc_init: float = 85.0,
    dmc_init: float = 6.0,
    dc_init: float = 15.0,
) -> dict[str, np.ndarray]:
    """Compute vectorized daily Canadian FWI system indices on a (D, N) spatiotemporal grid.

    Follows Van Wagner (1987), *Development and Structure of the Canadian Forest Fire Weather
    Index System*, Forestry Technical Report 35. Returns float32 arrays matching ``temp_c.shape``
    for ``ffmc``, ``dmc``, ``dc``, ``isi``, ``bui``, and ``fwi``.
    """
    t_arr = np.asarray(temp_c, dtype=np.float64)
    rh_arr = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    r_arr = np.maximum(np.asarray(rain_mm, dtype=np.float64), 0.0)
    w_arr = np.maximum(np.asarray(wind_kmh, dtype=np.float64), 0.0)
    m_arr = np.asarray(months, dtype=np.int64)

    if t_arr.ndim != 2:
        raise ValueError(f"Expected 2D (D, N) meteorology arrays, got shape {t_arr.shape}.")
    n_days, n_nodes = t_arr.shape
    if m_arr.shape != (n_days,):
        raise ValueError(f"months shape {m_arr.shape} must match n_days=({n_days},).")

    le_tbl = _LE_SOUTH if southern_hemisphere else _LE_NORTH
    lf_tbl = _LF_SOUTH if southern_hemisphere else _LF_NORTH

    ffmc_out = np.empty((n_days, n_nodes), dtype=np.float32)
    dmc_out = np.empty((n_days, n_nodes), dtype=np.float32)
    dc_out = np.empty((n_days, n_nodes), dtype=np.float32)
    isi_out = np.empty((n_days, n_nodes), dtype=np.float32)
    bui_out = np.empty((n_days, n_nodes), dtype=np.float32)
    fwi_out = np.empty((n_days, n_nodes), dtype=np.float32)

    ffmc = np.full(n_nodes, float(ffmc_init), dtype=np.float64)
    dmc = np.full(n_nodes, float(dmc_init), dtype=np.float64)
    dc = np.full(n_nodes, float(dc_init), dtype=np.float64)

    for d in range(n_days):
        t = t_arr[d]
        rh = rh_arr[d]
        r = r_arr[d]
        w = w_arr[d]
        m_idx = int(np.clip(m_arr[d] - 1, 0, 11))

        # --- Fine Fuel Moisture Code (FFMC) ---
        mo = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
        rain_f = r > 0.5
        if np.any(rain_f):
            rf = r[rain_f] - 0.5
            mr = mo[rain_f] + 42.5 * rf * np.exp(-100.0 / (251.0 - mo[rain_f])) * (1.0 - np.exp(-6.93 / rf))
            hi = mo[rain_f] > 150.0
            if np.any(hi):
                mr[hi] = mr[hi] + 0.0015 * ((mo[rain_f][hi] - 150.0) ** 2) * np.sqrt(rf[hi])
            mo = mo.copy()
            mo[rain_f] = np.minimum(mr, 250.0)

        ed = (
            0.942 * (rh ** 0.679)
            + 11.0 * np.exp((rh - 100.0) / 10.0)
            + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * rh))
        )
        ew = (
            0.618 * (rh ** 0.753)
            + 10.0 * np.exp((rh - 100.0) / 10.0)
            + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * rh))
        )

        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * np.sqrt(w) * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * np.exp(0.0365 * t)
        k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * np.sqrt(w) * (
            1.0 - ((100.0 - rh) / 100.0) ** 8
        )
        kw = k1 * 0.581 * np.exp(0.0365 * t)

        m = mo.copy()
        dry = mo > ed
        wet = (~dry) & (mo < ew)
        m[dry] = ed[dry] + (mo[dry] - ed[dry]) * (10.0 ** (-kd[dry]))
        m[wet] = ew[wet] - (ew[wet] - mo[wet]) * (10.0 ** (-kw[wet]))
        m = np.clip(m, 0.0, 250.0)
        ffmc = np.clip(59.5 * (250.0 - m) / (147.2 + m), 0.0, 101.0)

        # --- Duff Moisture Code (DMC) ---
        dmc_r = dmc.copy()
        rain_d = r > 1.5
        if np.any(rain_d):
            re = 0.92 * r[rain_d] - 1.27
            p0 = dmc[rain_d]
            mo_d = 20.0 + np.exp(5.6348 - p0 / 43.43)
            b = np.where(
                p0 <= 33.0,
                100.0 / (0.5 + 0.3 * p0),
                np.where(p0 <= 65.0, 14.0 - 1.3 * np.log(np.maximum(p0, 1e-6)), 6.2 * np.log(np.maximum(p0, 1e-6)) - 17.2),
            )
            mr_d = mo_d + 1000.0 * re / (48.77 + b * re)
            pr = np.maximum(0.0, 244.72 - 43.43 * np.log(np.maximum(mr_d - 20.0, 1e-6)))
            dmc_r[rain_d] = pr
        t_eff_d = np.maximum(t, -1.1)
        k_d = 1.894 * (t_eff_d + 1.1) * (100.0 - rh) * le_tbl[m_idx] * 1e-6
        dmc = np.maximum(0.0, dmc_r + 100.0 * k_d)

        # --- Drought Code (DC) ---
        dc_r = dc.copy()
        rain_c = r > 2.8
        if np.any(rain_c):
            rd = 0.83 * r[rain_c] - 1.27
            q0 = 800.0 * np.exp(-dc[rain_c] / 400.0)
            qr = q0 + 3.937 * rd
            dr = np.maximum(0.0, 400.0 * np.log(800.0 / np.maximum(qr, 1e-6)))
            dc_r[rain_c] = dr
        t_eff_c = np.maximum(t, -2.8)
        v_c = np.maximum(0.0, 0.36 * (t_eff_c + 2.8) + lf_tbl[m_idx])
        dc = np.maximum(0.0, dc_r + 0.5 * v_c)

        # --- Initial Spread Index (ISI) ---
        f_wind = np.exp(0.05039 * w)
        f_m = (91.9 * np.exp(-0.1386 * m)) * (1.0 + (m ** 5.31) / 4.93e7)
        isi = np.maximum(0.0, 0.208 * f_wind * f_m)

        # --- Buildup Index (BUI) ---
        bui = np.where(
            dmc <= 0.4 * dc,
            0.8 * dmc * dc / np.maximum(dmc + 0.4 * dc, 1e-6),
            dmc - (1.0 - 0.8 * dc / np.maximum(dmc + 0.4 * dc, 1e-6)) * (0.92 + (0.0114 * dmc) ** 1.7),
        )
        bui = np.maximum(0.0, bui)

        # --- Fire Weather Index (FWI) ---
        f_d = np.where(
            bui <= 80.0,
            0.626 * (bui ** 0.809) + 2.0,
            1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui)),
        )
        b_idx = 0.1 * isi * f_d
        fwi = np.where(
            b_idx > 1.0,
            np.exp(2.72 * ((0.434 * np.log(np.maximum(b_idx, 1.0))) ** 0.647)),
            b_idx,
        )
        fwi = np.nan_to_num(np.maximum(0.0, fwi), nan=0.0, posinf=0.0, neginf=0.0)

        ffmc_out[d] = ffmc.astype(np.float32)
        dmc_out[d] = dmc.astype(np.float32)
        dc_out[d] = dc.astype(np.float32)
        isi_out[d] = isi.astype(np.float32)
        bui_out[d] = bui.astype(np.float32)
        fwi_out[d] = fwi.astype(np.float32)

    return {
        "ffmc": ffmc_out,
        "dmc": dmc_out,
        "dc": dc_out,
        "isi": isi_out,
        "bui": bui_out,
        "fwi": fwi_out,
    }


def predict_burn_persistence(
    y_all: np.ndarray,
    eval_days: np.ndarray,
    window_days: int = 7,
    decay: float = 0.7,
) -> np.ndarray:
    """Strictly causal exponentially decayed burn-persistence baseline.

    For panel index ``d`` (whose target ``y_all[d]`` corresponds to target date ``t+1``),
    only strictly prior burn labels up to target date ``t-1`` (indices ``d - 2`` back to
    ``d - 1 - window_days``) are aggregated, eliminating same-day or target-date leakage.
    """
    y_2d = np.asarray(y_all, dtype=np.float32)
    days = np.asarray(eval_days, dtype=np.int64)
    out = np.zeros((len(days), y_2d.shape[1]), dtype=np.float32)

    for i, d in enumerate(days):
        acc = np.zeros(y_2d.shape[1], dtype=np.float32)
        w_sum = 0.0
        for lag in range(1, int(window_days) + 1):
            src_idx = int(d) - 1 - lag
            if src_idx < 0:
                break
            w = float(decay) ** (lag - 1)
            acc += w * y_2d[src_idx]
            w_sum += w
        if w_sum > 0.0:
            out[i] = acc / w_sum
    return out


HIST_FEATURE_NAMES = [
    "firms_active_hist7d",
    "firms_frp_hist7d",
    "firms_nei_active_hist7d",
    "firms_nei_frp_hist7d",
]


def add_firms_history_features(
    X_firms: np.ndarray,
    firms_names: list[str],
    window_days: int = 7,
    decay: float = 0.7,
) -> tuple[np.ndarray, list[str]]:
    """Build strictly causal exponentially decayed 7-day FIRMS history features.

    For panel day ``d`` (whose day-``t`` FIRMS features predict target date ``t+1``),
    only strictly prior days ``lag = 1 .. window_days`` (indices ``d - lag >= 0``) are
    aggregated with normalized weights ``decay ** (lag - 1)``. Day ``d`` itself is excluded
    because ``full_35`` already includes day-``t`` channels, avoiding collinearity while
    providing full ``[t-window_days .. t]`` operational FIRMS memory analogous to
    ``predict_burn_persistence``.
    """
    xf = np.asarray(X_firms, dtype=np.float32)
    if xf.ndim != 3:
        raise ValueError(f"Expected 3D (D, N, F) X_firms array, got shape {xf.shape}.")
    src_cols = [
        "firms_active_t",
        "firms_frp_sum_log1p_t",
        "firms_neighbor_active_cells_t",
        "firms_neighbor_frp_sum_log1p_t",
    ]
    src_idx = [firms_names.index(c) for c in src_cols]
    n_days, n_nodes, _ = xf.shape
    sub = xf[:, :, src_idx]
    out = np.zeros((n_days, n_nodes, len(src_idx)), dtype=np.float32)

    w_max = int(window_days)
    dec = float(decay)
    for d in range(1, n_days):
        acc = np.zeros((n_nodes, len(src_idx)), dtype=np.float64)
        w_sum = 0.0
        for lag in range(1, w_max + 1):
            src_d = d - lag
            if src_d < 0:
                break
            w = dec ** (lag - 1)
            acc += w * sub[src_d]
            w_sum += w
        if w_sum > 0.0:
            out[d] = (acc / w_sum).astype(np.float32)

    return out, list(HIST_FEATURE_NAMES)


def predict_firms_history_heuristic(
    X_firms: np.ndarray,
    firms_names: list[str],
    eval_days: np.ndarray,
    window_days: int = 7,
    decay: float = 0.7,
) -> np.ndarray:
    """Zero-ML operational analogue of ``predict_burn_persistence`` using FIRMS history.

    Combines day-``t`` (``lag=0``, weight ``1.0``) and strictly prior ``window_days``
    (``lag=1..window_days``, weight ``decay ** lag``) of own-cell plus damped neighbor
    FIRMS activity (``firms_active_t + 0.25 * (firms_neighbor_active_cells_t / 8.0)``),
    normalized by the cumulative weight sum and clipped to ``[0, 1]``.
    """
    xf = np.asarray(X_firms, dtype=np.float32)
    if xf.ndim != 3:
        raise ValueError(f"Expected 3D (D, N, F) X_firms array, got shape {xf.shape}.")
    idx_own = firms_names.index("firms_active_t")
    idx_nei = firms_names.index("firms_neighbor_active_cells_t")
    days = np.asarray(eval_days, dtype=np.int64)
    w_max = int(window_days)
    dec = float(decay)

    sig = (xf[:, :, idx_own] + 0.25 * (xf[:, :, idx_nei] / 8.0)).astype(np.float64)
    out = np.zeros((len(days), xf.shape[1]), dtype=np.float32)

    for i, d_raw in enumerate(days):
        d = int(d_raw)
        acc = np.zeros(xf.shape[1], dtype=np.float64)
        w_sum = 0.0
        for lag in range(0, w_max + 1):
            src_d = d - lag
            if src_d < 0:
                break
            w = dec ** lag
            acc += w * sig[src_d]
            w_sum += w
        if w_sum > 0.0:
            out[i] = np.clip(acc / w_sum, 0.0, 1.0).astype(np.float32)
    return out
