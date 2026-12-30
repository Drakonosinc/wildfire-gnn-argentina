"""Unit tests verifying grid binning, leak-free temporal splits, tie-breaking, and subgroup totals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wildfire_gnn.data import (
    assign_grid_cell,
    build_firms_features_from_frames,
    get_frozen_oot_splits,
    get_walkforward_splits,
    load_config,
    shift_firms_lag,
)
from wildfire_gnn.fwi import (
    add_firms_history_features,
    compute_fwi_grid,
    predict_burn_persistence,
    predict_firms_history_heuristic,
)
from wildfire_gnn.metrics import (
    apply_platt_scaler,
    compute_fold_metrics,
    expected_calibration_error,
    fit_platt_scaler,
    paired_block_bootstrap,
    prior_shift_calibrate,
    sigmoid_np,
    subgroup_decomposition,
)


CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def test_grid_cell_indexing_corners() -> None:
    cfg = load_config(CFG_PATH)
    reg = cfg["region"]
    # Top-left corner (lat_max, lon_min) -> row 0, col 0 -> cell_id 0
    cid_tl = assign_grid_cell(
        np.array([reg["lat_max"]]),
        np.array([reg["lon_min"]]),
        reg["lat_min"],
        reg["lat_max"],
        reg["lon_min"],
        reg["lon_max"],
        reg["grid_n"],
    )
    assert int(cid_tl[0]) == 0

    # Bottom-right corner (lat_min, lon_max) -> row 24, col 24 -> cell_id 624
    cid_br = assign_grid_cell(
        np.array([reg["lat_min"]]),
        np.array([reg["lon_max"]]),
        reg["lat_min"],
        reg["lat_max"],
        reg["lon_min"],
        reg["lon_max"],
        reg["grid_n"],
    )
    assert int(cid_br[0]) == 624


def test_walkforward_splits_strictly_causal_and_exclude_test() -> None:
    dates = pd.date_range("2016-09-26", "2026-07-29", freq="D")
    for year in (2022, 2023, 2024):
        sp = get_walkforward_splits(dates, year, inner_val_days=180, test_start="2025-02-05")
        assert len(sp.val_days) == 180
        assert dates[sp.train_days].max() < dates[sp.val_days].min()
        assert dates[sp.val_days].max() < dates[sp.eval_days].min()
        assert dates[sp.eval_days].max() < pd.Timestamp("2025-02-05")
        assert dates[sp.eval_days].min() >= pd.Timestamp(f"{year}-01-01")


def test_firms_neighbor_aggregation_and_lag() -> None:
    cfg = load_config(CFG_PATH)
    dates = pd.date_range("2022-01-01", periods=4, freq="D")
    # Put one VIIRS detection in center cell (row=12, col=12 -> lat=-32.75, lon=-65.0) on day 0
    modis_df = pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp", "confidence"])
    viirs_df = pd.DataFrame(
        {
            "acq_date": ["2022-01-01"],
            "latitude": [-32.75],
            "longitude": [-65.0],
            "frp": [10.0],
            "confidence": ["h"],
        }
    )
    X_firms, stats = build_firms_features_from_frames(modis_df, viirs_df, dates, cfg)
    assert X_firms.shape == (4, 625, 10)
    assert stats["active_cell_days"] == 1
    assert stats["neighbor_active_cell_days"] == 8
    # Center cell (12*25 + 12 = 312) should be active and have confidence 95
    assert X_firms[0, 312, 0] == 1.0
    assert X_firms[0, 312, 6] == 95.0
    # Immediate neighbor cell 313 should have neighbor_active_cells == 1.0
    assert X_firms[0, 313, 7] == 1.0

    X_lag = shift_firms_lag(X_firms, 2)
    assert X_lag[0, 312, 0] == 0.0
    assert X_lag[2, 312, 0] == 1.0


def test_metrics_bootstrap_and_subgroups_consistency() -> None:
    rng = np.random.default_rng(7)
    n_days, n_nodes = 30, 25
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    y = (rng.random((n_days, n_nodes)) < 0.05).astype(np.uint8)
    y[0, 0] = 1
    p_a = np.clip(0.3 * y + 0.1 * rng.random((n_days, n_nodes)), 0, 1)
    p_b = rng.random((n_days, n_nodes)) * 0.2

    m = compute_fold_metrics(y, p_a, dates, n_nodes=n_nodes, top_k=(5,))
    assert 0.0 <= m["ap"] <= 1.0
    assert 0.0 <= m["ece_15"] <= 1.0

    boot = paired_block_bootstrap(y, p_a, p_b, dates, k=5, n_boot=100, block_days=5, seed=1)
    assert boot["delta_ap"] > 0.0
    assert 0.0 <= boot["p_value_ap"] <= 1.0

    own = (rng.random((n_days, n_nodes)) < 0.1).astype(np.uint8)
    nei = (rng.random((n_days, n_nodes)) < 0.2).astype(np.uint8)
    sg = subgroup_decomposition(y, p_a, own, nei, dates, k=5)
    assert sg["cell_days"].sum() == n_days * n_nodes
    assert sg["positives"].sum() == int(y.sum())
    assert sg["top5_alerts"].sum() == n_days * 5


def test_calibration_and_frozen_oot_splits() -> None:
    dates = pd.date_range("2016-09-26", "2026-07-29", freq="D")
    oot = get_frozen_oot_splits(dates, inner_val_days=180, test_start="2025-02-05")
    assert len(oot.val_days) == 180
    assert dates[oot.train_days].max() < dates[oot.val_days].min()
    assert dates[oot.val_days].max() < pd.Timestamp("2025-02-05")
    assert dates[oot.eval_days].min() >= pd.Timestamp("2025-02-05")

    rng = np.random.default_rng(12)
    n = 4000
    base_logits = rng.normal(-4.5, 1.2, size=n)
    true_p = 1.0 / (1.0 + np.exp(-base_logits))
    y = (rng.random(n) < true_p).astype(np.uint8)
    pos_weight = 50.0
    shifted_logits = base_logits + np.log(pos_weight)

    raw_ece = expected_calibration_error(y, sigmoid_np(shifted_logits))
    prior_ece = expected_calibration_error(y, prior_shift_calibrate(shifted_logits, pos_weight))
    a, b = fit_platt_scaler(shifted_logits[:2000], y[:2000])
    platt_ece = expected_calibration_error(y[2000:], apply_platt_scaler(shifted_logits[2000:], a, b))
    assert a > 0.0
    assert prior_ece < raw_ece
    assert platt_ece < raw_ece


def test_acq_time_cutoff_and_quadrant_buffer() -> None:
    cfg = load_config(CFG_PATH)
    dates = pd.date_range("2022-01-01", periods=2, freq="D")
    modis_df = pd.DataFrame(
        {
            "acq_date": ["2022-01-01", "2022-01-01"],
            "acq_time": [1100, 2000],
            "latitude": [-32.75, -32.75],
            "longitude": [-65.0, -65.0],
            "frp": [12.0, 25.0],
            "confidence": [80, 90],
        }
    )
    viirs_df = pd.DataFrame(columns=["acq_date", "acq_time", "latitude", "longitude", "frp", "confidence"])

    x_early, st_early = build_firms_features_from_frames(modis_df, viirs_df, dates, cfg, max_acq_time_utc=1200)
    x_late, st_late = build_firms_features_from_frames(modis_df, viirs_df, dates, cfg, max_acq_time_utc=2100)
    assert st_early["panel_matched_detections"] == 1
    assert st_late["panel_matched_detections"] == 2
    assert x_late[0, 312, 2] > x_early[0, 312, 2]

    # Verify 4 quadrants (144 nodes each) leave buffer row 12 and col 12 excluded (4*144 + 49 = 625)
    cids = np.arange(625)
    rr, cc = cids // 25, cids % 25
    q = np.full(625, -1)
    q[(rr < 12) & (cc < 12)] = 0
    q[(rr < 12) & (cc > 12)] = 1
    q[(rr > 12) & (cc < 12)] = 2
    q[(rr > 12) & (cc > 12)] = 3
    assert (q >= 0).sum() == 576
    assert (q == -1).sum() == 49


def test_fwi_persistence_and_preregistration() -> None:
    import yaml

    n_days, n_nodes = 20, 4
    months = np.full(n_days, 1, dtype=np.int64)  # January (Southern Hemisphere summer)
    # Col 0: hot/dry/windy; Col 1: cool/humid/rainy
    t_c = np.tile(np.array([34.0, 14.0, 22.0, 25.0], dtype=np.float32), (n_days, 1))
    rh = np.tile(np.array([20.0, 88.0, 50.0, 40.0], dtype=np.float32), (n_days, 1))
    rain = np.tile(np.array([0.0, 12.0, 0.0, 1.0], dtype=np.float32), (n_days, 1))
    wind = np.tile(np.array([28.0, 4.0, 10.0, 15.0], dtype=np.float32), (n_days, 1))
    res = compute_fwi_grid(t_c, rh, rain, wind, months, southern_hemisphere=True)
    for key in ("ffmc", "dmc", "dc", "isi", "bui", "fwi"):
        assert res[key].shape == (n_days, n_nodes)
        assert np.isfinite(res[key]).all()
        assert (res[key] >= 0.0).all()
    assert res["fwi"][-1, 0] > res["fwi"][-1, 1]

    # Persistence must strictly ignore target y[d] and y[d-1] (only <= d-2 used)
    y_all = np.zeros((10, 3), dtype=np.uint8)
    y_all[5, 0] = 1  # target day for eval_day=5
    y_all[4, 1] = 1  # target day for t (eval_day=4) — must NOT leak into eval_day=5
    y_all[3, 2] = 1  # target day for t-1 (eval_day=3) — strictly prior, MUST appear
    p = predict_burn_persistence(y_all, np.array([5]), window_days=7, decay=0.7)
    assert p[0, 0] == 0.0
    assert p[0, 1] == 0.0
    assert p[0, 2] > 0.0

    prereg_path = Path(__file__).resolve().parents[1] / "configs" / "preregistration_r3_r4.yaml"
    prereg = yaml.safe_load(prereg_path.read_text(encoding="utf-8"))
    keys = [r["key"] for r in prereg["selection_rule"]["selected_regions"]]
    assert keys == ["region3_chaco_seco", "region4_delta_parana"]
    assert prereg["inference_protocol"]["seeds_count"] == 10
    assert prereg["primary_confirmatory_hypothesis"]["multiplicity_family"]["size"] == 4


def test_q1_contrast_table_keys_and_holm() -> None:
    import ast
    from scipy.stats import ttest_rel, wilcoxon
    from sklearn.metrics import average_precision_score

    from wildfire_gnn.metrics import _ap_from_hist, _build_day_ap_histograms, daily_topk_ranks

    scripts_root = Path(__file__).resolve().parents[1] / "scripts"
    ns: dict[str, object] = {
        "np": np,
        "pd": pd,
        "average_precision_score": average_precision_score,
        "ttest_rel": ttest_rel,
        "wilcoxon": wilcoxon,
        "_ap_from_hist": _ap_from_hist,
        "_build_day_ap_histograms": _build_day_ap_histograms,
        "daily_topk_ranks": daily_topk_ranks,
    }

    def _exec_defs(script_name: str, func_names: set[str]) -> None:
        src = (scripts_root / script_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=script_name)
        body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in func_names]
        assert {n.name for n in body} == func_names, f"Missing functions in {script_name}"
        mod = ast.Module(body=body, type_ignores=[])
        exec(compile(mod, script_name, "exec"), ns)

    _exec_defs("run_reviewer_hardening.py", {"holm_bonferroni"})
    _exec_defs("run_corrientes_v2_final.py", {"paired_block_bootstrap_mc"})
    _exec_defs("run_biome_q1_suite.py", {"_seed_paired_stats", "_compute_contrast_table"})
    _compute_contrast_table = ns["_compute_contrast_table"]  # type: ignore[assignment]

    rng = np.random.default_rng(123)
    n_days, n_nodes = 30, 16
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    y = (rng.random((n_days, n_nodes)) < 0.08).astype(np.uint8)
    y[0, 0] = 1
    y[5, 3] = 1

    def make_seed_preds(signal: float, seed_base: int) -> list[np.ndarray]:
        out = []
        for s in range(3):
            r = np.random.default_rng(seed_base + s)
            out.append(np.clip(signal * y + 0.15 * r.random((n_days, n_nodes)), 0.0, 1.0).astype(np.float32))
        return out

    sp_a = make_seed_preds(0.45, 10)
    sp_b = make_seed_preds(0.10, 20)
    sp_c = make_seed_preds(0.25, 30)
    seed_preds = {"m_a": sp_a, "m_b": sp_b, "m_c": sp_c}
    ens_preds = {k: np.mean(np.stack(v, axis=0), axis=0).astype(np.float32) for k, v in seed_preds.items()}
    mask = np.ones(n_days, dtype=bool)
    df = _compute_contrast_table(
        y,
        dates,
        ens_preds,
        seed_preds,
        mask,
        [("m_a", "m_b"), ("m_a", "m_c")],
        n_boot=100,
    )
    expected_cols = [
        "delta_ap",
        "p_ap_7d",
        "p_ap_14d",
        "p_p10_7d",
        "p_p10_14d",
        "p_holm_ap_7d",
        "p_holm_ap_14d",
        "p_holm_p10_7d",
        "p_holm_p10_14d",
        "paired_t_p",
        "wilcoxon_p",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column {col}"
        assert np.isfinite(df[col].to_numpy()).all(), f"Non-finite values in {col}"
    for pcol in expected_cols[1:]:
        vals = df[pcol].to_numpy()
        assert (vals >= 0.0).all() and (vals <= 1.0).all(), f"Out-of-range p-values in {pcol}"


def test_firms_history_features_strictly_causal() -> None:
    cfg = load_config(CFG_PATH)
    firms_names = list(cfg["features"]["firms_own_7"]) + list(cfg["features"]["firms_neighbor_3"])
    idx_own = firms_names.index("firms_active_t")
    idx_frp = firms_names.index("firms_frp_sum_log1p_t")
    idx_nei = firms_names.index("firms_neighbor_active_cells_t")
    idx_nfrp = firms_names.index("firms_neighbor_frp_sum_log1p_t")

    X_firms = np.zeros((12, 4, len(firms_names)), dtype=np.float32)
    # Day 5 (same-day t): node 0
    X_firms[5, 0, [idx_own, idx_frp, idx_nei, idx_nfrp]] = [1.0, 2.5, 3.0, 1.5]
    # Day 4 (t-1): node 1
    X_firms[4, 1, [idx_own, idx_frp, idx_nei, idx_nfrp]] = [1.0, 2.0, 2.0, 1.0]
    # Day 3 (t-2): node 2
    X_firms[3, 2, [idx_own, idx_frp, idx_nei, idx_nfrp]] = [1.0, 2.0, 2.0, 1.0]
    # Day 6 (future t+1): node 3 — must NEVER leak into day 5
    X_firms[6, 3, [idx_own, idx_frp, idx_nei, idx_nfrp]] = [1.0, 5.0, 8.0, 4.0]

    hist, h_names = add_firms_history_features(X_firms, firms_names, window_days=7, decay=0.7)
    assert hist.shape == (12, 4, 4)
    assert h_names == [
        "firms_active_hist7d",
        "firms_frp_hist7d",
        "firms_nei_active_hist7d",
        "firms_nei_frp_hist7d",
    ]
    assert np.all(hist[0] == 0.0)
    assert np.all(hist[5, 0, :] == 0.0)
    assert np.all(hist[5, 3, :] == 0.0)
    assert hist[5, 1, 0] > hist[5, 2, 0] > 0.0
    assert hist[5, 1, 1] > hist[5, 2, 1] > 0.0
    assert hist[5, 1, 2] > hist[5, 2, 2] > 0.0
    assert hist[5, 1, 3] > hist[5, 2, 3] > 0.0

    heur = predict_firms_history_heuristic(X_firms, firms_names, np.array([5]), window_days=7, decay=0.7)
    assert heur.shape == (1, 4)
    assert heur[0, 3] == 0.0
    assert heur[0, 0] > heur[0, 1] > heur[0, 2] > 0.0
    assert 0.0 <= float(heur.min()) and float(heur.max()) <= 1.0


def test_mcd64a1_qa_bitmask_logic() -> None:
    from wildfire_gnn.region2_ingest import (
        filter_mcd64a1_qa_uncertainty,
        mcd64a1_qa_valid_mask,
    )

    qa = np.array([0x00, 0x01, 0x02, 0x03, 0x07, 0x13, 0x12], dtype=np.uint8)
    mask = mcd64a1_qa_valid_mask(qa)
    assert mask.tolist() == [False, False, False, True, True, True, False]

    burn = np.array([[1, 1, 1, 1, 1, 0]], dtype=np.uint8)
    unc = np.array([[1, 3, 5, 8, 1, 255]], dtype=np.uint8)
    qa_ok = np.array([[1, 1, 1, 1, 0, 0]], dtype=np.uint8)
    filt, stats = filter_mcd64a1_qa_uncertainty(burn, unc, qa_ok, max_uncertainty_days=3)
    assert filt.tolist() == [[1, 1, 0, 0, 0, 0]]
    assert stats["total_burned_cell_days"] == 5
    assert stats["qa_valid_burned"] == 4
    assert stats["qa_invalid_burned"] == 1
    assert stats["unc_le_1d"] == 1
    assert stats["unc_le_2d"] == 1
    assert stats["unc_le_3d"] == 2
    assert stats["unc_le_5d"] == 3
    assert stats["unc_gt_5d"] == 1
    assert stats["filtered_positives"] == 2


def test_mcd64a1_pixel_joint_qa_unc_aggregation() -> None:
    from wildfire_gnn.region2_ingest import (
        aggregate_mcd64a1_pixels_for_day,
        filter_mcd64a1_qa_uncertainty,
    )

    n_nodes = 4
    burn_row = np.zeros(n_nodes, dtype=np.uint8)
    min_unc_row = np.full(n_nodes, 255, dtype=np.uint8)
    qa_valid_row = np.zeros(n_nodes, dtype=np.uint8)

    # Auditor counterexample:
    # - Cell 0: Pixel A (QA=0x01 invalid, unc=1) + Pixel B (QA=0x03 valid, unc=8)
    #   -> MUST record qa_valid[0]=1, min_unc[0]=8 (NOT 1!), failing unc<=3.
    # - Cell 1: Pixel C (QA=0x0F bits 0,1,2,3 set, unc=2)
    #   -> MUST pass unc<=2 and unc<=3, fail unc<=1, count bit2 & bit3.
    # - Cell 2: Pixel D (QA=0x00 invalid, unc=1)
    #   -> MUST record qa_valid[2]=0, min_unc[2]=255, count invalid pixel.
    cids = np.array([0, 0, 1, 2], dtype=np.int64)
    unc_vals = np.array([1, 8, 2, 1], dtype=np.uint8)
    qa_vals = np.array([0x01, 0x03, 0x0F, 0x00], dtype=np.uint8)

    px = aggregate_mcd64a1_pixels_for_day(cids, unc_vals, qa_vals, burn_row, min_unc_row, qa_valid_row)
    assert burn_row.tolist() == [1, 1, 1, 0]
    assert qa_valid_row.tolist() == [1, 1, 0, 0]
    assert min_unc_row.tolist() == [8, 2, 255, 255]
    assert px == {
        "total_burned_pixels": 4,
        "qa_valid_pixels": 2,
        "qa_invalid_pixels": 2,
        "qa_bit2_shortened_period_pixels": 1,
        "qa_bit3_relabelled_pixels": 1,
    }

    f1, st1 = filter_mcd64a1_qa_uncertainty(burn_row[None, :], min_unc_row[None, :], qa_valid_row[None, :], 1)
    f2, _ = filter_mcd64a1_qa_uncertainty(burn_row[None, :], min_unc_row[None, :], qa_valid_row[None, :], 2)
    f3, _ = filter_mcd64a1_qa_uncertainty(burn_row[None, :], min_unc_row[None, :], qa_valid_row[None, :], 3)
    assert f1.tolist() == [[0, 0, 0, 0]]
    assert f2.tolist() == [[0, 1, 0, 0]]
    assert f3.tolist() == [[0, 1, 0, 0]]
    assert st1["total_burned_cell_days"] == 3
    assert st1["qa_valid_burned"] == 2
    assert st1["qa_invalid_burned"] == 1
    assert st1["unc_le_1d"] == 0
    assert st1["unc_le_2d"] == 1
    assert st1["unc_le_3d"] == 1
    assert st1["unc_gt_5d"] == 1


def test_calendar_stratum_bootstrap_no_calendar_compression() -> None:
    from wildfire_gnn.metrics import paired_calendar_stratum_bootstrap

    rng = np.random.default_rng(42)
    n_days, n_nodes = 80, 20
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    y = np.zeros((n_days, n_nodes), dtype=np.uint8)
    # Two isolated active bursts separated by 35 quiet days (days 5..9 and days 45..49)
    mask = np.zeros(n_days, dtype=bool)
    mask[5:10] = True
    mask[45:50] = True
    y[5:10, :3] = 1
    y[45:50, :3] = 1
    # Model A ranks positives cleanly above negatives; Model B elevates false positives on burst 1.
    pa = np.clip(0.05 + 0.05 * rng.random((n_days, n_nodes)), 0.0, 1.0)
    pb = np.clip(0.05 + 0.05 * rng.random((n_days, n_nodes)), 0.0, 1.0)
    pa[5:10, :3] = 0.90
    pb[5:10, :3] = 0.25
    pb[5:10, 3:12] = 0.65
    pa[45:50, :3] = 0.40
    pb[45:50, :3] = 0.85
    pa[45:50, 3:8] = 0.55

    # Full-calendar all-True mask sanity check
    res_full = paired_calendar_stratum_bootstrap(
        y, pa, pb, dates, np.ones(n_days, dtype=bool), k=5, n_boot=500, block_days=7, seed=7
    )
    assert res_full["n_stratum_days"] == float(n_days)
    assert res_full["stratum_positives"] == float(y.sum())
    assert 0.0 <= res_full["p_value_ap"] <= 1.0

    # Sparse stratum filtered inside full calendar blocks (must retain calendar spacing & discard empty draws)
    res_s = paired_calendar_stratum_bootstrap(
        y, pa, pb, dates, mask, k=5, n_boot=1000, block_days=7, seed=7
    )
    assert res_s["n_stratum_days"] == 10.0
    assert res_s["stratum_positives"] == 30.0
    assert 0.0 < res_s["n_valid_boot"] <= 1000.0
    assert res_s["delta_ap"] > 0.0
    assert np.isfinite(res_s["delta_ap_ci_low"]) and np.isfinite(res_s["delta_ap_ci_high"])
    assert 0.0 <= res_s["p_value_ap"] <= 1.0


def test_spatial_block_bootstrap_clusters_grid_blocks() -> None:
    from wildfire_gnn.metrics import paired_spatial_block_bootstrap

    # Verify exact 5x5 macro-block tiling on the 25x25 grid (25 blocks of 25 cells each)
    cids = np.arange(625)
    bids = ((cids // 25) // 5) * 5 + ((cids % 25) // 5)
    assert len(np.unique(bids)) == 25
    assert np.all(np.bincount(bids) == 25)

    # Tile across 3 repeated episodes to mimic pooled B5 evaluation
    rng = np.random.default_rng(99)
    n_ep = 3
    block_ids = np.tile(bids, n_ep)
    y = (rng.random(625 * n_ep) < 0.35).astype(np.uint8)
    pa = np.clip(0.55 * y + 0.25 * rng.random(len(y)), 0.0, 1.0)
    pb = np.clip(0.20 * y + 0.35 * rng.random(len(y)), 0.0, 1.0)

    res = paired_spatial_block_bootstrap(y, pa, pb, block_ids, n_boot=1000, seed=42)
    assert res["n_blocks"] == 25.0
    assert res["n_valid_boot"] == 1000.0
    assert res["delta_ap"] > 0.0
    assert res["ci95_low"] <= res["delta_ap"] <= res["ci95_high"]
    assert 0.0 <= res["p_ap"] <= 1.0


def test_deterministic_scene_order_and_max_daily_aggregation() -> None:
    import ast
    from types import SimpleNamespace

    # Load sort_sentinel2_items_deterministically without importing gdown/rasterio.
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_b5_sentinel2_dnbr.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sort_sentinel2_items_deterministically"]
    assert len(fn_nodes) == 1
    ns: dict[str, object] = {}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(script_path), "exec"), ns)
    sort_fn = ns["sort_sentinel2_items_deterministically"]  # type: ignore[assignment]

    items = [
        SimpleNamespace(id="S2B_tile_C", properties={"eo:cloud_cover": 12.0}),
        SimpleNamespace(id="S2A_tile_B", properties={"eo:cloud_cover": 5.0}),
        SimpleNamespace(id="S2A_tile_A", properties={"eo:cloud_cover": 5.0}),
        SimpleNamespace(id="S2B_tile_D", properties={"eo:cloud_cover": 22.5}),
    ]
    ids_fwd = [x.id for x in sort_fn(items)]
    ids_rev = [x.id for x in sort_fn(list(reversed(items)))]
    ids_shf = [x.id for x in sort_fn([items[3], items[0], items[2], items[1]])]
    expected = ["S2A_tile_A", "S2A_tile_B", "S2B_tile_C", "S2B_tile_D"]
    assert ids_fwd == ids_rev == ids_shf == expected

    # Verify max_t p_t <= 1 - prod_t(1 - p_t) for valid probabilities p_t in [0, 1].
    rng = np.random.default_rng(7)
    p = rng.random((30, 50), dtype=np.float64) * 0.4
    p_max = p.max(axis=0)
    p_cum = 1.0 - np.prod(1.0 - p, axis=0)
    assert np.all(p_max <= p_cum + 1e-12)
    assert np.all((p_max >= 0.0) & (p_cum <= 1.0))
