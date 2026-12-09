"""Tests for the v7 anomaly baseline-spread floor (Issue #94)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

V7_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V7_DIR))

from build_v7_anomalies import (  # noqa: E402
    CROP_LONG_PATH,
    MIN_POOLED_DF,
    V6_CONFIG_PATH,
    compute_group_anomalies,
    compute_v7_anomalies,
    pooled_spread,
)

RESULTS = V7_DIR / "results"


def _frame(values: dict[int, dict[int, float]], crop: str = "rice") -> pd.DataFrame:
    """values: {district_code: {year: value}}."""
    rows = [{"district_code": d, "district_name": f"D{d}", "crop": crop, "year": y, "v": v}
            for d, yv in values.items() for y, v in yv.items()]
    return pd.DataFrame(rows)


def test_pooled_spread_absolute_and_relative():
    df = _frame({1: {2016: 10.0, 2017: 14.0}, 2: {2016: 100.0, 2017: 100.0}})
    sd, dof = pooled_spread(df, "district_code", "v", [2016, 2017])
    assert dof == 2
    assert sd == pytest.approx(np.sqrt((4 + 4) / 2))  # deviations ±2 and 0, 0
    cv, dof = pooled_spread(df, "district_code", "v", [2016, 2017], relative=True)
    assert cv == pytest.approx(np.sqrt(((2 / 12) ** 2 * 2) / 2))


def test_floor_replaces_near_zero_own_std():
    # District 1 has an almost constant 2-year history; the crop pool does not.
    vals = {1: {2015: 4083.0, 2016: 5445.0, 2017: 5446.0}}
    for d in range(2, 6):
        vals[d] = {2016: 1000.0 + 100 * d, 2017: 1200.0 + 100 * d}
    df = _frame(vals)
    out = compute_group_anomalies(df, ["district_code", "district_name", "crop"], "v",
                                  pool_cols=["crop"], relative_pool=True)
    row = out[(out["district_code"] == 1) & (out["year"] == 2015)].iloc[0]
    assert row["own_baseline_std"] == pytest.approx(np.std([5445.0, 5446.0], ddof=1))
    assert row["baseline_std_source"] == "pooled_floor"
    assert row["baseline_std"] == pytest.approx(row["pooled_baseline_std"])
    assert abs(row["anomaly_z"]) < 10  # own std alone would give about -1,927
    no_floor = compute_group_anomalies(df, ["district_code", "district_name", "crop"], "v", pool_cols=None)
    old = no_floor[(no_floor["district_code"] == 1) & (no_floor["year"] == 2015)].iloc[0]
    assert abs(old["anomaly_z"]) > 1000


def test_own_std_kept_when_larger_than_pool():
    vals = {1: {2015: 100.0, 2016: 50.0, 2017: 150.0}}
    for d in range(2, 6):
        vals[d] = {2016: 100.0, 2017: 101.0}
    out = compute_group_anomalies(_frame(vals), ["district_code", "district_name", "crop"], "v",
                                  pool_cols=["crop"], relative_pool=True)
    row = out[(out["district_code"] == 1) & (out["year"] == 2015)].iloc[0]
    assert row["baseline_std_source"] == "own"
    assert row["baseline_std"] == pytest.approx(row["own_baseline_std"])


def test_thin_pool_without_fallback_is_marked_not_guessed():
    vals = {1: {2015: 10.0, 2016: 11.0, 2017: 11.0}, 2: {2016: 5.0, 2017: 6.0}}  # pooled df = 2
    out = compute_group_anomalies(_frame(vals), ["district_code", "district_name", "crop"], "v",
                                  pool_cols=["crop"], relative_pool=True)
    row = out[(out["district_code"] == 1) & (out["year"] == 2015)].iloc[0]
    assert row["pooled_df"] < MIN_POOLED_DF
    assert row["anomaly_status"] == "insufficient_pooled_history"
    assert row["baseline_std_source"] == "none"
    assert np.isnan(row["anomaly_z"])


def test_thin_crop_pool_falls_back_to_all_crops():
    # Rare crop: 1 district, own spread almost zero, crop pool df = 1.
    rare = _frame({1: {2015: 500.0, 2016: 600.0, 2017: 600.7}}, crop="linseed")
    # Common crop in 4 districts gives the all-crops pool enough degrees of freedom.
    common = _frame({d: {2016: 1000.0 + 50 * d, 2017: 1200.0 + 50 * d} for d in range(2, 6)}, crop="rice")
    df = pd.concat([rare, common], ignore_index=True)
    out = compute_group_anomalies(df, ["district_code", "district_name", "crop"], "v",
                                  pool_cols=["crop"], relative_pool=True, fallback_pool_cols=[])
    row = out[(out["crop"] == "linseed") & (out["year"] == 2015)].iloc[0]
    assert row["anomaly_status"] == "calculated"
    assert row["baseline_std_source"] == "pooled_floor_all_crops"
    assert row["pooled_df"] >= MIN_POOLED_DF
    assert abs(row["anomaly_z"]) < 10  # own std (0.49) alone would give about -203


def test_source_is_none_whenever_no_z_is_computed():
    df = _frame({d: {2015: 10.0 + d, 2016: 12.0 + d, 2017: 11.0 + 2 * d} for d in range(1, 6)})
    df["elig"] = True
    df.loc[(df["district_code"] == 1) & (df["year"] == 2015), "elig"] = False
    out = compute_group_anomalies(df, ["district_code", "district_name", "crop"], "v", eligible_col="elig",
                                  pool_cols=["crop"])
    assert (out.loc[out["anomaly_status"] != "calculated", "baseline_std_source"] == "none").all()
    assert (out.loc[out["anomaly_status"] == "calculated", "baseline_std_source"] != "none").all()


def test_pool_uses_only_the_targets_reference_years():
    # Changing 2018/2019 values must not change any 2015-2017 z-score through the pool.
    vals = {d: {2015: 10.0 + d, 2016: 12.0 + d, 2017: 11.0 + 2 * d, 2018: 9.0, 2019: 8.0} for d in range(1, 6)}
    df = _frame(vals)
    base = compute_group_anomalies(df, ["district_code", "district_name", "crop"], "v", pool_cols=["crop"])
    tampered = df.copy()
    tampered.loc[tampered["year"] >= 2018, "v"] *= 1000
    tam = compute_group_anomalies(tampered, ["district_code", "district_name", "crop"], "v", pool_cols=["crop"])
    tr = lambda f: f[f["year"] <= 2017].sort_values(["district_code", "year"])["anomaly_z"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(tr(base), tr(tam))


# --- committed v7 outputs ------------------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    return pd.read_csv(RESULTS / "v7_yield_anomalies.csv"), pd.read_csv(RESULTS / "v7_weather_anomalies.csv")


def test_committed_anomalies_reproduce_from_crop_long(committed):
    cfg = json.loads(V6_CONFIG_PATH.read_text(encoding="utf-8"))
    wx, yd = compute_v7_anomalies(pd.read_csv(CROP_LONG_PATH), list(cfg["weather_feature_columns"]))
    yd_c, wx_c = committed
    pd.testing.assert_frame_equal(yd.reset_index(drop=True), yd_c, check_dtype=False, rtol=1e-9)
    pd.testing.assert_frame_equal(wx.reset_index(drop=True), wx_c, check_dtype=False, rtol=1e-9)


def test_committed_floor_invariant_and_scale(committed):
    yd, wx = committed
    for frame, zcol in ((yd, "yield_anomaly_zscore"), (wx, "anomaly_z")):
        calc = frame[frame["anomaly_status"] == "calculated"]
        # Floor invariant: the spread used is never below the pooled spread.
        has_pool = calc["pooled_baseline_std"].notna()
        assert (calc.loc[has_pool, "baseline_std"] >= calc.loc[has_pool, "pooled_baseline_std"] - 1e-12).all()
        assert calc[zcol].notna().all()
        # Training-year and test-year z-scores on a comparable scale.
    # Training-year and test-year z-scores on a comparable scale. Before #94 the ratios
    # were 36x (yield) and 4.3x (weather), max |z| 1,927 and 90.
    def ratio(calc, zcol):
        return calc.loc[calc["year"] <= 2017, zcol].std() / calc.loc[calc["year"] >= 2018, zcol].std()

    ycalc = yd[yd["anomaly_status"] == "calculated"]
    wcalc = wx[wx["anomaly_status"] == "calculated"]
    assert ratio(ycalc, "yield_anomaly_zscore") < 1.5
    assert ratio(wcalc, "anomaly_z") < 2.5
    assert ycalc["yield_anomaly_zscore"].abs().max() < 15
    assert wcalc["anomaly_z"].abs().max() < 40
    for frame in (yd, wx):
        assert set(frame["baseline_std_source"]) <= {"own", "pooled_floor", "pooled_floor_all_crops", "none"}
        assert (frame.loc[frame["anomaly_status"] != "calculated", "baseline_std_source"] == "none").all()
    assert (yd.loc[yd["anomaly_status"] != "calculated", "yield_anomaly_zscore"].isna()).all()
