"""Tests for the R5 aggregated risk score (risk_layer/aggregate_risk_score.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk_layer.aggregate_risk_score import (
    PRIORITY_CLASSES,
    RESULTS_DIR,
    TEST_PATH,
    TRAIN_PATH,
    UNSCORED_CLASS,
    build_account_scores,
    compute_score_parts,
    fit_band_cutoffs,
    group_summary,
    labelled_test_frame,
    priority_class,
    run,
    stressed_balance_capture,
)

K = 0.30


def _ear(p, shortfall, residual, balance):
    """Minimal R3-shaped frame built with R3's formula."""
    p, s, r, b = (np.asarray(x, dtype=float) for x in (p, shortfall, residual, balance))
    gross = np.where(np.isnan(s), np.nan, b * np.minimum(1.0, p + K * s))
    n = len(p)
    return pd.DataFrame({
        "account_ref": [f"{i:016x}" for i in range(n)],
        "snapshot_year": 2019, "district_code": [501 + (i % 2) for i in range(n)],
        "district_name": ["A" if i % 2 == 0 else "B" for i in range(n)], "climate_zone": "Climate Zone 1",
        "branch ID": "BR1", "agri sector": "Crop Production", "crop": "rice",
        "balance_outstanding": b, "insurance_status": "uninsured", "p_stress_m6": p,
        "shortfall_point": s, "shortfall_low_risk": s, "shortfall_high_risk": s, "insurance_residual_factor": r, "credit_ear": b * p,
        "gross_ear_point": gross, "net_ear_low": gross * r, "net_ear_point": gross * r, "net_ear_high": gross * r,
    })


CUTOFFS = {"training_stress_rate": 0.32, "multipliers": {}, "cutoffs_points": {"Low_below": 16.0, "Medium_below": 32.0, "High_below": 48.0}}


def test_parts_add_up_and_reproduce_net_ear():
    ear = _ear([0.2, 0.4, 0.9], [0.0, 0.5, 1.0], [1.0, 0.4492, 0.7246], [1e5, 2e5, 3e5])
    parts = compute_score_parts(ear, K)
    total = parts["stress_points"] + parts["shortfall_points"] - parts["insurance_discount_points"]
    np.testing.assert_allclose(parts["risk_score"], total)
    np.testing.assert_allclose(parts["risk_score"] * ear["balance_outstanding"] / 100, ear["net_ear_point"], atol=1e-6)


def test_each_part_moves_the_score_the_right_way():
    ear = _ear([0.3, 0.3, 0.3], [0.0, 0.4, 0.4], [1.0, 1.0, 0.4492], [1e5] * 3)
    score = compute_score_parts(ear, K)["risk_score"].to_numpy()
    assert score[0] == pytest.approx(30.0)          # stress only
    assert score[1] == pytest.approx(42.0)          # + 0.30 x 0.4 shortfall
    assert score[2] == pytest.approx(42.0 * 0.4492)  # active insurance discount
    parts = compute_score_parts(ear, K)
    assert parts.loc[0, "insurance_discount_points"] == 0.0
    assert (parts["shortfall_points"] >= 0).all()


def test_score_capped_at_100():
    parts = compute_score_parts(_ear([0.95], [1.0], [1.0], [1e5]), K)
    assert parts.loc[0, "risk_score"] == pytest.approx(100.0)
    assert parts.loc[0, "shortfall_points"] == pytest.approx(5.0)


def test_inconsistent_r3_table_is_rejected():
    ear = _ear([0.3], [0.2], [1.0], [1e5])
    ear.loc[0, "net_ear_point"] += 50.0
    with pytest.raises(ValueError, match="reproduce R3"):
        compute_score_parts(ear, K)


def test_non_positive_balance_is_rejected():
    with pytest.raises(ValueError, match="positive balance"):
        compute_score_parts(_ear([0.3], [0.2], [1.0], [0.0]), K)


def test_missing_forecast_is_unscored_not_zero():
    scores = build_account_scores(_ear([0.3, 0.5], [np.nan, 0.1], [1.0, 1.0], [1e5, 1e5]), CUTOFFS, K)
    missing = scores[scores["shortfall_point"].isna()].iloc[0]
    assert np.isnan(missing["risk_score"])
    assert missing["priority_class"] == UNSCORED_CLASS
    assert missing["priority_rank"] == len(scores)  # ranked last, not as zero risk ahead of others


def test_band_cutoffs_come_from_training_rate_only():
    bands = fit_band_cutoffs(pd.Series([1, 0, 0, 0]))
    assert bands["training_stress_rate"] == 0.25
    assert bands["cutoffs_points"] == {"Low_below": 12.5, "Medium_below": 25.0, "High_below": 37.5}
    for bad in ([0, 0], [1, 1]):
        with pytest.raises(ValueError):
            fit_band_cutoffs(pd.Series(bad))


@pytest.mark.parametrize("score,expected", [(0, "Low"), (15.99, "Low"), (16, "Medium"), (32, "High"), (47.9, "High"), (48, "Critical"), (100, "Critical")])
def test_priority_class_boundaries(score, expected):
    assert priority_class(score, CUTOFFS) == expected


def test_priority_rank_orders_by_rupees_not_rate():
    # Small loan with a high rate vs big loan with a lower rate: the big loan has more rupees at risk.
    scores = build_account_scores(_ear([0.9, 0.3], [0.0, 0.0], [1.0, 1.0], [1e4, 1e6]), CUTOFFS, K)
    first = scores[scores["priority_rank"] == 1].iloc[0]
    assert first["balance_outstanding"] == 1e6
    assert first["risk_score"] < scores["risk_score"].max()


def test_group_summary_p_g_and_counts():
    scores = build_account_scores(_ear([0.1, 0.2, 0.5, 0.7], [0.0] * 4, [1.0] * 4, [1e5] * 4), CUTOFFS, K)
    g = group_summary(scores)
    dist = g[g["group_level"] == "district"].set_index("district_code")
    assert dist.loc[501, "p_g"] == pytest.approx(0.3)   # accounts 0 and 2
    assert dist.loc[502, "p_g"] == pytest.approx(0.45)  # accounts 1 and 3
    counts = dist[[f"{c}_count" for c in (*PRIORITY_CLASSES, UNSCORED_CLASS)]].sum(axis=1)
    assert (counts == dist["account_count"]).all()


def test_stressed_balance_capture():
    y = np.array([1, 0, 1, 0])
    bal = np.array([100.0, 50.0, 300.0, 10.0])
    ranking = np.array([0.1, 0.9, 0.8, 0.2])
    assert stressed_balance_capture(y, bal, ranking, 0.5) == pytest.approx(300.0 / 400.0)


def test_capture_splits_ties_neutrally():
    # Rows 1 and 2 tie at the cut-off (top 2 of 4): the tie contributes half of each.
    y = np.array([1, 1, 0, 0])
    bal = np.array([100.0, 60.0, 40.0, 10.0])
    ranking = np.array([0.9, 0.5, 0.5, 0.1])
    expected = (100.0 + 0.5 * 60.0) / 160.0
    assert stressed_balance_capture(y, bal, ranking, 0.5) == pytest.approx(expected)
    # Reordering rows must not change the result.
    perm = np.array([2, 0, 3, 1])
    assert stressed_balance_capture(y[perm], bal[perm], ranking[perm], 0.5) == pytest.approx(expected)


def test_class_matches_the_published_rounded_score():
    # Raw score 15.99996 is published as 16.0 and must be classed Medium, not Low.
    bal = 1e5
    p = 0.1599996
    scores = build_account_scores(_ear([p], [0.0], [1.0], [bal]), CUTOFFS, K)
    assert scores.loc[0, "risk_score"] == 16.0
    assert scores.loc[0, "priority_class"] == "Medium"


def test_labelled_test_frame_keys_by_account_and_rejects_bad_input():
    test = pd.DataFrame({"account number": ["A1", "A2"], "asset class": ["NPA", "Standard"]})
    lab = labelled_test_frame(test, {"m": [0.9, 0.1], "_features": ["x"]})
    assert lab["y_stress"].tolist() == [1, 0]
    assert lab["m"].tolist() == [0.9, 0.1]
    assert lab["account_ref"].str.fullmatch(r"[0-9a-f]{16}").all()
    with pytest.raises(ValueError, match="2 test rows"):
        labelled_test_frame(test, {"m": [0.9]})
    with pytest.raises(ValueError, match="not unique"):
        labelled_test_frame(test.assign(**{"account number": ["A1", "A1"]}), {})


def test_stress_view_uses_downside_bound_and_same_bands():
    ear = _ear([0.30, 0.10], [0.0, 0.0], [1.0, 1.0], [1e5, 1e5])
    ear["shortfall_high_risk"] = [0.80, 0.0]  # production at the bottom of the range for account 0
    scores = build_account_scores(ear, CUTOFFS, K).sort_values("account_ref").reset_index(drop=True)
    a, b = scores.iloc[0], scores.iloc[1]
    assert a["risk_score"] == pytest.approx(30.0)
    assert a["risk_score_high"] == pytest.approx(54.0)          # 30 + 100 x 0.30 x 0.80
    assert a["stress_view_points_added"] == pytest.approx(24.0)
    assert (a["priority_class"], a["stress_view_class"]) == ("Medium", "Critical")
    assert b["stress_view_points_added"] == 0.0 and b["stress_view_class"] == b["priority_class"]


def test_group_summary_has_stress_view_totals():
    ear = _ear([0.30, 0.10, 0.5, 0.2], [0.0] * 4, [1.0] * 4, [1e5] * 4)
    ear["shortfall_high_risk"] = [0.8, 0.0, 0.0, 0.0]
    ear["net_ear_high"] = ear["balance_outstanding"] * np.minimum(1, ear["p_stress_m6"] + K * ear["shortfall_high_risk"])
    g = group_summary(build_account_scores(ear, CUTOFFS, K))
    d501 = g[(g["group_level"] == "district") & (g["district_code"] == 501)].iloc[0]  # accounts 0 and 2
    assert d501["net_ear_stress_view"] == pytest.approx(1e5 * 0.54 + 1e5 * 0.5)
    assert d501["stress_view_critical_count"] == 2
    assert d501["Critical_count"] == 1


# --- Full pipeline ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    out = tmp_path_factory.mktemp("r5")
    with pytest.MonkeyPatch.context() as mp:  # module scope: the autouse key fixture is not active yet
        mp.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
        res = run(output_dir=out)
    return res, out


def test_pipeline_reproduces_committed_results(pipeline):
    _, out = pipeline
    for name in ("risk_summary_by_group_v1.csv", "risk_score_evaluation_v1.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(RESULTS_DIR / name), rtol=1e-9)
    # account_ref depends on the pseudonym key; compare everything else.
    fresh = pd.read_csv(out / "risk_scores_by_account_v1.csv").drop(columns=["account_ref"])
    committed = pd.read_csv(RESULTS_DIR / "risk_scores_by_account_v1.csv").drop(columns=["account_ref"])
    pd.testing.assert_frame_equal(fresh, committed, rtol=1e-9)
    assert json.loads((out / "risk_score_config_v1.json").read_text()) == json.loads((RESULTS_DIR / "risk_score_config_v1.json").read_text())


def test_pipeline_scores_every_account_within_range(pipeline):
    res, _ = pipeline
    s = res.scores
    assert len(s) == len(pd.read_csv(TEST_PATH))
    assert s["risk_score"].between(0, 100).all()
    assert (s["risk_score_low"] <= s["risk_score"] + 1e-6).all() and (s["risk_score"] <= s["risk_score_high"] + 1e-6).all()
    assert set(s["priority_class"]) <= {*PRIORITY_CLASSES, UNSCORED_CLASS}
    assert sorted(s["priority_rank"]) == list(range(1, len(s) + 1))
    # Stress view can only add risk, so its class is never below the normal class.
    order = {c: i for i, c in enumerate(PRIORITY_CLASSES)}
    assert (s["stress_view_points_added"] >= 0).all()
    assert (s["stress_view_class"].map(order) >= s["priority_class"].map(order)).all()


def test_pipeline_outputs_hold_no_identifiers(pipeline):
    res, out = pipeline
    forbidden = {"customer ID", "customer name", "borrowers address", "account number", "pincode"}
    for frame in (res.scores, res.groups):
        assert not set(frame.columns) & forbidden
    raw = set(pd.read_csv(TEST_PATH)["account number"].astype(str).str.strip())
    text = (out / "risk_scores_by_account_v1.csv").read_text(encoding="utf-8")
    assert not any(acc in text for acc in raw)


def test_pipeline_bands_use_training_labels_only(pipeline):
    res, _ = pipeline
    train = pd.read_csv(TRAIN_PATH)
    rate = train["asset class"].isin(["SMA 2", "NPA"]).mean()
    assert res.config["priority_bands"]["training_stress_rate"] == pytest.approx(rate, abs=1e-6)


def test_pipeline_reports_every_comparison(pipeline):
    res, _ = pipeline
    names = set(res.evaluation["ranking"])
    assert {"R5_risk_score", "R5_priority_rank_net_ear_inr", "R5_stress_view_score", "p_stress_m6_only", "fixed_weight_rule",
            "shuffled_label_control", "trained_logistic_calibrated", "trained_gradient_boosted"} <= names
    assert res.evaluation["roc_auc"].between(0, 1).all()
    assert "balance outstanding" not in res.config["comparison_model_features"]
