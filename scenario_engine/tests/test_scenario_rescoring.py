"""Tests for C5 scenario re-scoring (Issue #93)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scenario_engine import scenario_rescoring as c5

OUT = Path(c5.__file__).resolve().parent
STRESS = ["C2_DRY_KHARIF", "C2_HEAT_STRESS", "C2_COMPOUND_DRY_HEAT"]


def test_signs_come_from_the_generator_rules():
    signs = c5.documented_signs()
    assert signs["wx_kharif__rain_sum_z"] == -1
    assert signs["wx_kharif__longest_dry_z"] == 1
    assert signs["wx_kharif__tmax_mean_z"] == 1
    assert signs["wx_kharif__hot_days_z"] == 1
    assert signs["wx_kharif__max_5day_rain_z"] == 1
    assert signs["yield_anomaly_zscore"] == -1


def test_conflicting_rules_are_rejected(tmp_path):
    cfg = json.loads(c5.GENERATOR_CONFIG.read_text(encoding="utf-8"))
    cfg["crop_weather_stress_rules"]["maize"]["weights"]["kharif__rain_sum"] = 0.4  # others are negative
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        c5.documented_signs(path)


def _frame():
    return pd.DataFrame({
        "wx_kharif__rain_sum_z": [-2.0, 0.5, np.nan],
        "wx_kharif__longest_dry_z": [2.0, 0.0, 1.0],
        "wx_kharif__max_5day_rain_z": [0.0, 0.0, 0.0],
        "wx_kharif__tmax_mean_z": [0.0, 0.0, 0.0],
        "wx_kharif__hot_days_z": [0.0, 0.0, 0.0],
        "yield_anomaly_zscore": [1.0, -3.0, 0.5],
    })


def test_scenario_is_never_milder_and_keeps_missing_values():
    row = pd.Series({"rainfall_anomaly_z": -1.2, "dry_spell_anomaly_z": 1.3, "extreme_rain_anomaly_z": 0.0,
                     "temperature_anomaly_z": 0.0, "hot_days_anomaly_z": 0.0})
    out = c5.apply_scenario(_frame(), row)
    assert out["wx_kharif__rain_sum_z"].iloc[0] == -2.0      # already drier: unchanged
    assert out["wx_kharif__rain_sum_z"].iloc[1] == -1.2      # pushed to the target
    assert np.isnan(out["wx_kharif__rain_sum_z"].iloc[2])    # missing stays missing
    assert out["wx_kharif__longest_dry_z"].tolist() == [2.0, 1.3, 1.3]
    assert out["yield_anomaly_zscore"].tolist() == [1.0, -3.0, 0.5]  # no yield link by default


def test_baseline_scenario_changes_nothing_and_yield_link_is_explicit():
    zero = pd.Series({d: 0.0 for d in c5.DIM_FEATURE})
    pd.testing.assert_frame_equal(c5.apply_scenario(_frame(), zero, yield_link_z=-1.28), _frame())
    dry = pd.Series({**{d: 0.0 for d in c5.DIM_FEATURE}, "dry_spell_anomaly_z": 1.3})
    out = c5.apply_scenario(_frame(), dry, yield_link_z=-1.28)
    assert out["yield_anomaly_zscore"].tolist() == [-1.28, -3.0, -1.28]


def test_constrained_model_is_monotone_in_documented_directions():
    X_tr, X_te, y_tr, *_rest, feats = c5.load_matrices()
    signs = c5.documented_signs()
    model = c5.make_model(feats, signs).fit(X_tr, y_tr)
    sample = X_te.head(50)
    for feat, sign in signs.items():
        lo, hi = sample.copy(), sample.copy()
        lo[feat], hi[feat] = -2.0, 2.0
        diff = model.predict_proba(hi)[:, 1] - model.predict_proba(lo)[:, 1]
        assert (sign * diff >= -1e-9).all(), feat


@pytest.fixture(scope="module")
def committed():
    return (pd.read_csv(OUT / "scenario_stress_by_account_c5_v1.csv"),
            pd.read_csv(OUT / "scenario_stress_summary_c5_v1.csv").set_index("scenario_id"))


def test_committed_baseline_reproduces_m6_and_stress_scenarios_never_lower_p(committed):
    acc, summ = committed
    np.testing.assert_allclose(acc["p_s__C2_BASELINE"], acc["p_m6"], atol=1e-6)
    for sid in STRESS:
        assert (acc[f"p_s__{sid}"] >= acc["p_m6"] - 1e-6).all(), sid
        assert summ.loc[sid, "wrong_direction_c5"] == 0.0
        # Mean R5 score cannot fall: score = 100 r min(1, p + k s) is non-decreasing in p.
        assert summ.loc[sid, "mean_p_s"] >= summ.loc[sid, "mean_p_m6"]
    # Scenarios with no anomaly dimensions leave every account unchanged.
    for sid in ("C2_BASELINE", "C2_CYCLONE"):
        np.testing.assert_allclose(acc[f"p_s__{sid}"], acc["p_m6"], atol=1e-6)
        assert summ.loc[sid, "share_up"] == 0.0 and summ.loc[sid, "share_down"] == 0.0


def test_committed_weighted_view_and_no_identifiers(committed):
    acc, summ = committed
    weighted = sum(summ.loc[sid, "weight"] * acc[f"p_s__{sid}"] for sid in summ.index)
    np.testing.assert_allclose(acc["p_s__weighted"], weighted, atol=1e-5)
    forbidden = {"account number", "customer ID", "customer name", "borrowers address", "pincode", "account_ref"}
    assert not forbidden & set(acc.columns)


def test_pipeline_invariants_on_a_fresh_run(tmp_path):
    """Invariants that must hold for any valid input data (CLAUDE.md 6.2), on a fresh run."""
    res = c5.run(out_dir=tmp_path)
    acc, summ = res["account"], res["summary"].set_index("scenario_id")
    np.testing.assert_allclose(acc["p_s__C2_BASELINE"], acc["p_m6"], atol=1e-12)
    for sid in STRESS:
        assert (acc[f"p_s__{sid}"] >= acc["p_m6"] - 1e-12).all(), sid
        assert summ.loc[sid, "wrong_direction_c5"] == 0.0
    assert acc.filter(like="p_s__").apply(lambda c: c.between(0, 1)).all().all()
    weighted = sum(summ.loc[sid, "weight"] * acc[f"p_s__{sid}"] for sid in summ.index)
    np.testing.assert_allclose(acc["p_s__weighted"], weighted, atol=1e-5)  # summary weights are rounded to 6 dp


def test_pipeline_reproduces_committed_outputs(tmp_path):
    """Deliberate fixed-dataset-version check: the committed v1 outputs (v7 data, #72 FE v1).

    Exact only with the xgboost version that produced them (recorded in the model JSON);
    with any other version the invariant test above still runs.
    """
    import xgboost

    recorded = json.loads((OUT / "scenario_stress_model_c5_v1.json").read_text())["xgboost_version"]
    if xgboost.__version__ != recorded:
        pytest.skip(f"committed outputs were generated with xgboost {recorded}, found {xgboost.__version__}")
    res = c5.run(out_dir=tmp_path)
    for name in ("scenario_stress_by_account_c5_v1.csv", "scenario_stress_by_group_c5_v1.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / name), pd.read_csv(OUT / name))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "scenario_stress_summary_c5_v1.csv"),
                                  pd.read_csv(OUT / "scenario_stress_summary_c5_v1.csv"))
    assert res["metrics"]["constraints"] == c5.documented_signs()
    # The M6-direct check needs the git-ignored M6 model; when it is available and verified,
    # it must match the committed check file, and it is never written as blanks.
    check = tmp_path / c5.M6_CHECK_FILE
    if check.exists():
        pd.testing.assert_frame_equal(pd.read_csv(check), pd.read_csv(OUT / c5.M6_CHECK_FILE))
    committed_check = pd.read_csv(OUT / c5.M6_CHECK_FILE).set_index("scenario_id")
    stress = ["C2_DRY_KHARIF", "C2_HEAVY_RAIN_FLOOD", "C2_HEAT_STRESS", "C2_COMPOUND_DRY_HEAT"]
    assert committed_check.loc[stress].notna().all().all()  # the evidence behind the README table


def test_yield_link_cannot_overwrite_the_default_outputs():
    with pytest.raises(ValueError, match="own --outdir"):
        c5.run(out_dir=c5.OUT_DIR, yield_link_z=-1.28)


def test_matrix_order_and_crop_coverage_are_checked():
    raw = pd.read_csv(c5.TEST_PORTFOLIO)
    shuffled = raw.sample(frac=1.0, random_state=0).reset_index(drop=True)
    with pytest.raises(ValueError, match="row order"):
        c5.load_matrices(shuffled)
    with pytest.raises(ValueError, match="No generator weather rule"):
        c5.check_crop_coverage(pd.Series(["rice", "quinoa"]))


def test_unverified_m6_model_is_not_used(monkeypatch, tmp_path):
    import joblib
    from sklearn.dummy import DummyClassifier

    X_tr, X_te, y_tr, *_ = c5.load_matrices()
    monkeypatch.setattr(c5, "M6_MODEL", tmp_path / "missing.joblib")
    assert c5.load_verified_m6(X_te, np.zeros(len(X_te))) is None          # missing file
    path = tmp_path / "three_class.joblib"
    joblib.dump(DummyClassifier().fit(np.zeros((6, 1)), [0, 1, 2, 0, 1, 2]), path)
    monkeypatch.setattr(c5, "M6_MODEL", path)
    assert c5.load_verified_m6(X_te, np.zeros(len(X_te))) is None          # incompatible: skipped, no crash
    path2 = tmp_path / "garbage.joblib"
    path2.write_bytes(b"not a pickle")
    monkeypatch.setattr(c5, "M6_MODEL", path2)
    assert c5.load_verified_m6(X_te, np.zeros(len(X_te))) is None          # unreadable: skipped


def test_logit_shift_properties():
    p = np.array([0.03, 0.30, 0.90])
    q_obs = np.array([0.45, 0.45, 0.45])
    np.testing.assert_allclose(c5.logit_shift(p, q_obs, q_obs), p)        # no change -> exactly p
    up = c5.logit_shift(p, q_obs, np.full(3, 0.55))
    assert (up > p).all() and (up < 1).all()
    assert up[0] < 0.05                                                    # proportionate for a low-risk account
    assert (c5.logit_shift(p, q_obs, np.full(3, 0.35)) < p).all()


def test_agreement_excludes_unchanged_accounts():
    dg = np.array([1.0, 1.0, 1.0, -1.0])
    dp = np.array([0.1, 0.0, -0.1, 0.0])
    moved = np.abs(dg) > 0
    assert c5._agreement(dp, dg, moved) == 0.5      # of the 2 moved by both, 1 agrees
    assert c5._unresponsive(dp, moved) == 0.5
    assert c5._wrong(dp, dg, moved) == 0.25
