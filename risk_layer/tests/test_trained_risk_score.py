import json
import os

import pandas as pd
import pytest

from risk_layer.trained_risk_score import (
    aggregate_risk_by_group,
    build_features,
    fit_priority_thresholds,
    priority_class,
    run_risk_pipeline,
    score_accounts,
    temporal_split,
    train_and_compare,
    validate_scenario_weights,
    verify_account_alignment,
)


def _frame():
    return pd.DataFrame({
        "year": [2015, 2016, 2017, 2018, 2019],
        "asset class": ["Standard", "SMA 2", "NPA", "Standard", "NPA"],
        "district": ["A", "A", "B", "A", "B"],
        "district_code": [1, 1, 2, 1, 2],
        "agri sector": ["Crop Production", "Crop Production", "Dairy & Animal Husbandry", "Crop Production", "Dairy & Animal Husbandry"],
        "balance outstanding": [100000, 200000, 150000, 120000, 180000],
        "sanction amount": [150000, 250000, 200000, 170000, 220000],
        "rate of interest": [9.0, 10.5, 11.0, 9.5, 10.0],
        "crop_insurance_available": ["Y", "N", "N", "Y", "N"],
        "insurance_start_date": ["2015-01-01", "", "", "2018-01-01", ""],
        "insurance_end_date": ["2015-12-31", "", "", "2018-12-31", ""],
        "reporting_date": ["2015-10-31", "2016-10-31", "2017-10-31", "2018-10-31", "2019-10-31"],
        "account number": ["1001", "1002", "1003", "1004", "1005"],
    })


def test_temporal_split_integrity():
    train, test = temporal_split(_frame())
    assert set(train["year"]) == {2015, 2016, 2017}
    assert set(test["year"]) == {2018, 2019}
    assert set(train["year"]).isdisjoint(set(test["year"]))


def test_account_alignment_requires_explicit_identifier():
    source = pd.DataFrame({"source_row_id": ["r1", "r2"]})
    upstream = pd.DataFrame({"source_row_id": ["r2", "r1"]})
    result = verify_account_alignment(source, upstream)
    assert result["passed"]

    with pytest.raises(ValueError, match="Unsafe account alignment"):
        verify_account_alignment(pd.DataFrame({"asset class": ["A"]}), pd.DataFrame({"asset class": ["A"]}))

    with pytest.raises(ValueError, match="not correspond"):
        verify_account_alignment(
            pd.DataFrame({"source_row_id": ["r1"]}),
            pd.DataFrame({"source_row_id": ["r2"]}),
        )


def test_scenario_weights_validation():
    assert validate_scenario_weights([0.25, 0.75])
    with pytest.raises(ValueError, match="sum to one"):
        validate_scenario_weights([0.2, 0.2])


def test_priority_classes_and_score_thresholds():
    thresholds = fit_priority_thresholds([0.1, 0.2, 0.3, 0.4, 0.8])
    assert priority_class(0.05, thresholds) in {"Low", "Medium", "High", "Critical"}
    assert set(thresholds) == {"Low_max", "Medium_max", "High_max"}
    # bounds
    for p in [0.0, 0.1, 0.5, 0.9, 1.0]:
        assert priority_class(p, thresholds) in {"Low", "Medium", "High", "Critical"}


def test_group_aggregation():
    scores = pd.DataFrame({
        "account_ref": ["a", "b"],
        "district": ["A", "A"],
        "exposure": [100.0, 300.0],
        "model_stress_score": [20.0, 40.0],
        "predicted_stress_probability": [0.2, 0.4],
    })
    summary = aggregate_risk_by_group(scores, ["district"])
    assert summary.iloc[0]["account_count"] == 2
    assert summary.iloc[0]["total_exposure"] == 400.0
    assert summary.iloc[0]["average_model_stress_score"] == 30.0
    assert summary.iloc[0]["p_g"] == pytest.approx(0.3)


def test_build_features_excludes_identifiers_and_leakage():
    frame = _frame()
    frame["days_past_due"] = [0, 70, 120, 0, 95]
    frame["overdue amount"] = [0, 1000, 2000, 0, 1500]
    frame["npa_flag"] = [0, 0, 1, 0, 1]
    frame["pincode"] = ["500001"] * len(frame)
    features, names = build_features(frame)
    forbidden = {"account number", "customer name", "borrowers address", "pincode", "asset class",
                 "days_past_due", "overdue amount", "npa_flag", "reporting_date", "snapshot_year", "split", "y_stress"}
    assert not (set(names) & forbidden)
    assert "district_code" in names or "district" in names
    assert "insurance_gap" in names


def test_train_and_compare_returns_baselines_and_metrics():
    # small synthetic but structured frame
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        for i in range(40):
            stress = 1 if (i % 3 == 0 or (year >= 2018 and i % 2 == 0)) else 0
            rows.append({
                "year": year,
                "asset class": "NPA" if stress else "Standard",
                "district_code": 1 if i % 2 == 0 else 2,
                "agri sector": "Crop Production" if i % 2 == 0 else "Poultry",
                "balance outstanding": 100000 + i * 1000 + (50000 if stress else 0),
                "sanction amount": 150000 + i * 1000,
                "rate of interest": 9.0 + (i % 5) + (1.5 if stress else 0),
                "crop_insurance_available": "N" if stress else "Y",
                "insurance_start_date": "" if stress else f"{year}-01-01",
                "insurance_end_date": "" if stress else f"{year}-12-31",
                "reporting_date": f"{year}-10-31",
            })
    df = pd.DataFrame(rows)
    train, test = temporal_split(df)
    res = train_and_compare(train, test)
    assert "logistic" in res and "gradient_boosted" in res
    assert "fixed_weight_baseline" in res
    assert "shuffled_label_control" in res
    for name in ["logistic", "gradient_boosted", "fixed_weight_baseline", "shuffled_label_control"]:
        m = res[name]["metrics"]
        assert 0 <= m["brier_score"] <= 1
        assert m["log_loss"] >= 0
        assert "confusion_matrix" in m
        assert "pr_auc" in m


def test_run_risk_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        for i in range(30):
            stress = 1 if (i % 4 == 0) else 0
            rows.append({
                "snapshot_year": year,
                "reporting_date": f"{year}-10-31",
                "asset class": "SMA 2" if stress else "Standard",
                "district": "D1" if i % 2 == 0 else "D2",
                "district_code": 501 if i % 2 == 0 else 502,
                "agri sector": "Crop Production",
                "balance outstanding": 100000 + i * 100,
                "sanction amount": 150000,
                "rate of interest": 10.0,
                "crop_insurance_available": "N" if stress else "Y",
                "insurance_start_date": "" if stress else f"{year}-01-01",
                "insurance_end_date": "" if stress else f"{year}-12-31",
                "account number": f"ACC{year}{i:03d}",
            })
    df = pd.DataFrame(rows)
    train = df[df["snapshot_year"].isin([2015, 2016, 2017])]
    test = df[df["snapshot_year"].isin([2018, 2019])]
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    out = tmp_path / "out"
    result = run_risk_pipeline(train_path, test_path, output_dir=out)

    scores = pd.read_csv(out / "comparison_model_scores_by_account_v1.csv")
    assert len(scores) == len(test)
    assert scores["model_stress_score"].between(0, 100).all()
    assert set(scores["priority_class"]).issubset({"Low", "Medium", "High", "Critical"})
    assert "account_ref" in scores.columns
    assert "predicted_stress_probability" in scores.columns
    # no PII
    forbidden = {"account number", "customer name", "borrowers address", "pincode"}
    assert not (forbidden & set(scores.columns))
    assert (out / "comparison_model_config_v1.json").exists()
    assert (out / "comparison_model_metrics_v1.json").exists()
    assert (out / "comparison_model_summary_by_group_v1.csv").exists()
    assert (out / "comparison_model_baseline_comparison_v1.csv").exists()
    config = json.loads((out / "comparison_model_config_v1.json").read_text())
    assert config["training_years"] == [2015, 2016, 2017]
    assert config["test_years"] == [2018, 2019]
    assert "p_s is unavailable" in " ".join(config["limitations"]).lower() or any("p_s" in x for x in config["limitations"])


def test_run_risk_pipeline_rejects_bad_split(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    train = pd.DataFrame({"snapshot_year":[2018], "asset class":["Standard"], "district_code":[1], "account number":["A1"]})
    test = pd.DataFrame({"snapshot_year":[2019], "asset class":["Standard"], "district_code":[1], "account number":["A2"]})
    tp = tmp_path / "t.csv"; ep = tmp_path / "e.csv"
    train.to_csv(tp, index=False); test.to_csv(ep, index=False)
    with pytest.raises(ValueError, match="outside the 2015-2017 / 2018-2019 convention"):
        run_risk_pipeline(tp, ep, output_dir=tmp_path / "out")


def test_exposure_join_influences_features_and_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    # Build small train/test where exposure is the main separating signal.
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        for i in range(40):
            stress = 1 if i < 20 else 0
            rows.append({
                "snapshot_year": year,
                "reporting_date": f"{year}-10-31",
                "asset class": "NPA" if stress else "Standard",
                "district_code": 1,
                "agri sector": "Crop Production",
                "balance outstanding": 900000 if stress else 10000,
                "sanction amount": 900000 if stress else 10000,
                "rate of interest": 10.0,
                "crop_insurance_available": "Y",
                "insurance_start_date": f"{year}-01-01",
                "insurance_end_date": f"{year}-12-31",
                "account number": f"ACC{year}{i:03d}",
            })
    df = pd.DataFrame(rows)
    train = df[df["snapshot_year"].isin([2015,2016,2017])]
    test = df[df["snapshot_year"].isin([2018,2019])]
    train_path = tmp_path / "train.csv"; test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False); test.to_csv(test_path, index=False)

    # R1 exposure export keyed by account_ref
    from risk_layer.trained_risk_score import pseudonymise_account
    exposure = pd.DataFrame({
        "account_ref": pd.concat([train["account number"], test["account number"]]).map(pseudonymise_account),
        "district": "D1",
        "agri sector": "Crop Production",
        "branch ID": "B1",
        "exposure_balance_outstanding": pd.concat([train["balance outstanding"], test["balance outstanding"]]).astype(float).values,
    })
    exposure_path = tmp_path / "exposure_by_account_v1.csv"
    exposure.to_csv(exposure_path, index=False)

    out = tmp_path / "out"
    result = run_risk_pipeline(train_path, test_path, exposure_path=exposure_path, output_dir=out)
    assert "outstanding_exposure" in result["features"]
    scores = result["account_scores"]
    assert scores["exposure"].notna().all()
    # high exposure accounts should have higher mean risk
    hi = scores[scores["exposure"] > 500000]["predicted_stress_probability"].mean()
    lo = scores[scores["exposure"] <= 500000]["predicted_stress_probability"].mean()
    assert hi > lo


def test_exposure_join_rejects_unmatched_accounts(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        for i in range(10):
            rows.append({
                "snapshot_year": year, "reporting_date": f"{year}-10-31", "asset class": "Standard",
                "district_code": 1, "agri sector": "Crop Production", "balance outstanding": 100000,
                "sanction amount": 150000, "rate of interest": 10.0, "crop_insurance_available": "Y",
                "insurance_start_date": f"{year}-01-01", "insurance_end_date": f"{year}-12-31",
                "account number": f"ACC{year}{i:03d}",
            })
    df = pd.DataFrame(rows)
    train = df[df["snapshot_year"].isin([2015,2016,2017])]
    test = df[df["snapshot_year"].isin([2018,2019])]
    tp = tmp_path / "t.csv"; ep = tmp_path / "e.csv"; xp = tmp_path / "x.csv"
    train.to_csv(tp, index=False); test.to_csv(ep, index=False)
    # wrong refs
    pd.DataFrame({"account_ref":["deadbeef"], "exposure_balance_outstanding":[1.0]}).to_csv(xp, index=False)
    with pytest.raises(ValueError, match="unmatched account_ref"):
        run_risk_pipeline(tp, ep, exposure_path=xp, output_dir=tmp_path / "out")


def test_exposure_join_rejects_duplicate_refs(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        rows.append({
            "snapshot_year": year, "reporting_date": f"{year}-10-31", "asset class": "Standard",
            "district_code": 1, "agri sector": "Crop Production", "balance outstanding": 100000,
            "sanction amount": 150000, "rate of interest": 10.0, "crop_insurance_available": "Y",
            "insurance_start_date": f"{year}-01-01", "insurance_end_date": f"{year}-12-31",
            "account number": f"ACC{year}001",
        })
    df = pd.DataFrame(rows)
    train = df[df["snapshot_year"].isin([2015,2016,2017])].copy()
    test = df[df["snapshot_year"].isin([2018,2019])].copy()
    # make test duplicate
    test = pd.concat([test, test.iloc[[0]]], ignore_index=True)
    tp = tmp_path / "t.csv"; ep = tmp_path / "e.csv"
    train.to_csv(tp, index=False); test.to_csv(ep, index=False)
    with pytest.raises(ValueError, match="account_ref values are duplicated"):
        run_risk_pipeline(tp, ep, output_dir=tmp_path / "out")


def test_contributions_are_meaningful_not_empty():
    # use small frame and score_accounts directly
    import os, json
    os.environ["QWRF_PSEUDONYM_KEY"] = "test-only-key-0123456789abcdef"
    rows = []
    for year in [2015,2016,2017,2018,2019]:
        for i in range(30):
            stress = i % 3 == 0
            rows.append({
                "year": year,
                "asset class": "NPA" if stress else "Standard",
                "district_code": 1 if i%2==0 else 2,
                "agri sector": "Crop Production",
                "balance outstanding": 100000 + i*1000,
                "sanction amount": 150000,
                "rate of interest": 10.0,
                "crop_insurance_available": "N" if stress else "Y",
                "insurance_start_date": "" if stress else f"{year}-01-01",
                "insurance_end_date": "" if stress else f"{year}-12-31",
                "reporting_date": f"{year}-10-31",
                "account number": f"A{year}{i}",
            })
    df = pd.DataFrame(rows)
    train, test = temporal_split(df)
    res = train_and_compare(train, test)
    model = res["logistic"]["model"]
    X_train, _ = build_features(train)
    y_train = train["asset class"].isin(["SMA 2","NPA"]).astype(int)
    model.fit(X_train, y_train)
    # calibrate
    from risk_layer.trained_risk_score import calibrate_model, score_accounts, pseudonymise_account
    cal = calibrate_model(model, X_train, y_train)
    thresholds = {"Low_max": 0.2, "Medium_max": 0.4, "High_max": 0.6}
    test2 = test.copy()
    test2["account_ref"] = test2["account number"].map(pseudonymise_account)
    scored = score_accounts(cal, test2, thresholds)
    assert not (scored["contributions"].astype(str) == '{}').any()
    parsed = json.loads(scored["contributions"].iloc[0])
    assert isinstance(parsed, dict) and len(parsed) > 5
    assert scored["contribution_method"].iloc[0] != "unavailable_unsupported_model"


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------
from risk_layer.trained_risk_score import (  # noqa: E402
    INVALID_INSURANCE_STATUS,
    r2_insurance_status,
    stress_labels,
)


def _ins_row(flag, start, end, reporting="2026-10-31"):
    return pd.Series({
        "crop_insurance_available": flag,
        "insurance_start_date": start,
        "insurance_end_date": end,
        "reporting_date": reporting,
    })


@pytest.mark.parametrize(
    ("flag", "start", "end", "expected"),
    [
        ("Y", "2026-01-01", "2026-10-31", "expired"),            # end on reporting date: R2 says expired
        ("Y", "2026-01-01", "2026-11-20", "expiring_within_30_days"),
        ("Y", "2026-01-01", "2027-06-30", "insured_active"),
        ("Y", "2027-01-01", "2027-06-30", "pending"),
        ("N", "", "", "uninsured"),
        ("Y", "", "2026-12-31", INVALID_INSURANCE_STATUS),      # missing start: not "uninsured"
        ("", "", "", INVALID_INSURANCE_STATUS),                 # blank flag: invalid, as in R2
        ("Y", "2026-12-01", "2026-11-01", INVALID_INSURANCE_STATUS),
    ],
)
def test_insurance_status_matches_r2_rules(flag, start, end, expected):
    assert r2_insurance_status(_ins_row(flag, start, end)) == expected


def test_invalid_insurance_gap_is_missing_not_zero():
    frame = _frame()
    frame.loc[0, "insurance_start_date"] = ""
    features, _ = build_features(frame)
    assert pd.isna(features.loc[0, "insurance_gap"])


def test_missing_labels_raise_instead_of_becoming_non_stress():
    frame = _frame()
    frame.loc[1, "asset class"] = None
    with pytest.raises(ValueError, match="missing asset class"):
        stress_labels(frame)
    with pytest.raises(ValueError, match="y_stress"):
        stress_labels(pd.DataFrame({"y_stress": [1, None]}))


def test_upstream_probability_is_not_a_feature():
    frame = _frame()
    frame["p"] = [0.1, 0.9, 0.8, 0.2, 0.7]
    frame["scenario_adjusted_stress"] = [0.1, 0.9, 0.8, 0.2, 0.7]
    _, names = build_features(frame)
    assert "p" not in names and "scenario_adjusted_stress" not in names


def test_pipeline_reports_shipped_calibrated_model_and_honest_config(tmp_path, monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    rows = []
    for year in [2015, 2016, 2017, 2018, 2019]:
        for i in range(30):
            stress = 1 if i % 4 == 0 else 0
            rows.append({
                "snapshot_year": year, "reporting_date": f"{year}-10-31",
                "asset class": "NPA" if stress else "Standard", "district_code": 501 + i % 2,
                "agri sector": "Crop Production", "balance outstanding": 100000 + i * 100,
                "rate of interest": 10.0 + stress, "crop_insurance_available": "N" if stress else "Y",
                "insurance_start_date": "" if stress else f"{year}-01-01",
                "insurance_end_date": "" if stress else f"{year}-12-31",
                "account number": f"ACC{year}{i:03d}",
            })
    df = pd.DataFrame(rows)
    train_path = tmp_path / "synthetic_training_v5_train.csv"
    test_path = tmp_path / "synthetic_training_v5_test.csv"
    df[df["snapshot_year"] <= 2017].to_csv(train_path, index=False)
    df[df["snapshot_year"] >= 2018].to_csv(test_path, index=False)
    run_risk_pipeline(train_path, test_path, output_dir=tmp_path / "out")
    metrics = json.loads((tmp_path / "out" / "comparison_model_metrics_v1.json").read_text())
    config = json.loads((tmp_path / "out" / "comparison_model_config_v1.json").read_text())
    assert "logistic_calibrated_shipped" in metrics
    assert config["dataset_version"] == "v5"
    assert len(config["input_files"]["train"]["sha256"]) == 64
    assert config["model_selection"]["upstream_issue_72_used_test_set_for_selection"] is True
    assert "test_set_used_for_selection" not in config["model_selection"]
    assert "Relative bands" in config["priority_class_definition"]
