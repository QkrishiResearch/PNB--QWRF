import pandas as pd
import pytest

from scenario_engine.insurance_scenarios import (
    VALID_STATUSES,
    INSURANCE_SCENARIOS,
    validate_insurance_data,
    classify_coverage,
    build_insurance_scenarios,
    build_coverage_group_table,
    COVERAGE_GROUP_TREATMENT,
)


@pytest.fixture
def insurance_data():
    return pd.DataFrame([
        {
            "crop_insurance_available": "Y",
            "insurance_status": "insured_active",
            "insurance_30day_window_applied": True,
            "insurance_data_source": "synthetic",
        },
        {
            "crop_insurance_available": "Y",
            "insurance_status": "expiring_within_30_days",
            "insurance_30day_window_applied": True,
            "insurance_data_source": "synthetic",
        },
        {
            "crop_insurance_available": "Y",
            "insurance_status": "pending",
            "insurance_30day_window_applied": True,
            "insurance_data_source": "synthetic",
        },
        {
            "crop_insurance_available": "Y",
            "insurance_status": "expired",
            "insurance_30day_window_applied": True,
            "insurance_data_source": "synthetic",
        },
        {
            "crop_insurance_available": "N",
            "insurance_status": "uninsured",
            "insurance_30day_window_applied": True,
            "insurance_data_source": "synthetic",
        },
    ])


def test_all_five_r2_statuses_are_supported():
    assert VALID_STATUSES == {
        "insured_active",
        "expiring_within_30_days",
        "pending",
        "expired",
        "uninsured",
    }


def test_all_five_statuses_map_to_expected_groups():
    assert classify_coverage("insured_active") == "active"
    assert classify_coverage("expiring_within_30_days") == "expiring"
    assert classify_coverage("pending") == "pending"
    assert classify_coverage("expired") == "no_active_coverage"
    assert classify_coverage("uninsured") == "no_active_coverage"


def test_expired_and_uninsured_remain_distinct_in_input(insurance_data):
    result = validate_insurance_data(insurance_data)

    counts = result["insurance_status"].value_counts().to_dict()

    assert counts["expired"] == 1
    assert counts["uninsured"] == 1


def test_scenario_weights_sum_to_one():
    total = sum(scenario["weight"] for scenario in INSURANCE_SCENARIOS)

    assert total == pytest.approx(1.0)


def test_scenario_weights_are_marked_as_experimental():
    assert all(
        scenario["assumption_type"] == "experimental_design_parameter"
        for scenario in INSURANCE_SCENARIOS
    )


def test_payout_and_delay_are_not_claimed_as_observed(insurance_data):
    result = build_insurance_scenarios(insurance_data)

    assert result["payout_rate"].isna().all()
    assert result["payout_amount"].isna().all()
    assert not result["delay_is_observed"].any()
    assert not result["payout_is_observed"].any()


def test_unknown_status_rejected(insurance_data):
    insurance_data.loc[0, "insurance_status"] = "unknown_status"

    with pytest.raises(ValueError, match="Unknown insurance statuses"):
        validate_insurance_data(insurance_data)


def test_missing_required_column_rejected(insurance_data):
    insurance_data = insurance_data.drop(
        columns=["insurance_data_source"]
    )

    with pytest.raises(ValueError, match="Missing required insurance columns"):
        validate_insurance_data(insurance_data)


def test_missing_required_value_rejected(insurance_data):
    insurance_data.loc[0, "insurance_status"] = None

    with pytest.raises(ValueError, match="values are missing"):
        validate_insurance_data(insurance_data)


def test_invalid_availability_rejected(insurance_data):
    insurance_data.loc[0, "crop_insurance_available"] = "M"

    with pytest.raises(ValueError, match="availability"):
        validate_insurance_data(insurance_data)


def test_invalid_provenance_rejected(insurance_data):
    insurance_data.loc[0, "insurance_data_source"] = "unknown"

    with pytest.raises(ValueError, match="provenance"):
        validate_insurance_data(insurance_data)


def test_empty_input_rejected(insurance_data):
    empty = insurance_data.iloc[0:0].copy()

    with pytest.raises(ValueError, match="empty"):
        validate_insurance_data(empty)


def test_output_contains_no_account_references(insurance_data):
    result = build_insurance_scenarios(insurance_data)

    assert "account_ref" not in result.columns


def test_scenarios_are_outcomes_not_coverage_statuses():
    ids = {scenario["scenario_id"] for scenario in INSURANCE_SCENARIOS}
    assert ids == {"C3_PAYOUT_AS_COVERED", "C3_PAYOUT_DELAYED", "C3_CLAIM_EXCLUDED"}
    assert all("coverage_group" not in scenario for scenario in INSURANCE_SCENARIOS)


def test_coverage_groups_are_counted_not_weighted(insurance_data):
    table = build_coverage_group_table(insurance_data).set_index("coverage_group")
    assert "weight" not in table.columns
    assert table.loc["active", "record_count"] == 1
    assert table.loc["expiring", "record_count"] == 1
    assert table.loc["pending", "record_count"] == 1
    assert table.loc["no_active_coverage", "record_count"] == 2
    assert table["record_count"].sum() == len(insurance_data)
    assert set(table.index) == set(COVERAGE_GROUP_TREATMENT)
    assert "account_ref" not in table.columns


def test_uncovered_groups_never_receive_a_payout():
    assert "no_payout" in COVERAGE_GROUP_TREATMENT["no_active_coverage"]
    assert "no_payout" in COVERAGE_GROUP_TREATMENT["pending"]


# --- Reproducible C3 run (no dependency on git-ignored R2 outputs) ------------------

def test_main_runs_r2_on_v7_portfolio_and_matches_committed_outputs(tmp_path, monkeypatch):
    """C3 reproduces from a clean checkout and the committed files carry no account refs."""
    from pathlib import Path

    import scenario_engine.insurance_scenarios as c3

    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
    root = Path(c3.__file__).resolve().parent.parent
    data = c3.load_r2_classification(root, None, c3.DEFAULT_PORTFOLIO)
    groups = c3.build_coverage_group_table(data)
    scenarios = c3.build_insurance_scenarios(data)

    committed_dir = Path(c3.__file__).resolve().parent
    committed_groups = pd.read_csv(committed_dir / "insurance_coverage_groups_c3_v1.csv")
    committed_scen = pd.read_csv(committed_dir / "insurance_scenarios_c3_v1.csv")
    # Compare through a CSV round trip, as main() writes them (None -> NaN).
    groups.to_csv(tmp_path / "g.csv", index=False)
    scenarios.to_csv(tmp_path / "s.csv", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "g.csv"), committed_groups)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "s.csv"), committed_scen)
    for frame in (committed_groups, committed_scen):
        assert "account_ref" not in frame.columns
        assert "account number" not in frame.columns
    assert int(committed_groups["record_count"].sum()) == len(data)


def test_main_accepts_an_existing_r2_file(tmp_path, insurance_data):
    import scenario_engine.insurance_scenarios as c3

    path = tmp_path / "r2.csv"
    insurance_data.to_csv(path, index=False)
    data = c3.load_r2_classification(tmp_path, path, c3.DEFAULT_PORTFOLIO)
    assert len(data) == len(insurance_data)
