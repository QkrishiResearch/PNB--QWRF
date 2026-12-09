import pandas as pd
import pytest

from scenario_engine.cyclone_scenarios import (
    build_cyclone_exposure,
    add_unmapped_districts,
)


@pytest.fixture
def district_map():
    return pd.DataFrame([
        {
            "event_id": "E1",
            "season": 2018,
            "district_code": 505,
            "district_name": "EAST GODAVARI",
            "rule_tier": "inside",
            "min_distance_km": 0.0,
            "distance_threshold_km": 100.0,
            "max_imd_wind_kt_within": 45.0,
        },
        {
            "event_id": "E2",
            "season": 2019,
            "district_code": 505,
            "district_name": "EAST GODAVARI",
            "rule_tier": "near",
            "min_distance_km": 30.0,
            "distance_threshold_km": 100.0,
            "max_imd_wind_kt_within": None,
        },
        {
            "event_id": "E3",
            "season": 2019,
            "district_code": 510,
            "district_name": "KRISHNA",
            "rule_tier": "near",
            "min_distance_km": 50.0,
            "distance_threshold_km": 100.0,
            "max_imd_wind_kt_within": 60.0,
        },
    ])


def test_district_aggregation(district_map):
    result = build_cyclone_exposure(district_map)

    east = result[result.district_code == 505].iloc[0]

    assert east.mapped_event_count == 2
    assert east.inside_event_count == 1
    assert east.near_event_count == 1
    assert east.minimum_track_distance_km == 0.0
    assert east.maximum_observed_wind_kt == 45.0
    assert east.missing_wind_event_count == 1
    assert east.cyclone_exposure_eligible


def test_missing_wind_is_not_imputed(district_map):
    result = build_cyclone_exposure(district_map)

    east = result[result.district_code == 505].iloc[0]

    assert east.maximum_observed_wind_kt == 45.0
    assert east.missing_wind_event_count == 1


def test_all_winds_missing_remain_missing(district_map):
    district_map.loc[
        district_map.district_code == 505,
        "max_imd_wind_kt_within"
    ] = None

    result = build_cyclone_exposure(district_map)
    east = result[result.district_code == 505].iloc[0]

    assert pd.isna(east.maximum_observed_wind_kt)
    assert east.missing_wind_event_count == 2


def test_unmapped_district_is_ineligible(district_map):
    exposure = build_cyclone_exposure(district_map)

    districts = pd.DataFrame([
        {"district_code": 505, "district_name": "EAST GODAVARI"},
        {"district_code": 510, "district_name": "KRISHNA"},
        {"district_code": 502, "district_name": "ANANTAPUR"},
    ])

    result = add_unmapped_districts(exposure, districts)

    row = result[result.district_code == 502].iloc[0]

    assert not row.cyclone_exposure_eligible
    assert row.mapped_event_count == 0
    assert row.exposure_interpretation == (
        "no_mapped_event_under_issue_46_rule"
    )


def test_duplicate_event_district_pair_rejected(district_map):
    duplicated = pd.concat(
        [district_map, district_map.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        build_cyclone_exposure(duplicated)


def test_invalid_rule_tier_rejected(district_map):
    district_map.loc[0, "rule_tier"] = "coastal"

    with pytest.raises(ValueError, match="rule_tier"):
        build_cyclone_exposure(district_map)


def test_negative_distance_rejected(district_map):
    district_map.loc[0, "min_distance_km"] = -1

    with pytest.raises(ValueError, match="negative"):
        build_cyclone_exposure(district_map)


def test_missing_required_column_rejected(district_map):
    district_map = district_map.drop(columns=["event_id"])

    with pytest.raises(ValueError, match="Missing required columns"):
        build_cyclone_exposure(district_map)
