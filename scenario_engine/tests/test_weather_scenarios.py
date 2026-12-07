import pandas as pd
import pytest

from scenario_engine.weather_scenarios import (
    build_weather_scenarios,
    build_cyclone_severity,
)


@pytest.fixture
def weather():
    rows = []
    for district in [502, 505]:
        for year in range(2015, 2020):
            rows.append({
                "district_code": district,
                "year": year,
                "kharif__rain_sum__anomaly_z": year - 2017,
                "kharif__longest_dry__anomaly_z": 2017 - year,
                "kharif__max_5day_rain__anomaly_z": year - 2015,
                "kharif__tmax_mean__anomaly_z": year - 2015,
                "kharif__hot_days__anomaly_z": year - 2015,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def cyclone_map():
    return pd.DataFrame([
        {
            "event_id": "E1",
            "district_code": 502,
            "rule_tier": "inside",
            "max_imd_wind_kt_within": 55.0,
        },
        {
            "event_id": "E2",
            "district_code": 505,
            "rule_tier": "near",
            "max_imd_wind_kt_within": None,
        },
    ])


def test_six_weather_scenarios_and_weights(weather):
    result = build_weather_scenarios(weather)
    assert len(result) == 6
    assert result["weight"].sum() == pytest.approx(1.0)


def test_compound_case_is_explicitly_constructed(weather):
    result = build_weather_scenarios(weather)
    row = result[result.scenario_id == "C2_COMPOUND_DRY_HEAT"].iloc[0]
    assert row.historical_cooccurrence_claimed == False
    assert "constructed_compound" in row.scenario_interpretation


def test_baseline_has_zero_anomaly_targets(weather):
    result = build_weather_scenarios(weather)
    row = result[result.scenario_id == "C2_BASELINE"].iloc[0]
    assert row.severity_multiplier == 0.0


def test_missing_weather_values_are_not_imputed(weather):
    weather["kharif__rain_sum__anomaly_z"] = pd.Series(
        [float("nan")] * len(weather),
        dtype="float64",
    )
    with pytest.raises(ValueError, match="refusing to impute"):
        build_weather_scenarios(weather)


def test_cyclone_uses_catalogue_wind_when_available(weather, cyclone_map):
    result = build_cyclone_severity(weather, cyclone_map)
    row = result[result.district_code == 502].iloc[0]
    assert row.scenario_wind_severity_kt == 55.0
    assert row.severity_source == "issue_46_district_catalogue_max_observed_wind"


def test_cyclone_uses_explicit_fallback_when_wind_missing(weather, cyclone_map):
    result = build_cyclone_severity(weather, cyclone_map)
    row = result[result.district_code == 505].iloc[0]
    assert row.scenario_wind_severity_kt == 90.0
    assert row.severity_source == "explicit_fallback_parameter_90kt"


def test_no_landfall_is_claimed(weather, cyclone_map):
    result = build_cyclone_severity(weather, cyclone_map)
    assert not result["landfall_verified"].any()


def test_unmapped_district_gets_stated_fallback(weather):
    result = build_cyclone_severity(weather, pd.DataFrame(columns=[
        "event_id", "district_code", "rule_tier", "max_imd_wind_kt_within"
    ]))
    assert len(result) == 2
    assert (result["scenario_wind_severity_kt"] == 90.0).all()
