import pandas as pd
import pytest

from scenario_engine.scenario_set_builder import build_scenario_set
from scenario_engine.weather_scenarios import build_weather_scenarios
from scenario_engine.insurance_scenarios import INSURANCE_SCENARIOS


@pytest.fixture
def weather_scenarios():
    return pd.DataFrame([
        {"scenario_id": f"W{i}", "weight": 1 / 6, "severity_multiplier": float(i)}
        for i in range(6)
    ])


def test_cartesian_scenario_set_has_one_row_per_pair(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    assert len(result) == 6 * len(INSURANCE_SCENARIOS)


def test_scenario_set_weights_sum_to_one(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    assert result["weight"].sum() == pytest.approx(1.0)


def test_combined_weight_is_product(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    row = result.iloc[0]
    assert row.weight == pytest.approx(row.weather_weight * row.insurance_weight)


def test_reduction_method_is_documented(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    assert (result["reduction_method"] == "exact_duplicate_signature_coalescing").all()


def test_distinct_scenarios_are_preserved(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    assert result["scenario_id"].is_unique
    assert len(result) == 6 * len(INSURANCE_SCENARIOS)


def test_invalid_weather_weights_rejected(weather_scenarios):
    weather_scenarios.loc[0, "weight"] = 0.9
    with pytest.raises(ValueError, match="weights must sum to one"):
        build_scenario_set(weather_scenarios)


def test_deterministic_output(weather_scenarios):
    first = build_scenario_set(weather_scenarios)
    second = build_scenario_set(weather_scenarios)
    pd.testing.assert_frame_equal(first, second)


def test_shared_columns_get_explicit_prefixes(weather_scenarios):
    weather_scenarios["assumption_type"] = "experimental_stress_design"
    result = build_scenario_set(weather_scenarios)
    assert not [c for c in result.columns if c.endswith(("_x", "_y"))]
    assert {"weather_assumption_type", "insurance_assumption_type"} <= set(result.columns)


def test_independence_assumption_is_recorded(weather_scenarios):
    result = build_scenario_set(weather_scenarios)
    assert result["independence_assumed"].all()
