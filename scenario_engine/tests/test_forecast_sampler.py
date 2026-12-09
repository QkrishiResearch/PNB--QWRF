import numpy as np
import pandas as pd
import pytest

from scenario_engine.forecast_sampler import sample_forecasts


@pytest.fixture
def forecasts():
    return pd.DataFrame(
        [
            {
                "district_code": 502,
                "crop": "rice",
                "year": 2019,
                "model": "Ridge",
                "uncertainty_scope": "area_and_yield",
                "predicted_area_1000_ha": 10.0,
                "area_pi_low_80": 8.0,
                "area_pi_high_80": 12.0,
                "yield_lower_80": 1000.0,
                "yield_upper_80": 2000.0,
                "conditional_area_forecast": True,
            },
            {
                "district_code": 503,
                "crop": "maize",
                "year": 2019,
                "model": "Climatology",
                "uncertainty_scope": "area_point_yield_only",
                "predicted_area_1000_ha": 5.0,
                "area_pi_low_80": np.nan,
                "area_pi_high_80": np.nan,
                "yield_lower_80": 500.0,
                "yield_upper_80": 1500.0,
                "conditional_area_forecast": False,
            },
            {
                "district_code": 504,
                "crop": "sorghum",
                "year": 2019,
                "model": "CatBoost",
                "uncertainty_scope": "yield_only",
                "predicted_area_1000_ha": 3.0,
                "area_pi_low_80": np.nan,
                "area_pi_high_80": np.nan,
                "yield_lower_80": -100.0,
                "yield_upper_80": 300.0,
                "conditional_area_forecast": True,
            },
        ]
    )


def test_draw_count_and_reproducibility(forecasts):
    first = sample_forecasts(forecasts, n_draws=20, seed=76)
    second = sample_forecasts(forecasts, n_draws=20, seed=76)

    assert len(first) == 60
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_change_draws(forecasts):
    first = sample_forecasts(forecasts, n_draws=20, seed=76)
    second = sample_forecasts(forecasts, n_draws=20, seed=77)

    assert not np.array_equal(
        first["sampled_yield_kg_per_ha"],
        second["sampled_yield_kg_per_ha"],
    )


def test_area_and_yield_are_sampled_within_bounds(forecasts):
    result = sample_forecasts(forecasts, n_draws=100, seed=76, distribution="uniform_80")
    row = result[result["uncertainty_scope"] == "area_and_yield"]

    assert row["sampled_area_1000_ha"].between(8.0, 12.0).all()
    assert row["sampled_yield_kg_per_ha"].between(1000.0, 2000.0).all()


def test_fixed_area_scopes_keep_point_area(forecasts):
    result = sample_forecasts(forecasts, n_draws=10, seed=76)

    point_area = result[
        result["uncertainty_scope"] == "area_point_yield_only"
    ]
    historical_area = result[
        result["uncertainty_scope"] == "yield_only"
    ]

    assert (point_area["sampled_area_1000_ha"] == 5.0).all()
    assert (historical_area["sampled_area_1000_ha"] == 3.0).all()


def test_production_formula(forecasts):
    result = sample_forecasts(forecasts, n_draws=10, seed=76)

    expected = (
        result["sampled_area_1000_ha"]
        * result["sampled_yield_kg_per_ha"]
        / 1000.0
    )

    np.testing.assert_allclose(
        result["sampled_production_1000_tons"], expected
    )


def test_negative_yields_are_preserved_and_flagged(forecasts):
    result = sample_forecasts(forecasts, n_draws=100, seed=76)
    sorghum = result[result["crop"] == "sorghum"]

    assert (sorghum["sampled_yield_kg_per_ha"] < 0).any()
    assert sorghum["negative_yield_flag"].any()


def test_input_dataframe_is_not_modified(forecasts):
    original = forecasts.copy(deep=True)

    sample_forecasts(forecasts, n_draws=5, seed=76)

    pd.testing.assert_frame_equal(forecasts, original)


def test_invalid_draw_count_is_rejected(forecasts):
    with pytest.raises(ValueError, match="n_draws"):
        sample_forecasts(forecasts, n_draws=0)


def test_reversed_yield_interval_is_rejected(forecasts):
    broken = forecasts.copy()
    broken.loc[0, "yield_lower_80"] = 3000.0

    with pytest.raises(ValueError, match="yield_lower_80"):
        sample_forecasts(broken)


def test_missing_yield_bound_is_rejected(forecasts):
    broken = forecasts.copy()
    broken.loc[0, "yield_upper_80"] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        sample_forecasts(broken)


def test_default_normal_draws_keep_tails_outside_the_80pct_interval(forecasts):
    result = sample_forecasts(forecasts, n_draws=20000, seed=76)
    row = result[result["uncertainty_scope"] == "area_and_yield"]
    inside = row["sampled_yield_kg_per_ha"].between(1000.0, 2000.0).mean()
    assert 0.78 < inside < 0.82          # about 80% inside, 20% in the tails
    assert row["sampled_yield_kg_per_ha"].min() < 1000.0
    assert abs(row["sampled_yield_kg_per_ha"].mean() - 1500.0) < 5.0
    assert (row["yield_sampling_method"] == "normal_from_80pct_interval").all()


def test_unknown_distribution_is_rejected(forecasts):
    with pytest.raises(ValueError, match="distribution"):
        sample_forecasts(forecasts, distribution="lognormal")
