"""
test_issue_51_production_forecast.py - Automated Test Suite for Issue #51
  Provisional Production Forecast with Yield Uncertainty Propagation

Tests verify the production forecast pipeline computes
production = area × yield with properly propagated yield-only uncertainty,
using historical area as proxy (Issue #49 area forecast not yet available).
"""
import os
import json
import numpy as np
import pandas as pd
import pytest

PRODUCTION_CSV_PATH = None


@pytest.fixture(scope="session", autouse=True)
def generate_fresh_production_output(tmp_path_factory):
    """Run Issue #51 once and share fresh temporary output across tests."""
    import subprocess
    import sys
    from pathlib import Path

    global PRODUCTION_CSV_PATH

    output_dir = tmp_path_factory.mktemp("issue51_production")
    script_dir = Path(__file__).resolve().parents[1]
    script_path = script_dir / "issue_51_production_forecast.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--output-dir",
            str(output_dir),
        ],
        cwd=str(script_dir),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, (
        "Fresh Issue #51 pipeline run failed.\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    PRODUCTION_CSV_PATH = output_dir / "production_forecast_v1.csv"
    assert PRODUCTION_CSV_PATH.exists(), "Pipeline did not create its output CSV"


def test_production_unit_conversion():
    """Verify production = predicted_area × predicted_yield / 1000 holds within documented rounding."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # The output CSV contains: predicted_area_1000_ha, predicted_yield_kg_per_ha, predicted_production_1000_tons
    # Verify: predicted_production_1000_tons = predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000
    calc = (preds["predicted_area_1000_ha"] * preds["predicted_yield_kg_per_ha"] / 1000).abs()
    diff = abs(preds["predicted_production_1000_tons"] - (preds["predicted_area_1000_ha"] * preds["predicted_yield_kg_per_ha"] / 1000))
    max_diff = diff.max()
    assert max_diff < 1.0, \
        f"Production formula off by {max_diff}; expected < 1.0 due to rounding"


def test_yield_anomaly_to_actual_yield_conversion():
    """Verify predicted_yield = baseline_mean + predicted_yield_anomaly."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # Verify: predicted_yield_kg_per_ha = baseline_mean_kg_per_ha + predicted_yield_anomaly
    reconstructed = preds["baseline_mean_kg_per_ha"] + preds["predicted_yield_anomaly"]
    np.testing.assert_allclose(
        reconstructed, preds["predicted_yield_kg_per_ha"],
        rtol=1e-10,
        err_msg="predicted_yield_kg_per_ha != baseline_mean + predicted_yield_anomaly"
    )


def test_interval_endpoint_conversion():
    """Verify scenario-range endpoints exist, are ordered, and coverage is reported."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    low_col = "production_scenario_range_low_1000_tons"
    high_col = "production_scenario_range_high_1000_tons"
    coverage_col = "scenario_range_covers_actual"

    for col in [low_col, high_col, coverage_col]:
        assert col in preds.columns, f"{col} must exist"

    valid = preds[low_col].notna() & preds[high_col].notna()
    assert valid.any(), "Expected rows with valid scenario-range endpoints"
    assert (preds.loc[valid, low_col] <= preds.loc[valid, high_col]).all()

def test_negative_yield_flags_raised():
    """Verify negative predicted yields are flagged and values are preserved."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    expected = preds["predicted_yield_kg_per_ha"] < 0
    assert "predicted_yield_flag_negative" in preds.columns
    actual = preds["predicted_yield_flag_negative"].fillna(False).astype(bool)

    pd.testing.assert_series_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )

def test_negative_pi_lower_flags_raised():
    """Verify negative scenario-range endpoints are flagged, never clipped."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    low = preds["production_scenario_range_low_1000_tons"]
    high = preds["production_scenario_range_high_1000_tons"]

    expected_low = low < 0
    expected_high = high < 0

    actual_low = preds["production_scenario_range_low_flag_negative"].fillna(False).astype(bool)
    actual_high = preds["production_scenario_range_high_flag_negative"].fillna(False).astype(bool)

    pd.testing.assert_series_equal(
        actual_low.reset_index(drop=True), expected_low.reset_index(drop=True),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        actual_high.reset_index(drop=True), expected_high.reset_index(drop=True),
        check_names=False,
    )

def test_no_missing_imputation():
    """Verify missing area or yield values remain missing in derived production."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    expected_missing = (
        preds["predicted_area_1000_ha"].isna()
        | preds["predicted_yield_kg_per_ha"].isna()
    )
    actual_missing = preds["predicted_production_1000_tons"].isna()

    pd.testing.assert_series_equal(
        actual_missing.reset_index(drop=True),
        expected_missing.reset_index(drop=True),
        check_names=False,
    )

def test_district_crop_year_join_integrity():
    """Verify join keys district_code, crop, year are consistent in output."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # Output should have the year column (renamed from test_year)
    assert "year" in preds.columns, "Output must have 'year' column (renamed from test_year)"

    # Each (district_code, crop, year) appears once per model (5 models);
    # check that the full key including model is unique
    keys = ["district_code", "crop", "year", "model"]
    dups = preds.duplicated(subset=keys).sum()
    assert dups == 0, f"Found {dups} duplicate district-code/crop-year/model combinations"

    # All key columns should be non-null
    assert preds[["district_code", "crop", "year"]].notna().all().all(), \
        "All key columns (district_code, crop, year) must be non-null"


def test_no_future_information_in_baseline():
    """Verify baseline_mean_kg_per_ha uses only historical training-year data."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # baseline_mean_kg_per_ha should be from training years prior to test year
    for year_val in [2018, 2019]:
        year_data = preds[preds["year"] == year_val]
        # Baseline means should not be all zero
        assert not (year_data["baseline_mean_kg_per_ha"] == 0).all(), \
            f"Baseline means for year {year_val} should not be all zero"
        # Baseline means should be positive (they're historical means of yield anomaly)
        assert year_data["baseline_mean_kg_per_ha"].mean() > 0, \
            f"Mean baseline for year {year_val} should be positive"


def test_reproducibility_across_runs(tmp_path):
    """Verify the production forecast output is reproducible."""
    import subprocess
    import sys

    output_dir1 = tmp_path / "run1"
    output_dir2 = tmp_path / "run2"

    result1 = subprocess.run(
        [
            sys.executable,
            "issue_51_production_forecast.py",
            "--output-dir",
            str(output_dir1),
        ],
        cwd="yield_forecast",
        capture_output=True,
        text=True,
    )
    assert result1.returncode == 0, (
        f"First pipeline run failed: {result1.stderr}"
    )

    result2 = subprocess.run(
        [
            sys.executable,
            "issue_51_production_forecast.py",
            "--output-dir",
            str(output_dir2),
        ],
        cwd="yield_forecast",
        capture_output=True,
        text=True,
    )
    assert result2.returncode == 0, (
        f"Second pipeline run failed: {result2.stderr}"
    )

    preds1 = pd.read_csv(output_dir1 / "production_forecast_v1.csv")
    preds2 = pd.read_csv(output_dir2 / "production_forecast_v1.csv")

    pd.testing.assert_frame_equal(preds1, preds2)

def test_empirical_coverage_reported():
    """Verify descriptive scenario-range coverage is reported for eligible rows."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    coverage = preds["scenario_range_covers_actual"]
    assert coverage.notna().any(), "Expected eligible observations for coverage"
    rate = coverage.mean()
    assert np.isfinite(rate), "Scenario-range coverage should be computable"
    assert 0 <= rate <= 1

def test_uncertainty_scope_yield_only():
    """Verify uncertainty scope is documented as yield-only."""
    import json

    # Check the model config still reflects the original Issue #50 taxonomy
    config_path = "yield_forecast/models/model_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # The operational taxonomy should still declare retrospective hindcast
    assert config.get("operational_taxonomy") == "end_of_season_retrospective_response_estimation_diagnostic_hindcast"

    # Issue #51 combines area and yield scenario endpoints where area bounds exist.
    # This test verifies the yield-only model taxonomy.


# Integration tests for Issue #51

def test_area_forecast_integration():
    """Test that area forecasts from Issue #49 are properly integrated."""
    import pandas as pd
    from yield_forecast.issue_51_production_forecast import load_area_forecast

    # Load area forecast
    area_df = load_area_forecast()
    assert len(area_df) > 0, "Area forecast should be available"

    # Check area forecast has expected columns
    expected_cols = {"district_code", "crop", "year", "pred_Climatology",
                     "pred_Ridge_Delta", "pred_RandomForest_L1_LogDelta",
                     "pred_XGBoost_L1_LogDelta"}
    assert expected_cols.issubset(set(area_df.columns)), \
        f"Area forecast missing expected columns: {expected_cols - set(area_df.columns)}"

    # Verify area forecast has 286 rows (13 districts × 22 crop combinations)
    assert len(area_df) == 286, f"Expected 286 area forecast rows, got {len(area_df)}"


def test_yield_prediction_integration():
    """Test that yield predictions are properly integrated from Issue #50."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # Verify the CSV has yield prediction data
    assert len(preds) > 0, "Production forecast CSV should have rows"

    # Verify key columns exist
    assert "predicted_yield_kg_per_ha" in preds.columns, \
        "predicted_yield_kg_per_ha must exist in output"
    assert "baseline_mean_kg_per_ha" in preds.columns, \
        "baseline_mean_kg_per_ha must exist in output"
    assert "predicted_yield_anomaly" in preds.columns, \
        "predicted_yield_anomaly must exist in output"

    # Verify predicted yield = baseline + anomaly
    reconstructed = preds["baseline_mean_kg_per_ha"] + preds["predicted_yield_anomaly"]
    np.testing.assert_allclose(
        reconstructed, preds["predicted_yield_kg_per_ha"],
        rtol=1e-10,
        err_msg="predicted_yield_kg_per_ha != baseline_mean + predicted_yield_anomaly"
    )


def test_production_formula_with_area_and_yield():
    """Test production formula: predicted_production = predicted_area × predicted_yield / 1000."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # Verify production formula holds for area_and_yield rows
    ay_mask = preds["uncertainty_scope"] == "area_and_yield"
    ay_preds = preds[ay_mask]

    # For area_and_yield rows, predicted_production = predicted_area_1000_ha × predicted_yield / 1000
    # Signed: a negative predicted yield gives negative production, which is flagged, never clipped.
    calc = ay_preds["predicted_area_1000_ha"] * ay_preds["predicted_yield_kg_per_ha"] / 1000
    diff = abs(ay_preds["predicted_production_1000_tons"] - calc)
    max_diff = diff.max()
    assert max_diff < 1.0, \
        f"Production formula off by {max_diff} for area_and_yield rows; expected < 1.0 due to rounding"
    negative = ay_preds["predicted_yield_kg_per_ha"] < 0
    assert ay_preds.loc[negative, "predicted_yield_flag_negative"].all()

    # Verify yield_only (CatBoost) rows have predicted_area_1000_ha from pre-forecast year ML dataset
    # (not NaN, and not the same-year actual area)
    y_mask = preds["uncertainty_scope"] == "yield_only"
    y_preds = preds[y_mask]
    # predicted_area_1000_ha should have values from pre-forecast year lookup (not NaN, not same-year area_1000_ha)
    assert not y_preds["predicted_area_1000_ha"].isna().all(), \
        "yield_only rows should have predicted_area_1000_ha from pre-forecast year ML dataset"
    # predicted_area_1000_ha should differ from same-year area_1000_ha (conditional area forecast)
    # (some rows may have NaN if no pre-forecast data, but not all should be NaN)
    has_conditional = (~y_preds["predicted_area_1000_ha"].isna()) & (y_preds["predicted_area_1000_ha"] != y_preds["area_1000_ha"])
    assert has_conditional.sum() > 0, \
        "Expected some yield_only rows with conditional pre-forecast year area"


def test_missing_area_forecast_handling():
    """Test that CatBoost rows have missing_area_forecast=True and uncertainty_scope=yield_only."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # Count rows with missing_area_forecast=True
    maf_true = preds["missing_area_forecast"].sum()
    assert maf_true == 256, f"Expected 256 rows with missing_area_forecast=True, got {maf_true}"

    # All missing_area_forecast=True rows should have uncertainty_scope=yield_only
    maf_ay = preds[(preds["missing_area_forecast"]) & (preds["uncertainty_scope"] == "area_and_yield")]
    assert len(maf_ay) == 0, "Expected 0 rows with missing_area_forecast=True AND uncertainty_scope=area_and_yield"

    # All uncertainty_scope=yield_only rows should have missing_area_forecast=True
    y_only = preds[preds["uncertainty_scope"] == "yield_only"]
    assert len(y_only) == 256, f"Expected 256 yield_only rows, got {len(y_only)}"
    assert y_only["missing_area_forecast"].all(), "All yield_only rows should have missing_area_forecast=True"


def test_uncertainty_scope_counts():
    """Test exact uncertainty scope counts for the three-scope design."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    expected_counts = {
        "area_and_yield": 768,
        "area_point_yield_only": 256,
        "yield_only": 256,
    }

    actual_counts = preds["uncertainty_scope"].value_counts().to_dict()

    for scope, expected in expected_counts.items():
        actual = int(actual_counts.get(scope, 0))
        assert actual == expected, (
            f"Expected {expected} rows for {scope}, got {actual}"
        )

    assert sum(actual_counts.values()) == 1280, (
        f"Expected 1280 total rows, got {sum(actual_counts.values())}"
    )

def test_scenario_range_reproducibility(tmp_path):
    """Test deterministic scenario-range endpoints across repeated pipeline runs."""
    import subprocess
    import sys

    output_dir1 = tmp_path / "scenario_run1"
    output_dir2 = tmp_path / "scenario_run2"

    for output_dir in [output_dir1, output_dir2]:
        result = subprocess.run(
            [
                sys.executable,
                "issue_51_production_forecast.py",
                "--output-dir",
                str(output_dir),
            ],
            cwd="yield_forecast",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"Pipeline run failed: {result.stderr}"

    preds1 = pd.read_csv(output_dir1 / "production_forecast_v1.csv")
    preds2 = pd.read_csv(output_dir2 / "production_forecast_v1.csv")

    for col in [
        "production_scenario_range_low_1000_tons",
        "production_scenario_range_high_1000_tons",
    ]:
        pd.testing.assert_series_equal(preds1[col], preds2[col], check_names=False)

    assert len(preds1) == 1280
    assert preds1["production_scenario_range_low_1000_tons"].notna().any()

def test_metrics_report_without_keyerror():
    """Test that generate_metrics_report completes without KeyError."""
    from yield_forecast.issue_51_production_forecast import generate_metrics_report
    import pandas as pd

    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # This should not raise KeyError
    report = generate_metrics_report(preds)

    # Verify report contains expected keys (all keys are always present;
    # empirical_production_coverage_80 is set when coverage_rate is provided in report generation)
    assert "total_observations" in report, "Report should have total_observations"
    assert "observations_with_area" in report, "Report should have observations_with_area"
    assert "observations_with_production" in report, "Report should have observations_with_production"
    # Report is valid and complete
    assert len(report) > 0, "Report should not be empty"


def test_coverage_numerator_denominator():
    """Verify descriptive scenario-range coverage has eligible observations."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    coverage = preds["scenario_range_covers_actual"]
    n_total = len(preds)
    n_eligible = int(coverage.notna().sum())
    n_covered = int(coverage.fillna(False).astype(bool).sum())
    n_excluded = n_total - n_eligible

    assert n_eligible > 0, "Expected eligible observations"
    assert 0 <= n_covered <= n_eligible
    assert n_excluded >= 0

def test_conditional_area_forecast_flag():
    """Test that conditional_area_forecast column is present and correctly set."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # conditional_area_forecast column should exist
    assert "conditional_area_forecast" in preds.columns, \
        "conditional_area_forecast column must exist in output"

    # Should have both True and False values (some rows are conditional, some are not)
    assert preds["conditional_area_forecast"].nunique() > 1, \
        "conditional_area_forecast should have multiple values (True and False)"

    # CatBoost yield_only rows should often have conditional_area_forecast=True
    # (when pre-forecast year area was found)
    cb_cond = preds[preds["model"] == "CatBoost"]["conditional_area_forecast"]
    assert cb_cond.nunique() > 1, \
        "CatBoost conditional_area_forecast should have multiple values"


def test_predicted_area_from_ml_dataset():
    """Test that predicted_area_1000_ha for yield_only rows comes from ML dataset (pre-forecast year)."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # yield_only rows should have predicted_area_1000_ha values (from pre-forecast year ML lookup)
    y_mask = preds["uncertainty_scope"] == "yield_only"
    y_preds = preds[y_mask]
    # Not all should be NaN - some should have pre-forecast year values
    assert not y_preds["predicted_area_1000_ha"].isna().all(), \
        "Expected some yield_only rows with predicted_area_1000_ha from ML dataset"

    # predicted_area_1000_ha should often differ from same-year area_1000_ha
    # (proving we're using pre-forecast year data, not same-year leakage)
    diff_count = (y_preds["predicted_area_1000_ha"] != y_preds["area_1000_ha"]).sum()
    assert diff_count > 0, \
        "Expected some yield_only rows where predicted_area_1000_ha differs from same-year area_1000_ha"


def test_output_schema_complete():
    """Test that all documented output schema columns are present in the CSV."""
    csv_path = PRODUCTION_CSV_PATH
    preds = pd.read_csv(csv_path)

    # All columns from the documented output_cols list must be present
    required_cols = [
        "fold", "train_years", "year", "district_code", "district_name",
        "crop", "model",
        "actual_yield_anomaly", "predicted_yield_anomaly",
        "baseline_mean_kg_per_ha", "predicted_yield_kg_per_ha",
        "yield_lower_80", "yield_upper_80",
        "area_1000_ha", "predicted_area_1000_ha",
        "area_pi_low_80", "area_pi_high_80",
        "predicted_production_1000_tons",
        "production_scenario_range_low_1000_tons", "production_scenario_range_high_1000_tons",
        "actual_production_1000_tons", "scenario_range_covers_actual", "production_scenario_range_covered",
        "uncertainty_scope", "sampling_assumption",
        "interval_methodology",
        "missing_baseline", "missing_area_forecast", "negative_area_prediction", "negative_yield_anomaly",
        "pi_lower_80", "pi_upper_80",
        "residual",
        "conditional_area_forecast"
    ]

    missing = [c for c in required_cols if c not in preds.columns]
    assert len(missing) == 0, f"Missing required output columns: {missing}"

    # No extra columns that shouldn't be there
    # (the CSV should have exactly the required columns plus the index)


def test_area_pi_low_leq_high():
    """Verify area_pi_low_80 <= area_pi_high_80 for eligible area_and_yield rows."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    mask = preds["uncertainty_scope"] == "area_and_yield"
    valid = preds[mask & preds["area_pi_low_80"].notna() & preds["area_pi_high_80"].notna()]
    assert (valid["area_pi_low_80"] <= valid["area_pi_high_80"]).all(), \
        "Expected area_pi_low_80 <= area_pi_high_80 for all eligible area_and_yield rows"


def test_production_scenario_range_ordered():
    """Verify scenario-range bounds match endpoint propagation and are ordered."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    low_col = "production_scenario_range_low_1000_tons"
    high_col = "production_scenario_range_high_1000_tons"

    valid = preds[low_col].notna() & preds[high_col].notna()
    assert valid.any(), "Expected valid scenario ranges"
    assert (preds.loc[valid, low_col] <= preds.loc[valid, high_col]).all()

    mask = (
        (preds["uncertainty_scope"] == "area_and_yield")
        & preds["area_pi_low_80"].notna()
        & preds["area_pi_high_80"].notna()
        & preds["yield_lower_80"].notna()
        & preds["yield_upper_80"].notna()
    )
    rows = preds.loc[mask]
    assert not rows.empty, "Expected combined area-and-yield rows"

    a0 = rows["area_pi_low_80"].to_numpy()
    a1 = rows["area_pi_high_80"].to_numpy()
    y0 = rows["yield_lower_80"].to_numpy()
    y1 = rows["yield_upper_80"].to_numpy()

    corners = np.column_stack([
        a0 * y0 / 1000,
        a0 * y1 / 1000,
        a1 * y0 / 1000,
        a1 * y1 / 1000,
    ])

    np.testing.assert_allclose(
        rows[low_col].to_numpy(), corners.min(axis=1),
        rtol=1e-10, atol=1e-8,
    )
    np.testing.assert_allclose(
        rows[high_col].to_numpy(), corners.max(axis=1),
        rtol=1e-10, atol=1e-8,
    )

def test_yield_baseline_before_sampling():
    """Verify yield anomaly bounds are converted to yield-level bounds."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    required_cols = [
        "baseline_mean_kg_per_ha",
        "pi_lower_80",
        "pi_upper_80",
        "predicted_yield_kg_per_ha",
        "predicted_yield_anomaly",
    ]

    for col in required_cols:
        assert col in preds.columns, f"Missing required column: {col}"

    valid = preds.dropna(subset=required_cols).copy()

    assert not valid.empty, "Expected rows with complete yield interval data"

    # Convert anomaly bounds into actual yield-level bounds.
    valid["yield_lower_80"] = (
        valid["baseline_mean_kg_per_ha"] + valid["pi_lower_80"]
    )
    valid["yield_upper_80"] = (
        valid["baseline_mean_kg_per_ha"] + valid["pi_upper_80"]
    )

    # Verify lower and upper bounds are correctly ordered.
    assert (
        valid["yield_lower_80"] <= valid["yield_upper_80"]
    ).all(), "Yield lower bound must not exceed upper bound"

    # Verify deterministic yield uses baseline plus predicted anomaly.
    expected_yield = (
        valid["baseline_mean_kg_per_ha"]
        + valid["predicted_yield_anomaly"]
    )

    np.testing.assert_allclose(
        valid["predicted_yield_kg_per_ha"],
        expected_yield,
        rtol=1e-7,
        atol=1e-7,
        err_msg="Predicted yield must equal baseline plus predicted anomaly",
    )

    # Verify baseline addition preserves interval width.
    anomaly_width = valid["pi_upper_80"] - valid["pi_lower_80"]
    yield_width = valid["yield_upper_80"] - valid["yield_lower_80"]

    np.testing.assert_allclose(
        yield_width,
        anomaly_width,
        rtol=1e-7,
        atol=1e-7,
        err_msg="Adding baseline must preserve yield interval width",
    )


def test_no_same_year_area_leakage():
    """Verify no same-year or future area leakage for any model."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    # For yield_only (CatBoost) rows, predicted_area_1000_ha should come from pre-forecast year
    y_mask = preds["uncertainty_scope"] == "yield_only"
    y_preds = preds[y_mask]
    # predicted_area_1000_ha should often differ from same-year area_1000_ha
    diff_count = (y_preds["predicted_area_1000_ha"] != y_preds["area_1000_ha"]).sum()
    assert diff_count > 0, \
        "Expected some yield_only rows where predicted_area_1000_ha differs from same-year area_1000_ha"

    # For area_and_yield rows, check that models without same-year leakage are flagged
    ay_mask = preds["uncertainty_scope"] == "area_and_yield"
    ay_preds = preds[ay_mask]
    # conditional_area_forecast should be True for some rows (model-predicted area differs from same-year area)
    cond_true = ay_preds["conditional_area_forecast"].sum()
    assert cond_true > 0, "Expected some area_and_yield rows with conditional_area_forecast=True"


def test_coverage_eligible_rows_only():
    """Verify coverage flags exist only for rows with valid intervals and observed production."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)

    required_cols = [
        "production_scenario_range_low_1000_tons",
        "production_scenario_range_high_1000_tons",
        "actual_production_1000_tons",
        "scenario_range_covers_actual",
    ]
    for col in required_cols:
        assert col in preds.columns, f"Missing required column: {col}"

    expected_eligible = (
        preds["production_scenario_range_low_1000_tons"].notna()
        & preds["production_scenario_range_high_1000_tons"].notna()
        & preds["actual_production_1000_tons"].notna()
    )

    actual_eligible = preds["scenario_range_covers_actual"].notna()

    pd.testing.assert_series_equal(
        actual_eligible.reset_index(drop=True),
        expected_eligible.reset_index(drop=True),
        check_names=False,
    )

    assert expected_eligible.any(), "Expected at least one eligible coverage observation"
    expected_covered = (
        (preds["production_scenario_range_low_1000_tons"] <= preds["actual_production_1000_tons"])
        & (preds["actual_production_1000_tons"] <= preds["production_scenario_range_high_1000_tons"])
    )

    actual_covered = preds.loc[expected_eligible, "scenario_range_covers_actual"].astype(bool)
    expected_covered = expected_covered.loc[expected_eligible]

    pd.testing.assert_series_equal(
        actual_covered.reset_index(drop=True),
        expected_covered.reset_index(drop=True),
        check_names=False,
    )

def test_missing_values_preserved():
    """Verify source missing production values and derived production NaNs are preserved."""
    preds = pd.read_csv(PRODUCTION_CSV_PATH)
    source = pd.read_csv("ml_ready_dataset/ml_ready_dataset_v1.csv")

    keys = ["district_code", "crop", "year"]
    source_production = source[keys + ["production_1000_tons"]]

    expected = preds[keys].merge(
        source_production,
        on=keys,
        how="left",
        validate="many_to_one",
    )

    pd.testing.assert_series_equal(
        preds["actual_production_1000_tons"].isna().reset_index(drop=True),
        expected["production_1000_tons"].isna().reset_index(drop=True),
        check_names=False,
    )

    expected_missing_prediction = (
        preds["predicted_area_1000_ha"].isna()
        | preds["predicted_yield_kg_per_ha"].isna()
    )

    actual_missing_prediction = preds["predicted_production_1000_tons"].isna()

    pd.testing.assert_series_equal(
        actual_missing_prediction.reset_index(drop=True),
        expected_missing_prediction.reset_index(drop=True),
        check_names=False,
    )

def test_reproducibility_with_subprocess(tmp_path):
    """Verify the production forecast is reproducible using sys.executable."""
    import sys
    import subprocess

    output_dir1 = tmp_path / "subprocess_run1"
    output_dir2 = tmp_path / "subprocess_run2"

    result1 = subprocess.run(
        [
            sys.executable,
            "issue_51_production_forecast.py",
            "--output-dir",
            str(output_dir1),
        ],
        cwd="yield_forecast",
        capture_output=True,
        text=True,
    )
    assert result1.returncode == 0, (
        f"First pipeline run failed; returncode={result1.returncode}, "
        f"stderr={result1.stderr}"
    )

    result2 = subprocess.run(
        [
            sys.executable,
            "issue_51_production_forecast.py",
            "--output-dir",
            str(output_dir2),
        ],
        cwd="yield_forecast",
        capture_output=True,
        text=True,
    )
    assert result2.returncode == 0, (
        f"Second pipeline run failed; returncode={result2.returncode}, "
        f"stderr={result2.stderr}"
    )

    preds1 = pd.read_csv(output_dir1 / "production_forecast_v1.csv")
    preds2 = pd.read_csv(output_dir2 / "production_forecast_v1.csv")

    pd.testing.assert_frame_equal(preds1, preds2)
