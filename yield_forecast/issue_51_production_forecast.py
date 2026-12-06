#!/usr/bin/env python3
"""
issue_51_production_forecast.py - Issue #51: Provisional Production Forecast
  with Propagated Yield Uncertainty

Computes production forecasts (area multiplied by yield) using Issue #50 yield anomaly
predictions, propagating yield-side uncertainty with area prediction intervals
from Issue #49 (model-specific per-model bounds; Ridge, RandomForest, XGBoost,
HistGBR each use their own interval columns; no Ridge reuse for other models).

Operational taxonomy: end-of-season retrospective response estimation,
yield-and-area and yield-only uncertainty propagation. Data joins use the
canonical primary key: ['district_code', 'crop', 'year'].
"""

import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from forecast_validation.splitter import audit_prediction_splits

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
YIELD_FORECAST_DIR = BASE_DIR
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_issue50_predictions(results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    """Load the Issue #50 forward-chaining predictions."""
    path = os.path.join(results_dir, "predictions_forward_chaining_v1.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Issue #50 predictions not found at {path}")
    df = pd.read_csv(path)
    print(f"Loaded Issue #50 predictions: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_ml_yield_dataset() -> pd.DataFrame:
    """Load the integrated ML yield dataset with area and baseline reference."""
    path = os.path.join(YIELD_FORECAST_DIR, "..", "ml_ready_dataset", "ml_ready_dataset_v1.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"ML yield dataset not found at {path}")
    df = pd.read_csv(path)
    print(f"Loaded ML yield dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_yield_anomalies_forward_chaining() -> pd.DataFrame:
    """Load forward-chaining yield anomalies with baseline reference."""
    path = os.path.join(YIELD_FORECAST_DIR, "..", "yield_feature_engineering",
                          "yield_anomalies_forward_chaining_v1.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Forward-chaining anomalies not found at {path}")
    df = pd.read_csv(path)
    print(f"Loaded forward-chaining anomalies: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_area_forecast(results_dir: str = "") -> pd.DataFrame:
    """Load area forecast predictions from Issue #49."""
    if not results_dir:
        results_dir = os.path.dirname(os.path.abspath(__file__))
    area_forecast_path = os.path.join(results_dir, "..", "area_forecast", "area_forecast_v1.csv")
    if not os.path.exists(area_forecast_path):
        print(f"  Note: Area forecast not found at {area_forecast_path}; area forecasts will be unavailable")
        return pd.DataFrame()
    area_df = pd.read_csv(area_forecast_path)
    print(f"Loaded area forecast: {area_df.shape[0]} rows, {area_df.shape[1]} columns")
    return area_df


def compute_production_forecast(
    predictions_df: pd.DataFrame,
    ml_dataset_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    area_proxy: str = "historical_area",
    area_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute provisional production forecasts with area-and-yield uncertainty propagation.

    Formula:
        predicted_yield_kg_per_ha = baseline_mean_kg_per_ha + predicted_yield_anomaly_kg_per_ha
        predicted_production_1000_tons = area_1000_ha * predicted_yield_kg_per_ha / 1000

    Area interval to production interval (combined area-and-yield):
        production_scenario_range_low_1000_tons = predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000
        production_scenario_range_high_1000_tons = predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000

    Uncertainty scope: area_and_yield when valid area model available;
      yield_only when area model not found (e.g., CatBoost).

    Deterministic endpoint scenario ranges; no distributional or independence assumption.
    Exploratory and not probabilistically calibrated.
    """

    print("=" * 70)
    print("Issue #51: Provisional Production Forecast with Area-and-Yield Uncertainty")
    print("=" * 70)

    # ---- Validate primary keys ----
    primary_key = ["district_code", "crop", "year"]

    # Audit forward-chaining splits on the raw input before normalizing test_year -> year
    audit_year_col = "test_year" if "test_year" in predictions_df.columns else "year"
    audit_prediction_splits(predictions_df, "Issue_51_Input_Yield", year_col=audit_year_col, train_years_col="train_years")

    # The predictions file uses 'test_year'; ensure it's available as 'year' for joins
    if "test_year" in predictions_df.columns:
        predictions_df = predictions_df.copy()
        if "year" not in predictions_df.columns:
            predictions_df = predictions_df.rename(columns={"test_year": "year"})
        else:
            predictions_df["year"] = predictions_df["test_year"]
    assert "year" in predictions_df.columns, "Predictions must have 'year' column (renamed from test_year)"
    assert "district_code" in predictions_df.columns, "Predictions must have 'district_code' column"
    assert "crop" in predictions_df.columns, "Predictions must have 'crop' column"

    # ---- Load area forecast data from Issue #49 ----
    if area_df is None:
        area_df = load_area_forecast()

    # ---- Join 1: predictions with ML dataset (area + baseline_mean) ----
    # We need: area_1000_ha and baseline_mean_kg_per_ha from the ML dataset
    # Join keys: district_code, crop, year
    predictions_joined = predictions_df.merge(
        ml_dataset_df[primary_key + ["area_1000_ha", "baseline_mean_kg_per_ha"]],
        on=primary_key,
        how="left"
    )

    print(f"\nAfter joining with ML dataset (area + baseline_mean): "
          f"{predictions_joined.shape[0]} rows (dropped {predictions_df.shape[0] - predictions_joined.shape[0]})")

    # Check for missing area or baseline after join
    missing_area_ml = predictions_joined["area_1000_ha"].isna().sum()
    missing_baseline_flag = predictions_joined["baseline_mean_kg_per_ha"].isna()
    # missing_baseline as per-row flag: True where baseline_mean is NaN
    predictions_joined["missing_baseline"] = missing_baseline_flag
    if missing_area_ml > 0:
        print(f"  WARNING: {missing_area_ml} rows missing area_1000_ha after join")
    if missing_baseline_flag.sum() > 0:
        print(f"  WARNING: {int(missing_baseline_flag.sum())} rows missing baseline_mean_kg_per_ha after join")

    # ---- Join 2: area forecast predictions from Issue #49 ----
    # Add area model predictions (Climatology, Ridge, RandomForest, XGBoost)
    # Note: we do NOT include area_1000_ha from area forecast to avoid column name conflict;
    # the historical area_1000_ha from the ML dataset is used as the area proxy
    # Also load model-specific prediction intervals from Issue #49
    area_interval_cols = [
        "pred_Ridge_Delta_pi_low", "pred_Ridge_Delta_pi_high",
        "pred_RandomForest_L1_LogDelta_pi_low", "pred_RandomForest_L1_LogDelta_pi_high",
        "pred_XGBoost_L1_LogDelta_pi_low", "pred_XGBoost_L1_LogDelta_pi_high",
    ]
    available_interval_cols = [c for c in area_interval_cols if c in area_df.columns]
    if not area_df.empty:
        merge_cols = primary_key + ["pred_Climatology", "pred_Ridge_Delta",
                                      "pred_RandomForest_L1_LogDelta", "pred_XGBoost_L1_LogDelta"] + available_interval_cols
        predictions_joined = predictions_joined.merge(
            area_df[merge_cols],
            on=primary_key,
            how="left"
        )
        # After area forecast join, check for rows that still have missing area predictions
        missing_area_af = predictions_joined["pred_Climatology"].isna().sum()
        if missing_area_af > 0:
            print(f"  Note: {missing_area_af} rows missing area forecast predictions")
    else:
        predictions_joined["pred_Climatology"] = np.nan
        predictions_joined["pred_Ridge_Delta"] = np.nan
        predictions_joined["pred_RandomForest_L1_LogDelta"] = np.nan
        predictions_joined["pred_XGBoost_L1_LogDelta"] = np.nan

    # ---- Join 3: anomalies for yield_anomaly_kg_per_ha (if not already in predictions) ----
    # The predictions already contain predicted_yield_anomaly, but we need baseline_mean
    # to reconstruct actual yield. The anomalies_df has baseline_mean_kg_per_ha.
    if "baseline_mean_kg_per_ha" not in predictions_joined.columns or predictions_joined["baseline_mean_kg_per_ha"].isna().all():
        predictions_joined = predictions_joined.merge(
            anomalies_df[primary_key + ["baseline_mean_kg_per_ha"]],
            on=primary_key,
            how="left"
        )
        missing_baseline2 = predictions_joined["baseline_mean_kg_per_ha"].isna().sum()
        if missing_baseline2 > 0:
            print(f"  WARNING: {missing_baseline2} rows still missing baseline_mean after second join")

    # ---- Reconstruct predicted actual yield ----
    # predicted_yield_kg_per_ha = baseline_mean_kg_per_ha + predicted_yield_anomaly_kg_per_ha
    predictions_joined["predicted_yield_kg_per_ha"] = (
        predictions_joined["baseline_mean_kg_per_ha"] +
        predictions_joined["predicted_yield_anomaly"]
    )

    # Flag negative predicted yield (do not silently clip)
    predictions_joined["predicted_yield_flag_negative"] = (
        predictions_joined["predicted_yield_kg_per_ha"] < 0
    )

    n_negative_yield = predictions_joined["predicted_yield_flag_negative"].sum()
    if n_negative_yield > 0:
        print(f"  FLAGGED: {n_negative_yield} rows with negative predicted yield (not clipped)")

    # Convert yield anomaly intervals to actual yield bounds using baseline_mean
    # pi_lower_80 / pi_upper_80 are Issue #50 anomaly intervals (in kg/ha above/below baseline)
    # Actual yield bounds = baseline_mean + anomaly_interval
    predictions_joined["yield_lower_80"] = (
        predictions_joined["baseline_mean_kg_per_ha"] + predictions_joined["pi_lower_80"]
    )
    predictions_joined["yield_upper_80"] = (
        predictions_joined["baseline_mean_kg_per_ha"] + predictions_joined["pi_upper_80"]
    )

    # ---- Determine uncertainty scope per-row ----
    # uncertainty_scope = area_and_yield when yield_model is NOT CatBoost
    # uncertainty_scope = yield_only when yield_model IS CatBoost (no area forecast)
    predictions_joined["uncertainty_scope"] = "yield_only"
    predictions_joined.loc[
        predictions_joined["model"].isin(["Ridge", "RandomForest", "XGBoost"]),
        "uncertainty_scope"
    ] = "area_and_yield"
    predictions_joined.loc[
        predictions_joined["model"] == "Climatology",
        "uncertainty_scope"
    ] = "area_point_yield_only"

    # missing_area_forecast flag: True when yield_model is CatBoost (no area forecast available)
    # Model name pairing (e.g., Ridge area with Ridge yield) is administrative only:
    #   shared model names are a convenience for referencing similarly-named models;
    #   they do NOT imply correlated errors between area and yield forecasts.
    #   Area and yield endpoint combinations are evaluated deterministically; no independence assumption is imposed.
    #   This independence assumption is explicit unless empirical evidence supports dependence.
    predictions_joined["missing_area_forecast"] = predictions_joined["model"].isin(["CatBoost"])

    # predicted_area_1000_ha: use area forecast if available, otherwise NaN for yield_only rows
    # For area_and_yield rows: use the forecasted area (pred_Climatology, pred_Ridge_Delta, etc.)
    # predicted_area_1000_ha: use area forecast if available, otherwise NaN for yield_only rows
    # For area_and_yield rows: use the forecasted area (pred_Climatology, pred_Ridge_Delta, etc.)
    area_forecast_mask = predictions_joined["uncertainty_scope"].isin(["area_and_yield", "area_point_yield_only"])
    predictions_joined.loc[area_forecast_mask, "predicted_area_1000_ha"] = np.nan
    for model_col, model_name in [("pred_Ridge_Delta", "Ridge"),
                                   ("pred_RandomForest_L1_LogDelta", "RandomForest"),
                                   ("pred_XGBoost_L1_LogDelta", "XGBoost"),
                                   ("pred_Climatology", "Climatology")]:
        model_mask = area_forecast_mask & (predictions_joined["model"] == model_name)
        predictions_joined.loc[model_mask, "predicted_area_1000_ha"] = predictions_joined.loc[model_mask, model_col]

    # Check for negative area predictions and flag them (after predicted_area_1000_ha is set)
    negative_area_flag = predictions_joined["predicted_area_1000_ha"] < 0
    predictions_joined["negative_area_prediction"] = negative_area_flag
    # Flag negative yield anomalies (do not silently clip)
    predictions_joined["negative_yield_anomaly"] = predictions_joined["actual_yield_anomaly"] < 0
    # Set sampling_assumption based on uncertainty scope
    predictions_joined["sampling_assumption"] = "historical_area_yield_only_historical"
    ay_mask = predictions_joined["uncertainty_scope"] == "area_and_yield"
    predictions_joined.loc[ay_mask, "sampling_assumption"] = "historical_area_yield_and_yield"

    # For yield_only rows (CatBoost): use latest available pre-forecast-year area from ML dataset
    # to avoid same-year area leakage; set as conditional area forecast
    yield_only_mask = predictions_joined["uncertainty_scope"] == "yield_only"
    predictions_joined.loc[yield_only_mask, "predicted_area_1000_ha"] = np.nan
    # Compute pre-forecast year area: find the most recent year < test_year for each (district_code, crop)
    for idx in predictions_joined[yield_only_mask].index:
        dc = predictions_joined.loc[idx, "district_code"]
        crop = predictions_joined.loc[idx, "crop"]
        test_year = predictions_joined.loc[idx, "year"]
        # Look up in ML dataset for earlier years
        ml_mask = (ml_dataset_df["district_code"] == dc) & \
                  (ml_dataset_df["crop"] == crop) & \
                  (ml_dataset_df["year"] < test_year)
        ml_matches = ml_dataset_df[ml_mask].sort_values("year", ascending=False)
        if len(ml_matches) > 0:
            pre_forecast_area = ml_matches.iloc[0]["area_1000_ha"]
            predictions_joined.loc[idx, "predicted_area_1000_ha"] = pre_forecast_area
        # else: remain NaN (should not happen with sufficient data)

    # Add conditional_area_forecast flag: True when predicted_area_1000_ha differs from same-year area_1000_ha
    predictions_joined["conditional_area_forecast"] = False
    # For yield_only rows where we found a pre-forecast year area, flag as conditional
    yomask = predictions_joined["uncertainty_scope"] == "yield_only"
    has_preforecast = predictions_joined.loc[yomask, "predicted_area_1000_ha"] != predictions_joined.loc[yomask, "area_1000_ha"]
    predictions_joined.loc[yomask & has_preforecast, "conditional_area_forecast"] = True
    # For area_and_yield rows, flag when using model-predicted area vs same-year actual area
    ay_mask = predictions_joined["uncertainty_scope"] == "area_and_yield"
    has_pred_area = predictions_joined.loc[ay_mask, "predicted_area_1000_ha"] != predictions_joined.loc[ay_mask, "area_1000_ha"]
    predictions_joined.loc[ay_mask & has_pred_area, "conditional_area_forecast"] = True

    # area_pi_low_80 and area_pi_high_80: area prediction interval endpoints
    # Use model-specific prediction bounds from Issue #49 per model; do not reuse Ridge predictions for other models
    predictions_joined["area_pi_low_80"] = np.nan
    predictions_joined["area_pi_high_80"] = np.nan
    ay_mask = predictions_joined["uncertainty_scope"] == "area_and_yield"
    # Map each model to its own prediction interval columns from Issue #49
    area_interval_map = {
        "Ridge": ("pred_Ridge_Delta_pi_low", "pred_Ridge_Delta_pi_high"),
        "RandomForest": ("pred_RandomForest_L1_LogDelta_pi_low", "pred_RandomForest_L1_LogDelta_pi_high"),
        "XGBoost": ("pred_XGBoost_L1_LogDelta_pi_low", "pred_XGBoost_L1_LogDelta_pi_high"),
        "HistGBR": ("pred_HistGBR_L1_LogDelta_pi_low", "pred_HistGBR_L1_LogDelta_pi_high"),
    }
    for model_name, (low_col, high_col) in area_interval_map.items():
        model_mask = ay_mask & (predictions_joined["model"] == model_name)
        if low_col in predictions_joined.columns and high_col in predictions_joined.columns:
            predictions_joined.loc[model_mask, "area_pi_low_80"] = predictions_joined.loc[model_mask, low_col]
            predictions_joined.loc[model_mask, "area_pi_high_80"] = predictions_joined.loc[model_mask, high_col]
    # Enforce area_pi_low_80 <= area_pi_high_80 for all eligible rows
    interval_mask = predictions_joined["area_pi_low_80"].notna() & predictions_joined["area_pi_high_80"].notna()
    # If low > high, swap to maintain invariant; NaN bounds are preserved
    swap_mask = interval_mask & (predictions_joined["area_pi_low_80"] > predictions_joined["area_pi_high_80"])
    if swap_mask.any():
        predictions_joined.loc[swap_mask, "area_pi_low_80"], predictions_joined.loc[swap_mask, "area_pi_high_80"] = \
            predictions_joined.loc[swap_mask, "area_pi_high_80"].copy(), \
            predictions_joined.loc[swap_mask, "area_pi_low_80"].copy()
    # Climatology has no formal prediction intervals in Issue #49; intervals remain NaN
    # This is intentional: do not manufacture or reuse Ridge bounds for Climatology

    # ---- Compute predicted production ----
    # predicted_production_1000_tons = predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000
    predictions_joined["predicted_production_1000_tons"] = (
        predictions_joined["predicted_area_1000_ha"] * predictions_joined["predicted_yield_kg_per_ha"] / 1000
    )

    # ---- Deterministic production scenario-range propagation ----
    # These are endpoint scenario envelopes, not probabilistic prediction intervals.
    # No distributional shape or area-yield independence assumption is imposed.
    predictions_joined["production_scenario_range_low_1000_tons"] = np.nan
    predictions_joined["production_scenario_range_high_1000_tons"] = np.nan

    ay_mask = predictions_joined["uncertainty_scope"] == "area_and_yield"
    fixed_mask = predictions_joined["uncertainty_scope"].isin(
        ["area_point_yield_only", "yield_only"]
    )

    # Combined scope: evaluate all four area/yield endpoint combinations.
    if ay_mask.any():
        area_low = predictions_joined.loc[ay_mask, "area_pi_low_80"].to_numpy(dtype=float)
        area_high = predictions_joined.loc[ay_mask, "area_pi_high_80"].to_numpy(dtype=float)
        yield_low = predictions_joined.loc[ay_mask, "yield_lower_80"].to_numpy(dtype=float)
        yield_high = predictions_joined.loc[ay_mask, "yield_upper_80"].to_numpy(dtype=float)

        valid = (
            np.isfinite(area_low) & np.isfinite(area_high)
            & np.isfinite(yield_low) & np.isfinite(yield_high)
            & (area_low <= area_high)
            & (yield_low <= yield_high)
        )

        combinations = np.stack([
            area_low * yield_low / 1000,
            area_low * yield_high / 1000,
            area_high * yield_low / 1000,
            area_high * yield_high / 1000,
        ], axis=1)

        low_values = np.min(combinations, axis=1)
        high_values = np.max(combinations, axis=1)
        row_indices = predictions_joined.index[ay_mask]
        predictions_joined.loc[row_indices[valid], "production_scenario_range_low_1000_tons"] = low_values[valid]
        predictions_joined.loc[row_indices[valid], "production_scenario_range_high_1000_tons"] = high_values[valid]

    # Fixed-area scopes: multiply the fixed area by both yield endpoints.
    if fixed_mask.any():
        fixed_area = predictions_joined.loc[
            fixed_mask, "predicted_area_1000_ha"
        ].to_numpy(dtype=float)
        yield_low = predictions_joined.loc[
            fixed_mask, "yield_lower_80"
        ].to_numpy(dtype=float)
        yield_high = predictions_joined.loc[
            fixed_mask, "yield_upper_80"
        ].to_numpy(dtype=float)

        valid = (
            np.isfinite(fixed_area)
            & np.isfinite(yield_low)
            & np.isfinite(yield_high)
            & (yield_low <= yield_high)
        )

        endpoint_a = fixed_area * yield_low / 1000
        endpoint_b = fixed_area * yield_high / 1000
        low_values = np.minimum(endpoint_a, endpoint_b)
        high_values = np.maximum(endpoint_a, endpoint_b)
        row_indices = predictions_joined.index[fixed_mask]
        predictions_joined.loc[row_indices[valid], "production_scenario_range_low_1000_tons"] = low_values[valid]
        predictions_joined.loc[row_indices[valid], "production_scenario_range_high_1000_tons"] = high_values[valid]

    predictions_joined["production_scenario_range_low_flag_negative"] = (
        predictions_joined["production_scenario_range_low_1000_tons"] < 0
    )
    predictions_joined["production_scenario_range_high_flag_negative"] = (
        predictions_joined["production_scenario_range_high_1000_tons"] < 0
    )

    n_negative_low = int(predictions_joined["production_scenario_range_low_flag_negative"].sum())
    n_negative_high = int(predictions_joined["production_scenario_range_high_flag_negative"].sum())
    if n_negative_low or n_negative_high:
        print(
            f"  FLAGGED scenario-range endpoints: {n_negative_low} negative lower; "
            f"{n_negative_high} negative upper (values preserved, not clipped)"
        )

    predictions_joined["interval_methodology"] = "not_available"
    predictions_joined.loc[ay_mask, "interval_methodology"] = "four_corner_endpoint_scenario_envelope"
    predictions_joined.loc[
        predictions_joined["uncertainty_scope"] == "area_point_yield_only",
        "interval_methodology"
    ] = "fixed_climatology_area_yield_endpoint_scenario_range"
    predictions_joined.loc[
        predictions_joined["uncertainty_scope"] == "yield_only",
        "interval_methodology"
    ] = "fixed_preforecast_area_yield_endpoint_scenario_range"

    # ---- Empirical coverage evaluation on held-out years ----
    # Compute whether the production interval covers the observed production
    # Separate coverage by uncertainty scope (area_and_yield vs yield_only)
    empirical_coverage = None
    n_coverage_obs = None
    coverage_by_year_model = []
    coverage_scope_metrics = {}  # per-scope: numerator, denominator, exclusions, percentage
    
    if "production_1000_tons" in ml_dataset_df.columns and \
       "production_scenario_range_low_1000_tons" in predictions_joined.columns and \
       "production_scenario_range_high_1000_tons" in predictions_joined.columns:
        # Join observed production
        coverage_df = predictions_joined.merge(
            ml_dataset_df[primary_key + ["production_1000_tons"]],
            on=primary_key,
            how="left"
        )
        # Add actual_production_1000_tons to predictions_joined from the merge
        predictions_joined["actual_production_1000_tons"] = coverage_df["production_1000_tons"]
        # Check coverage ONLY for rows with valid combined intervals and actual production
        valid_combined_mask = (
            (coverage_df["production_scenario_range_low_1000_tons"].notna()) &
            (coverage_df["production_scenario_range_high_1000_tons"].notna()) &
            (coverage_df["production_1000_tons"].notna())
        )
        coverage_df_valid = coverage_df[valid_combined_mask]
        
        # Calculate coverage independently for all three uncertainty scopes.
        for scope_name in (
            "area_and_yield",
            "area_point_yield_only",
            "yield_only",
        ):
            scope_mask = coverage_df["uncertainty_scope"] == scope_name
            scope_valid_mask = scope_mask & valid_combined_mask
            scope_valid_df = coverage_df.loc[scope_valid_mask]

            n_scope_total = int(scope_mask.sum())
            n_scope_eligible = len(scope_valid_df)
            n_scope_excluded = n_scope_total - n_scope_eligible

            if n_scope_eligible > 0:
                scope_covered_mask = (
                    (scope_valid_df["production_scenario_range_low_1000_tons"] <= scope_valid_df["production_1000_tons"])
                    & (scope_valid_df["production_1000_tons"] <= scope_valid_df["production_scenario_range_high_1000_tons"])
                )
                n_scope_covered = int(scope_covered_mask.sum())
                scope_coverage_rate = n_scope_covered / n_scope_eligible
            else:
                n_scope_covered = 0
                scope_coverage_rate = None

            coverage_scope_metrics[scope_name] = {
                "n_total": n_scope_total,
                "n_eligible": n_scope_eligible,
                "n_covered": n_scope_covered,
                "n_excluded": n_scope_excluded,
                "coverage_percentage": (
                    scope_coverage_rate * 100
                    if scope_coverage_rate is not None else None
                ),
            }
        if len(coverage_df_valid) > 0:
            coverage_mask = (
                (coverage_df_valid["production_scenario_range_low_1000_tons"] <= coverage_df_valid["production_1000_tons"]) &
                (coverage_df_valid["production_1000_tons"] <= coverage_df_valid["production_scenario_range_high_1000_tons"])
            )
            empirical_coverage = coverage_mask.sum() / len(coverage_df_valid)
            n_with_prod = coverage_df_valid["production_1000_tons"].notna().sum()
            print(f"\nEmpirical production scenario-range coverage (valid combined forecast rows with observed production): "
                  f"{empirical_coverage*100:.1f}% ({empirical_coverage:.2f} "
                  f"among {n_with_prod} observations with valid combined forecast and production)")
        else:
            n_with_prod = 0
            print("\nNo rows with valid combined forecast intervals and observed production for coverage evaluation")
        
        # Initialize scenario_range_covers_actual as nullable boolean with NA default
        predictions_joined["scenario_range_covers_actual"] = pd.NA
        
        # Set coverage only for eligible rows (valid combined forecast + observed production)
        eligible_mask = valid_combined_mask.copy()
        # True when production is inside the scenario range
        in_interval = (
            (coverage_df["production_scenario_range_low_1000_tons"][eligible_mask] <= coverage_df["production_1000_tons"][eligible_mask]) &
            (coverage_df["production_1000_tons"][eligible_mask] <= coverage_df["production_scenario_range_high_1000_tons"][eligible_mask])
        )
        # Set True for covered, False for uncovered, keep NA for ineligible
        pred_covered = pd.Series(pd.NA, index=predictions_joined.index, dtype="boolean")
        pred_covered.loc[eligible_mask.to_numpy()] = in_interval.to_numpy(dtype=bool)
        predictions_joined["scenario_range_covers_actual"] = pred_covered
        
        # Count coverage metrics for reporting
        n_eligible = int(eligible_mask.sum())
        n_coverage_obs = n_eligible
        n_covered = int(pred_covered.eq(True).sum())
        n_excluded = int((~eligible_mask).sum())
        n_total = len(predictions_joined)
        
        # Also compute production_scenario_range_covered for backward compatibility
        # Map: True->True, False->False, NA->NaN
        prod_covered_val = predictions_joined["scenario_range_covers_actual"].copy()
        prod_covered_val = prod_covered_val.where(pd.notna(prod_covered_val), None)
        predictions_joined["production_scenario_range_covered"] = prod_covered_val.values
        
        # Coverage by year and model pairing
        if len(coverage_df_valid) > 0:
            for year_val in sorted(coverage_df_valid["year"].unique()):
                year_data = coverage_df_valid[coverage_df_valid["year"] == year_val]
                for model_val in sorted(year_data["model"].unique()):
                    model_data = year_data[year_data["model"] == model_val]
                    if len(model_data) > 0:
                        cm = (
                            (model_data["production_scenario_range_low_1000_tons"] <= model_data["production_1000_tons"]) &
                            (model_data["production_1000_tons"] <= model_data["production_scenario_range_high_1000_tons"])
                        )
                        coverage_by_year_model.append({
                            "year": year_val,
                            "model": model_val,
                            "n_obs": len(model_data),
                            "coverage_rate": cm.sum() / len(model_data)
                        })

    # ---- Return coverage info alongside output ----
    coverage_info = {
        "empirical_coverage": empirical_coverage,
        "coverage_observations": n_coverage_obs,
        "coverage_by_year_model": coverage_by_year_model,
        "coverage_by_scope": coverage_scope_metrics
    }

    # ---- Select and order output columns ----
    output_cols = [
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
        "predicted_yield_flag_negative",
        "production_scenario_range_low_flag_negative", "production_scenario_range_high_flag_negative",
        "pi_lower_80", "pi_upper_80",
        "residual",
        "conditional_area_forecast"
    ]

    # Only include columns that exist
    existing_output_cols = [c for c in output_cols if c in predictions_joined.columns]
    predictions_output = predictions_joined[existing_output_cols].copy()

    return predictions_output, coverage_info


def save_production_forecast(
    df: pd.DataFrame,
    results_dir: str = RESULTS_DIR,
    filename: str = "production_forecast_v1.csv"
) -> str:
    """Save the production forecast output."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    df.to_csv(path, index=False)
    print(f"\n[SAVED] Production forecast: {path} ({len(df)} rows)")
    return path


def generate_metrics_report(
    df: pd.DataFrame,
    coverage_n: int = None,
    coverage_rate: float = None,
    coverage_by_scope: dict = None,
) -> dict:
    """Generate a metrics report from the production forecast output."""
    report = {
        "total_observations": len(df),
        "observations_with_area": int(df["area_1000_ha"].notna().sum()) if "area_1000_ha" in df.columns else 0,
        "observations_with_production": int(df["predicted_production_1000_tons"].notna().sum()) if "predicted_production_1000_tons" in df.columns else 0,
        "observations_with_yield_interval": int(df["pi_lower_80"].notna().sum()) if "pi_lower_80" in df.columns else 0,
        "negative_yield_flags": int(df["predicted_yield_flag_negative"].sum()) if "predicted_yield_flag_negative" in df.columns else 0,
        "negative_pi_lower_flags": int(df["production_scenario_range_low_flag_negative"].sum()) if "production_scenario_range_low_flag_negative" in df.columns else 0,
        "negative_pi_upper_flags": int(df["production_scenario_range_high_flag_negative"].sum()) if "production_scenario_range_high_flag_negative" in df.columns else 0,
    }

    # Coverage from pre-computed values; actual production is an evaluation outcome, never a model input.
    if coverage_rate is not None:
        report["empirical_production_scenario_range_coverage"] = coverage_rate
    if coverage_by_scope is not None:
        report["coverage_by_scope"] = coverage_by_scope
    if coverage_n is not None:
        report["coverage_observations"] = int(coverage_n)

    # Coverage numerator/denominator/exclusions
    n_total = len(df)
    if "scenario_range_covers_actual" in df.columns:
        n_eligible = int(df["scenario_range_covers_actual"].notna().sum())
        n_covered = int(df["scenario_range_covers_actual"].fillna(False).astype(bool).sum())
    else:
        n_eligible = 0
        n_covered = 0
    n_excluded = n_total - n_eligible
    report["coverage_numerator"] = n_covered
    report["coverage_denominator"] = n_eligible
    report["coverage_exclusions"] = n_excluded

    # By model breakdown
    if "model" in df.columns:
        model_stats = df.groupby("model").agg(
            n_obs=("predicted_production_1000_tons", "count"),
            mean_production=("predicted_production_1000_tons", "mean"),
            coverage_rate=("scenario_range_covers_actual", "mean")
        ).reset_index()
        report["by_model"] = model_stats.to_dict(orient="records")

    return report


def main(output_dir: str = RESULTS_DIR):
    """Run the Issue #51 production forecast pipeline."""
    # 1. Load data
    predictions_df = load_issue50_predictions(RESULTS_DIR)
    ml_dataset_df = load_ml_yield_dataset()

    # Load anomalies for baseline_mean if needed
    try:
        anomalies_df = load_yield_anomalies_forward_chaining()
    except FileNotFoundError:
        anomalies_df = None
        print("  Note: yield_anomalies_forward_chaining_v1.csv not available; "
              "baseline_mean will be taken from ML dataset join")

    # 2. Compute production forecast
    forecast_df, coverage_info = compute_production_forecast(
        predictions_df=predictions_df,
        ml_dataset_df=ml_dataset_df,
        anomalies_df=anomalies_df,
        area_proxy="historical_area"
    )

    # 3. Save output
    output_path = save_production_forecast(forecast_df, output_dir, "production_forecast_v1.csv")

    # 4. Generate and print metrics report
    report = generate_metrics_report(
    forecast_df,
        coverage_n=coverage_info["coverage_observations"],
        coverage_rate=coverage_info["empirical_coverage"],
        coverage_by_scope=coverage_info["coverage_by_scope"],
    )
    print("\n" + "=" * 70)
    print("Issue #51 Metrics Report")
    print("=" * 70)
    for key, value in report.items():
        print(f"  {key}: {value}")

    # 5. Print formula summary
    print("\n" + "=" * 70)
    print("Formula Summary")
    print("=" * 70)
    print("  predicted_yield_kg_per_ha = baseline_mean_kg_per_ha + predicted_yield_anomaly_kg_per_ha")
    print("  predicted_production_1000_tons = predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000")
    print("  Production scenario range = minimum and maximum of endpoint combinations")
    print("  area_and_yield: four area/yield endpoint combinations; no independence assumption")
    print("  area_point_yield_only: fixed Climatology area point estimate; yield endpoints")
    print("  yield_only: fixed pre-forecast area; yield endpoints")
    print("  Labels: exploratory scenario ranges; not probabilistic or calibrated 80% guarantees")

    return forecast_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Issue #51 production forecast pipeline.")
    parser.add_argument("--output-dir", default=RESULTS_DIR, help="Directory for the generated production forecast CSV.")
    args = parser.parse_args()
    result_df = main(output_dir=args.output_dir)
