"""C2 weather scenarios derived from 2015-2019 anomaly distributions."""

from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_COLUMNS = {
    "rainfall_z": "kharif__rain_sum__anomaly_z",
    "dry_spell_z": "kharif__longest_dry__anomaly_z",
    "extreme_rain_z": "kharif__max_5day_rain__anomaly_z",
    "temperature_z": "kharif__tmax_mean__anomaly_z",
    "hot_days_z": "kharif__hot_days__anomaly_z",
}

REQUIRED_WEATHER = {
    "district_code", "year", *WEATHER_COLUMNS.values()
}

# Equal design weights. They are NOT probabilities: five of six scenarios are
# stress cases, so an expectation over these weights is a stress-weighted
# average, not an expected outcome. Replace with frequency-based weights before
# reading any weighted result as "expected".
SCENARIO_WEIGHTS = {
    "C2_BASELINE": 1 / 6,
    "C2_DRY_KHARIF": 1 / 6,
    "C2_HEAVY_RAIN_FLOOD": 1 / 6,
    "C2_HEAT_STRESS": 1 / 6,
    "C2_CYCLONE": 1 / 6,
    "C2_COMPOUND_DRY_HEAT": 1 / 6,
}


def _quantile(series, q, label):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No observed values available for {label}; refusing to impute.")
    return float(values.quantile(q))


def validate_weather_data(data):
    missing = REQUIRED_WEATHER - set(data.columns)
    if missing:
        raise ValueError(f"Missing weather columns: {sorted(missing)}")

    frame = data.copy()
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame = frame[frame["year"].between(2015, 2019)]

    if frame.empty:
        raise ValueError("No 2015-2019 weather observations found.")

    if frame["district_code"].isna().any():
        raise ValueError("Missing district_code in weather input.")

    return frame


def build_weather_scenarios(weather_data):
    """Build six statewide stress definitions from pooled district-year z scores.

    Quantiles are pooled across available district-year observations in 2015-2019.
    Missing observations are excluded from each quantile, never replaced by zero.
    The compound case is a constructed stress test, not a historically observed
    joint event or a causal yield-loss estimate.
    """
    frame = validate_weather_data(weather_data)

    q10 = {
        key: _quantile(frame[column], 0.10, column)
        for key, column in WEATHER_COLUMNS.items()
    }
    q90 = {
        key: _quantile(frame[column], 0.90, column)
        for key, column in WEATHER_COLUMNS.items()
    }

    definitions = [
        {
            "scenario_id": "C2_BASELINE",
            "rainfall_anomaly_z": 0.0,
            "dry_spell_anomaly_z": 0.0,
            "extreme_rain_anomaly_z": 0.0,
            "temperature_anomaly_z": 0.0,
            "hot_days_anomaly_z": 0.0,
            "scenario_interpretation": "reference_zero_anomaly",
        },
        {
            "scenario_id": "C2_DRY_KHARIF",
            "rainfall_anomaly_z": q10["rainfall_z"],
            "dry_spell_anomaly_z": q90["dry_spell_z"],
            "extreme_rain_anomaly_z": 0.0,
            "temperature_anomaly_z": 0.0,
            "hot_days_anomaly_z": 0.0,
            "scenario_interpretation": "low_rainfall_and_high_dry_spell_stress",
        },
        {
            "scenario_id": "C2_HEAVY_RAIN_FLOOD",
            "rainfall_anomaly_z": q90["rainfall_z"],
            "dry_spell_anomaly_z": 0.0,
            "extreme_rain_anomaly_z": q90["extreme_rain_z"],
            "temperature_anomaly_z": 0.0,
            "hot_days_anomaly_z": 0.0,
            "scenario_interpretation": "high_rainfall_and_high_five_day_rain_stress",
        },
        {
            "scenario_id": "C2_HEAT_STRESS",
            "rainfall_anomaly_z": 0.0,
            "dry_spell_anomaly_z": 0.0,
            "extreme_rain_anomaly_z": 0.0,
            "temperature_anomaly_z": q90["temperature_z"],
            "hot_days_anomaly_z": q90["hot_days_z"],
            "scenario_interpretation": "high_temperature_and_hot_days_stress",
        },
        {
            "scenario_id": "C2_CYCLONE",
            "rainfall_anomaly_z": 0.0,
            "dry_spell_anomaly_z": 0.0,
            "extreme_rain_anomaly_z": 0.0,
            "temperature_anomaly_z": 0.0,
            "hot_days_anomaly_z": 0.0,
            "scenario_interpretation": "cyclone_catalogue_or_explicit_wind_fallback",
        },
        {
            "scenario_id": "C2_COMPOUND_DRY_HEAT",
            "rainfall_anomaly_z": q10["rainfall_z"],
            "dry_spell_anomaly_z": q90["dry_spell_z"],
            "extreme_rain_anomaly_z": 0.0,
            "temperature_anomaly_z": q90["temperature_z"],
            "hot_days_anomaly_z": q90["hot_days_z"],
            "scenario_interpretation": "constructed_compound_stress_not_observed_joint_event",
        },
    ]

    result = pd.DataFrame(definitions)
    result["weight"] = result["scenario_id"].map(SCENARIO_WEIGHTS)
    result["weight_basis"] = "equal_design_weight_not_probability"
    anomaly_columns = [
        "rainfall_anomaly_z",
        "dry_spell_anomaly_z",
        "extreme_rain_anomaly_z",
        "temperature_anomaly_z",
        "hot_days_anomaly_z",
    ]
    # Severity is a descriptive anomaly size (max |z|), NOT a multiplier on
    # stress probability. Using it as m_s in P = min(1, p x m_s) would zero out
    # the baseline. Problem A (Q1) must define its own multiplier mapping.
    result["severity_anomaly_z"] = result[anomaly_columns].abs().max(axis=1)
    result["stressed_dimensions"] = (result[anomaly_columns] != 0).sum(axis=1)
    result["severity_unit"] = "maximum_absolute_standardized_anomaly_z"
    result["severity_source"] = "pooled_2015_2019_district_year_quantiles"
    result["is_stress_probability_multiplier"] = False
    # Cyclone severity is district-specific wind (knots), not a z-score, so it
    # is left missing here and taken from cyclone_severity_c2_v1.csv.
    cyclone = result["scenario_id"] == "C2_CYCLONE"
    result.loc[cyclone, "severity_anomaly_z"] = np.nan
    result.loc[cyclone, "severity_unit"] = "district_wind_kt_see_cyclone_severity_c2_v1"
    result.loc[cyclone, "severity_source"] = "issue_46_catalogue_district_winds"
    result["historical_cooccurrence_claimed"] = False
    result["assumption_type"] = "experimental_stress_design"

    if len(result) != 6 or abs(result["weight"].sum() - 1.0) > 1e-12:
        raise AssertionError("C2 must contain six scenarios with weights summing to one.")

    return result


def build_cyclone_severity(weather_data, cyclone_map, fallback_wind_kt=90.0):
    """Create district cyclone severity using catalogue winds or stated fallback.

    The district map records track proximity/intersection, not verified landfall.
    The fallback applies only to districts that DO have mapped events but no
    usable wind value. Districts with no mapped event get no cyclone severity
    (missing, cyclone_exposed=False) rather than an invented 90 kt storm.
    """
    if fallback_wind_kt <= 0:
        raise ValueError("fallback_wind_kt must be positive.")

    required = {
        "event_id", "district_code", "rule_tier",
        "max_imd_wind_kt_within",
    }
    missing = required - set(cyclone_map.columns)
    if missing:
        raise ValueError(f"Missing cyclone-map columns: {sorted(missing)}")

    if not cyclone_map["rule_tier"].isin(["inside", "near"]).all():
        raise ValueError("Invalid cyclone rule_tier.")

    if cyclone_map.duplicated(["event_id", "district_code"]).any():
        raise ValueError("Duplicate cyclone event/district pairs.")

    districts = (
        weather_data[["district_code"]]
        .drop_duplicates()
        .sort_values("district_code")
    )

    rows = []
    for district_code in districts["district_code"]:
        group = cyclone_map[
            cyclone_map["district_code"] == district_code
        ].copy()

        winds = pd.to_numeric(
            group["max_imd_wind_kt_within"], errors="coerce"
        ).dropna()

        observed_max = float(winds.max()) if not winds.empty else None
        if group.empty:
            severity = None
            source = "no_mapped_cyclone_event"
        elif observed_max is not None:
            severity = observed_max
            source = "issue_46_district_catalogue_max_observed_wind"
        else:
            severity = float(fallback_wind_kt)
            source = f"explicit_fallback_parameter_{fallback_wind_kt:g}kt_mapped_event_without_wind"

        rows.append({
            "district_code": district_code,
            "mapped_event_count": int(len(group)),
            "inside_event_count": int((group["rule_tier"] == "inside").sum()),
            "near_event_count": int((group["rule_tier"] == "near").sum()),
            "maximum_observed_wind_kt": observed_max,
            "scenario_wind_severity_kt": severity,
            "cyclone_exposed": bool(len(group)),
            "severity_source": source,
            "landfall_verified": False,
            "interpretation": (
                "catalogue_track_intersection_or_proximity_only"
                if len(group)
                else "no_mapped_event_explicit_stress_fallback"
            ),
        })

    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    weather_path = root / "weather_feature_engineering" / "weather_stress_features_v1.csv"
    cyclone_path = root / "cyclone_catalogue" / "cyclone_district_map_v1.csv"

    if not weather_path.exists():
        raise FileNotFoundError(weather_path)
    if not cyclone_path.exists():
        raise FileNotFoundError(cyclone_path)

    weather = pd.read_csv(weather_path)
    cyclone = pd.read_csv(cyclone_path)

    scenarios = build_weather_scenarios(weather)
    cyclone_severity = build_cyclone_severity(weather, cyclone)

    out = Path(__file__).resolve().parent
    scenarios.to_csv(out / "weather_scenarios_c2_v1.csv", index=False)
    cyclone_severity.to_csv(out / "cyclone_severity_c2_v1.csv", index=False)

    print("C2 weather scenarios:", len(scenarios))
    print("C2 weather weights:", scenarios["weight"].sum())
    print("Cyclone district rows:", len(cyclone_severity))
    print("Verified landfalls:", int(cyclone_severity["landfall_verified"].sum()))
    print("Outputs written to:", out)


if __name__ == "__main__":
    main()
