
"""Cyclone exposure scenarios derived from the Issue #46 district map.

This module measures historical track-proximity exposure.
It does not estimate crop damage, cyclone landfall, or causal yield loss.
"""

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "season",
    "district_code",
    "district_name",
    "rule_tier",
    "min_distance_km",
    "distance_threshold_km",
    "max_imd_wind_kt_within",
}


def build_cyclone_exposure(district_map: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mapped cyclone events into one row per district."""

    missing = REQUIRED_COLUMNS - set(district_map.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = district_map.copy()

    if data.empty:
        raise ValueError("Cyclone district map is empty.")

    if data[
        ["district_code", "district_name", "event_id"]
    ].isna().any().any():
        raise ValueError(
            "District identifiers and event IDs cannot be missing."
        )

    if data.duplicated(["event_id", "district_code"]).any():
        raise ValueError(
            "Duplicate event_id and district_code pairs found."
        )

    if not data["rule_tier"].isin(["inside", "near"]).all():
        raise ValueError(
            "rule_tier must contain only 'inside' or 'near'."
        )

    data["min_distance_km"] = pd.to_numeric(
        data["min_distance_km"], errors="coerce"
    )

    data["max_imd_wind_kt_within"] = pd.to_numeric(
        data["max_imd_wind_kt_within"], errors="coerce"
    )

    if data["min_distance_km"].isna().any():
        raise ValueError(
            "Track distances must be present and numeric."
        )

    if (data["min_distance_km"] < 0).any():
        raise ValueError("Track distances cannot be negative.")

    if (data["max_imd_wind_kt_within"].dropna() < 0).any():
        raise ValueError("Observed wind values cannot be negative.")

    rows = []

    for district_code, group in data.groupby(
        "district_code", sort=True
    ):
        names = group["district_name"].unique()

        if len(names) != 1:
            raise ValueError(
                f"District {district_code} has inconsistent names."
            )

        observed_wind = group[
            "max_imd_wind_kt_within"
        ].dropna()

        rows.append({
            "district_code": int(district_code),
            "district_name": names[0],
            "mapped_event_count": int(
                group["event_id"].nunique()
            ),
            "inside_event_count": int(
                (group["rule_tier"] == "inside").sum()
            ),
            "near_event_count": int(
                (group["rule_tier"] == "near").sum()
            ),
            "minimum_track_distance_km": float(
                group["min_distance_km"].min()
            ),
            "maximum_observed_wind_kt": (
                float(observed_wind.max())
                if not observed_wind.empty
                else np.nan
            ),
            "missing_wind_event_count": int(
                group["max_imd_wind_kt_within"].isna().sum()
            ),
            "cyclone_exposure_eligible": True,
            "exposure_interpretation": (
                "mapped_track_proximity_not_crop_damage"
            ),
        })

    result = pd.DataFrame(rows).sort_values(
        "district_code"
    ).reset_index(drop=True)

    if not (
        result["inside_event_count"]
        + result["near_event_count"]
        == result["mapped_event_count"]
    ).all():
        raise AssertionError(
            "Inside and near counts do not reconcile."
        )

    return result


def add_unmapped_districts(
    exposure: pd.DataFrame,
    project_districts: pd.DataFrame,
) -> pd.DataFrame:
    """Include project districts without mapped cyclone events."""

    required = {"district_code", "district_name"}
    missing = required - set(project_districts.columns)

    if missing:
        raise ValueError(
            f"Project district file missing columns: {sorted(missing)}"
        )

    districts = project_districts[
        ["district_code", "district_name"]
    ].copy()

    if districts.isna().any().any():
        raise ValueError(
            "Project district codes and names cannot be missing."
        )

    if districts["district_code"].duplicated().any():
        raise ValueError(
            "Project district codes must be unique."
        )

    if districts["district_name"].duplicated().any():
        raise ValueError(
            "Project district names must be unique."
        )

    result = districts.merge(
        exposure,
        on=["district_code", "district_name"],
        how="left",
        validate="one_to_one",
    )

    count_columns = [
        "mapped_event_count",
        "inside_event_count",
        "near_event_count",
        "missing_wind_event_count",
    ]

    result[count_columns] = (
        result[count_columns].fillna(0).astype(int)
    )

    result["cyclone_exposure_eligible"] = (
        result["cyclone_exposure_eligible"]
        .fillna(False)
        .astype(bool)
    )

    result["exposure_interpretation"] = (
        result["exposure_interpretation"].fillna(
            "no_mapped_event_under_issue_46_rule"
        )
    )

    result = result.sort_values(
        "district_code"
    ).reset_index(drop=True)

    return result


def load_project_districts(path: Path) -> pd.DataFrame:
    """Load unique project districts from the district-year dataset."""

    frame = pd.read_csv(
        path,
        usecols=["district_code", "district_name"],
    )

    if frame[["district_code", "district_name"]].isna().any().any():
        raise ValueError(
            "District-year source contains missing district identifiers."
        )

    # Ensure each district code always maps to exactly one name.
    names_per_code = frame.groupby(
        "district_code"
    )["district_name"].nunique()

    if (names_per_code != 1).any():
        raise ValueError(
            "A district code maps to multiple district names."
        )

    # Ensure each district name maps to exactly one code.
    codes_per_name = frame.groupby(
        "district_name"
    )["district_code"].nunique()

    if (codes_per_name != 1).any():
        raise ValueError(
            "A district name maps to multiple district codes."
        )

    # Remove repeated years: retain one row per district.
    districts = (
        frame.drop_duplicates(
            subset=["district_code", "district_name"]
        )
        .sort_values("district_code")
        .reset_index(drop=True)
    )

    return districts


def main():
    root = Path(__file__).resolve().parent.parent

    map_path = (
        root
        / "cyclone_catalogue"
        / "cyclone_district_map_v1.csv"
    )

    districts_path = (
        root
        / "weather_feature_engineering"
        / "weather_anomalies_forward_chaining_v1.csv"
    )

    output_path = (
        Path(__file__).resolve().parent
        / "cyclone_exposure_c2_v1.csv"
    )

    # Load Issue #46 mapped cyclone records.
    district_map = pd.read_csv(map_path)

    # Load unique district master from the district-year dataset.
    project_districts = load_project_districts(districts_path)

    # Aggregate mapped cyclone exposure.
    exposure = build_cyclone_exposure(district_map)

    # Add project districts without mapped cyclone events.
    result = add_unmapped_districts(
        exposure,
        project_districts,
    )

    # Validate the project district coverage.
    if len(result) != len(project_districts):
        raise AssertionError(
            "Output district count does not match project district count."
        )

    if result["district_code"].duplicated().any():
        raise AssertionError(
            "Duplicate district codes in final output."
        )

    # Save output.
    result.to_csv(output_path, index=False)

    print("=" * 65)
    print("CYCLONE EXPOSURE SCENARIO OUTPUT")
    print("=" * 65)

    print("Output file:", output_path)
    print("Project districts:", len(result))
    print(
        "Unique district codes:",
        result["district_code"].nunique(),
    )
    print(
        "Eligible districts:",
        int(result["cyclone_exposure_eligible"].sum()),
    )
    print(
        "Ineligible districts:",
        int((~result["cyclone_exposure_eligible"]).sum()),
    )
    print(
        "Total mapped district-event records:",
        int(result["mapped_event_count"].sum()),
    )
    print(
        "Missing mapped wind records:",
        int(result["missing_wind_event_count"].sum()),
    )

    print("\nDistrict-level exposure:")
    print(
        result[
            [
                "district_code",
                "district_name",
                "mapped_event_count",
                "inside_event_count",
                "near_event_count",
                "maximum_observed_wind_kt",
                "missing_wind_event_count",
                "cyclone_exposure_eligible",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
