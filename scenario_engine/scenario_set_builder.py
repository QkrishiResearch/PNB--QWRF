"""C4 weighted weather-insurance scenario set with duplicate coalescing."""

import pandas as pd

from scenario_engine.weather_scenarios import build_weather_scenarios
from scenario_engine.insurance_scenarios import INSURANCE_SCENARIOS


def build_scenario_set(weather_scenarios, insurance_scenarios=None):
    if insurance_scenarios is None:
        insurance_scenarios = INSURANCE_SCENARIOS

    weather = weather_scenarios.copy()
    insurance = pd.DataFrame(insurance_scenarios).copy()

    if weather.empty or insurance.empty:
        raise ValueError("Weather and insurance scenario inputs must not be empty.")

    for frame, label in [(weather, "weather"), (insurance, "insurance")]:
        required = {"scenario_id", "weight"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing {label} scenario columns: {sorted(missing)}")
        if frame["scenario_id"].duplicated().any():
            raise ValueError(f"Duplicate {label} scenario IDs.")
        if frame["weight"].isna().any() or (frame["weight"] < 0).any():
            raise ValueError(f"Invalid {label} scenario weights.")
        if abs(float(frame["weight"].sum()) - 1.0) > 1e-12:
            raise ValueError(f"{label} scenario weights must sum to one.")

    # Columns both sides share (e.g. assumption_type, weight_basis) get explicit
    # prefixes instead of pandas' ambiguous _x/_y suffixes.
    shared = (set(weather.columns) & set(insurance.columns)) - {"scenario_id", "weight"}
    weather = weather.rename(columns={
        "scenario_id": "weather_scenario_id",
        "weight": "weather_weight",
        **{c: f"weather_{c}" for c in shared},
    })
    insurance = insurance.rename(columns={
        "scenario_id": "insurance_scenario_id",
        "weight": "insurance_weight",
        **{c: f"insurance_{c}" for c in shared},
    })

    weather["_join_key"] = 1
    insurance["_join_key"] = 1
    combined = weather.merge(insurance, on="_join_key").drop(columns="_join_key")

    combined["scenario_id"] = (
        combined["weather_scenario_id"] + "__" +
        combined["insurance_scenario_id"]
    )
    # Product weights assume weather and insurance outcomes are independent.
    # In practice claim delays and exclusions may rise after severe events.
    combined["weight"] = (
        combined["weather_weight"] * combined["insurance_weight"]
    )
    combined["independence_assumed"] = True

    # Exact duplicate-signature coalescing:
    # only rows with identical weather and insurance scenario IDs are merged.
    # The current Cartesian product is unique, so every row is retained.
    signature = ["weather_scenario_id", "insurance_scenario_id"]
    aggregations = {
        column: "first"
        for column in combined.columns
        if column not in signature + ["weight", "scenario_id"]
    }
    aggregations["weight"] = "sum"
    reduced = (
        combined.groupby(signature, as_index=False, dropna=False)
        .agg(aggregations)
    )
    reduced["scenario_id"] = (
        reduced["weather_scenario_id"] + "__" +
        reduced["insurance_scenario_id"]
    )

    reduced["reduction_method"] = "exact_duplicate_signature_coalescing"
    reduced["reduction_note"] = (
        "No distinct scenarios removed; duplicate signatures only are merged."
    )
    reduced["qubo_note"] = (
        "Weighted-sum scenario coefficients add no scenario qubits; "
        "no arbitrary scenario-size cap is applied."
    )

    if abs(float(reduced["weight"].sum()) - 1.0) > 1e-12:
        raise AssertionError("C4 scenario weights do not sum to one.")

    return reduced.sort_values("scenario_id").reset_index(drop=True)


def main():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    weather_path = root / "weather_feature_engineering" / "weather_stress_features_v1.csv"
    cyclone_path = root / "cyclone_catalogue" / "cyclone_district_map_v1.csv"

    weather_data = pd.read_csv(weather_path)
    cyclone_map = pd.read_csv(cyclone_path)

    from scenario_engine.weather_scenarios import build_cyclone_severity

    weather_scenarios = build_weather_scenarios(weather_data)
    cyclone_severity = build_cyclone_severity(weather_data, cyclone_map)
    scenario_set = build_scenario_set(weather_scenarios)

    out = Path(__file__).resolve().parent
    weather_scenarios.to_csv(out / "weather_scenarios_c2_v1.csv", index=False)
    cyclone_severity.to_csv(out / "cyclone_severity_c2_v1.csv", index=False)
    scenario_set.to_csv(out / "scenario_set_v1.csv", index=False)

    print("C4 scenario count:", len(scenario_set))
    print("C4 total weight:", scenario_set["weight"].sum())
    print("Reduction method: exact duplicate-signature coalescing")
    print("Outputs written to:", out)


if __name__ == "__main__":
    main()
