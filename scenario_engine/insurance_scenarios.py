"""C3 insurance scenarios based on the existing R2 classification.

No actual claim amounts, payout rates, or processing-time observations
are available in R2. Payout and delay outcomes are therefore represented
as explicitly uncalibrated scenario parameters.

Scenarios are insurance outcomes (paid, paid late, excluded). Coverage
status from R2 is a per-account fact, reported in a separate coverage-group
table, and is never weighted as if it were uncertain.
"""

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "crop_insurance_available",
    "insurance_status",
    "insurance_30day_window_applied",
    "insurance_data_source",
}

VALID_STATUSES = {
    "insured_active",
    "expiring_within_30_days",
    "expired",
    "pending",
    "uninsured",
}

# C3 scenarios are uncertain insurance OUTCOMES for a loss event. Coverage
# status is not a scenario: it is a known fact about each account (from R2) and
# enters Problem A per account group (kappa_g). COVERAGE_GROUP_TREATMENT says how
# each outcome applies to each coverage group.
#
# Weights are equal experimental design weights, not measured probabilities.
# No claim, payout or processing-time data exist in R2.
INSURANCE_SCENARIOS = [
    {
        "scenario_id": "C3_PAYOUT_AS_COVERED",
        "payout_treatment": "covered_claim_paid",
        "delay_days": 0,
        "exclusion_treatment": "no_exclusion",
        "weight": 1 / 3,
        "assumption_type": "experimental_design_parameter",
    },
    {
        "scenario_id": "C3_PAYOUT_DELAYED",
        "payout_treatment": "covered_claim_paid_late",
        "delay_days": 60,
        "exclusion_treatment": "no_exclusion",
        "weight": 1 / 3,
        "assumption_type": "experimental_design_parameter",
    },
    {
        "scenario_id": "C3_CLAIM_EXCLUDED",
        "payout_treatment": "no_payout",
        "delay_days": None,
        "exclusion_treatment": "claim_excluded_or_rejected",
        "weight": 1 / 3,
        "assumption_type": "experimental_design_parameter",
    },
]

# How each outcome scenario applies to a coverage group.
COVERAGE_GROUP_TREATMENT = {
    "active": "outcome_scenario_applies",
    "expiring": "outcome_scenario_applies_if_loss_before_expiry_claim_needs_verification",
    "pending": "no_payout_in_any_scenario_coverage_not_yet_active",
    "no_active_coverage": "no_payout_in_any_scenario",
}


def validate_insurance_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate R2 classification data without exposing account identifiers."""

    missing = REQUIRED_COLUMNS - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required insurance columns: {sorted(missing)}"
        )

    frame = data.copy()

    if frame.empty:
        raise ValueError("Insurance classification input is empty.")

    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required insurance classification values are missing.")

    invalid = set(frame["insurance_status"]) - VALID_STATUSES

    if invalid:
        raise ValueError(f"Unknown insurance statuses: {sorted(invalid)}")

    if not frame["crop_insurance_available"].isin(["Y", "N"]).all():
        raise ValueError("Insurance availability must be Y or N.")

    if not frame["insurance_data_source"].isin(["real", "synthetic"]).all():
        raise ValueError("Invalid insurance data provenance.")

    return frame


def classify_coverage(status: str) -> str:
    """Map R2 status to a scenario coverage group."""

    mapping = {
        "insured_active": "active",
        "expiring_within_30_days": "expiring",
        "pending": "pending",
        "expired": "no_active_coverage",
        "uninsured": "no_active_coverage",
    }

    return mapping[status]


def build_coverage_group_table(
    insurance_data: pd.DataFrame,
) -> pd.DataFrame:
    """Count R2 accounts per coverage group and state how outcomes apply.

    Aggregate only: no account references are exported.
    """

    frame = validate_insurance_data(insurance_data)
    frame["coverage_group"] = frame["insurance_status"].map(classify_coverage)
    total_records = len(frame)
    rows = []
    for group, treatment in COVERAGE_GROUP_TREATMENT.items():
        count = int((frame["coverage_group"] == group).sum())
        rows.append({
            "coverage_group": group,
            "outcome_treatment": treatment,
            "record_count": count,
            "record_share": count / total_records,
            "total_classified_records": total_records,
        })
    return pd.DataFrame(rows)


def build_insurance_scenarios(
    insurance_data: pd.DataFrame,
) -> pd.DataFrame:
    """Build the C3 outcome scenarios, annotated with R2 provenance counts.

    Aggregate only: no account references are exported.
    """

    frame = validate_insurance_data(insurance_data)
    source_counts = frame["insurance_data_source"].value_counts().to_dict()

    rows = []
    for scenario in INSURANCE_SCENARIOS:
        rows.append({
            **scenario,
            "total_classified_records": len(frame),
            "synthetic_source_records": int(source_counts.get("synthetic", 0)),
            "real_source_records": int(source_counts.get("real", 0)),
            "payout_rate": None,
            "payout_amount": None,
            "delay_is_observed": False,
            "payout_is_observed": False,
        })

    result = pd.DataFrame(rows)

    if not abs(result["weight"].sum() - 1.0) < 1e-12:
        raise AssertionError("C3 scenario design weights must sum to 1.")

    return result


DEFAULT_PORTFOLIO = Path("asset_class_forecast") / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"


def load_r2_classification(root: Path, classification: Path | None, portfolio: Path) -> pd.DataFrame:
    """R2 insurance classification: read an existing R2 output, or run R2 now.

    By default R2 is run on the v7 test portfolio (the accounts R3/R5 score) into a
    temporary folder, so the C3 outputs reproduce from a clean checkout. R2 needs
    QWRF_PSEUDONYM_KEY for its account_ref column; C3 exports aggregates only, so the
    key does not affect the C3 files.
    """
    if classification is not None:
        return pd.read_csv(classification)
    import tempfile

    from risk_layer.exposure_aggregation import run_insurance_classification

    with tempfile.TemporaryDirectory() as tmp:
        run_insurance_classification(
            portfolio_path=root / portfolio,
            output_dir=tmp,
            portfolio_insurance_source="synthetic",
        )
        return pd.read_csv(Path(tmp) / "insurance_classification_v1.csv")


def main(argv: list[str] | None = None):
    import argparse

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build the C3 insurance scenarios and coverage groups.")
    parser.add_argument("--r2-classification", type=Path, default=None,
                        help="Existing R2 insurance_classification_v1.csv; default: run R2 on --portfolio.")
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_PORTFOLIO,
                        help="Portfolio for R2 when --r2-classification is not given (repo-relative).")
    args = parser.parse_args(argv)

    output_path = (
        Path(__file__).resolve().parent
        / "insurance_scenarios_c3_v1.csv"
    )

    insurance_data = load_r2_classification(root, args.r2_classification, args.portfolio)

    scenarios = build_insurance_scenarios(insurance_data)
    coverage_groups = build_coverage_group_table(insurance_data)

    scenarios.to_csv(output_path, index=False)
    coverage_groups.to_csv(
        output_path.with_name("insurance_coverage_groups_c3_v1.csv"),
        index=False,
    )

    print("=" * 65)
    print("C3 INSURANCE SCENARIO OUTPUT")
    print("=" * 65)
    print("Output:", output_path)
    print("Scenarios:", len(scenarios))
    print("Design weights:", scenarios["weight"].sum())
    print("\nScenario summary:")
    print(
        scenarios[
            [
                "scenario_id",
                "payout_treatment",
                "delay_days",
                "weight",
                "assumption_type",
            ]
        ].to_string(index=False)
    )

    print("\nNo account references exported.")
    print("Payout amounts and rates remain unspecified.")


if __name__ == "__main__":
    main()
