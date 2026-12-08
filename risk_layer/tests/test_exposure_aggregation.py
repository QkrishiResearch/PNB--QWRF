"""Self-contained tests for R1 exposure aggregation."""

from pathlib import Path

import pandas as pd

from risk_layer.exposure_aggregation import (
    EXCLUDE_AMBIGUOUS_DISTRICT,
    EXCLUDE_AMBIGUOUS_STATE,
    EXCLUDE_MISSING_BALANCE,
    EXCLUDE_DUPLICATE_ACCOUNT,
    EXCLUDE_MISSING_ACCOUNT,
    EXCLUDE_MISSING_BRANCH,
    EXCLUDE_MISSING_SECTOR,
    EXCLUDE_NEGATIVE_BALANCE,
    EXCLUDE_OUTSIDE_PROJECT_SCOPE,
    _normalize_district_code,
    _pseudonymise_account,
    aggregate_exposure,
    build_normalized_pincode_lookup,
    build_pincode_district_lookup,
    classify_exclusion,
)


def _write_inputs(tmp_path: Path, portfolio: pd.DataFrame, geography: pd.DataFrame):
    portfolio_path = tmp_path / "portfolio.csv"
    geography_path = tmp_path / "geography.csv"
    portfolio.to_csv(portfolio_path, index=False)
    geography.to_csv(geography_path, index=False)
    return portfolio_path, geography_path


def _basic_portfolio(rows):
    return pd.DataFrame(
        {
            "pincode": [row.get("pincode", "110001") for row in rows],
            "branch ID": [row.get("branch ID", "BR101") for row in rows],
            "agri sector": [row.get("agri sector", "Horticulture") for row in rows],
            "balance outstanding": [row.get("balance outstanding", "1000") for row in rows],
            "account number": [row.get("account number", f"A{index}") for index, row in enumerate(rows)],
        }
    )


def _basic_geography(pincodes=("110001",)):
    return pd.DataFrame(
        {
            "pincode": list(pincodes),
            "mapping_status": ["mapped"] * len(pincodes),
            "district_code": ["510.0"] * len(pincodes),
            "canonical_district_name": ["DistrictA"] * len(pincodes),
        }
    )


def test_district_code_normalization_blank_nan_decimal_and_fraction(tmp_path):
    assert _normalize_district_code("") is None
    assert _normalize_district_code("   ") is None
    assert _normalize_district_code(float("nan")) is None
    assert _normalize_district_code("510") == 510
    assert _normalize_district_code("510.0") == 510
    assert _normalize_district_code("510.5") is None


def test_decimal_district_codes_are_mapped_consistently(tmp_path):
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110002"],
            "mapping_status": ["mapped", "mapped"],
            "district_code": ["510", "510.0"],
        }
    )
    assert build_pincode_district_lookup(geography) == {"110001": 510, "110002": 510}


def test_mapped_pincode_with_blank_or_fractional_code_is_ambiguous():
    blank = pd.DataFrame({"pincode": ["110001"], "mapping_status": ["mapped"], "district_code": [""]})
    fractional = pd.DataFrame({"pincode": ["110001"], "mapping_status": ["mapped"], "district_code": ["510.5"]})
    assert classify_exclusion("110001", blank) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert classify_exclusion("110001", fractional) == EXCLUDE_AMBIGUOUS_DISTRICT


def test_classify_mapped_returns_none():
    geography = _basic_geography()
    assert classify_exclusion("110001", geography) is None


def test_classify_ambiguous_state_mapping():
    geography = pd.DataFrame(
        {
            "pincode": ["110025"],
            "mapping_status": ["ambiguous_state"],
            "district_code": ["510.0"],
        }
    )
    assert classify_exclusion("110025", geography) == EXCLUDE_AMBIGUOUS_STATE


def test_ambiguous_state_mapping_excludes_only_that_pincode(tmp_path):
    geography = pd.DataFrame(
        {
            "pincode": ["110025", "110026"],
            "mapping_status": ["ambiguous_state", "mapped"],
            "district_code": ["510", "510"],
        }
    )
    portfolio = _basic_portfolio([
        {"pincode": "110025", "account number": "A1"},
        {"pincode": "110026", "account number": "A2"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    assert result["valid_rows"] == 1
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_AMBIGUOUS_STATE]


def test_ambiguous_district_mapping_excludes_only_that_pincode(tmp_path):
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110002"],
            "mapping_status": ["ambiguous_district", "mapped"],
            "district_code": ["510", "510"],
        }
    )
    portfolio = _basic_portfolio([
        {"pincode": "110001", "account number": "A1"},
        {"pincode": "110002", "account number": "A2"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    assert result["valid_rows"] == 1
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_AMBIGUOUS_DISTRICT]


def test_classify_outside_project_scope_mapping():
    geography = pd.DataFrame(
        {
            "pincode": ["110001"],
            "mapping_status": ["outside_project_scope"],
            "district_code": [""],
        }
    )
    assert classify_exclusion("110001", geography) == EXCLUDE_OUTSIDE_PROJECT_SCOPE
    assert classify_exclusion("999999", geography) == EXCLUDE_OUTSIDE_PROJECT_SCOPE


def test_conflicting_mapping_statuses_are_ambiguous_independent_of_row_order():
    forward = pd.DataFrame(
        {
            "pincode": ["110001", "110001"],
            "mapping_status": ["mapped", "ambiguous_state"],
            "district_code": ["510", "510"],
        }
    )
    reversed_rows = forward.iloc[::-1].reset_index(drop=True)

    assert classify_exclusion("110001", forward) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert classify_exclusion("110001", reversed_rows) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert build_pincode_district_lookup(forward) == {}
    assert build_pincode_district_lookup(reversed_rows) == {}


def test_null_mapping_status_does_not_conflict_with_mapped():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110001"],
            "mapping_status": ["mapped", float("nan")],
            "district_code": ["510", "510.0"],
        }
    )

    assert classify_exclusion("110001", geography) is None
    assert build_pincode_district_lookup(geography) == {"110001": 510}


def test_blank_mapping_status_does_not_conflict_with_mapped():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110001"],
            "mapping_status": ["mapped", "   "],
            "district_code": ["510", "510.0"],
        }
    )

    assert classify_exclusion("110001", geography) is None
    assert build_pincode_district_lookup(geography) == {"110001": 510}


def test_distinct_non_null_mapping_statuses_remain_conflicting():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110001"],
            "mapping_status": ["mapped", "ambiguous_district"],
            "district_code": ["510", "510"],
        }
    )

    assert classify_exclusion("110001", geography) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert build_pincode_district_lookup(geography) == {}


def test_whitespace_normalized_pincodes_aggregate_conflicting_statuses_independent_of_order():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", " 110001 ", "110002"],
            "mapping_status": ["mapped", "ambiguous_district", "mapped"],
            "district_code": ["510", "510", "511"],
        }
    )
    reversed_geography = geography.iloc[::-1].reset_index(drop=True)

    forward_lookup = build_normalized_pincode_lookup(geography)
    reversed_lookup = build_normalized_pincode_lookup(reversed_geography)
    assert forward_lookup == reversed_lookup
    assert list(forward_lookup) == list(reversed_lookup) == ["110001", "110002"]
    assert forward_lookup["110001"]["mapping_status"] == "conflicting_mapping_status"
    assert classify_exclusion("110001", geography) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert build_pincode_district_lookup(geography) == {"110002": 511}


def test_whitespace_normalized_pincodes_aggregate_district_code_conflicts():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", " 110001 "],
            "mapping_status": ["mapped", "mapped"],
            "district_code": ["510", "511"],
        }
    )

    details = build_normalized_pincode_lookup(geography)["110001"]
    assert details["district_codes"] == {510, 511}
    assert details["district_code"] is None
    assert classify_exclusion("110001", geography) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert build_pincode_district_lookup(geography) == {}


def test_blank_and_null_pincodes_are_ignored():
    geography = pd.DataFrame(
        {
            "pincode": [None, "", "   ", "110001"],
            "mapping_status": ["mapped", "mapped", "mapped", "mapped"],
            "district_code": ["510", "510", "510", "510"],
        }
    )

    lookup = build_normalized_pincode_lookup(geography)
    assert set(lookup) == {"110001"}
    assert build_pincode_district_lookup(geography) == {"110001": 510}


def test_blank_or_invalid_code_cannot_validate_inconsistent_mapped_records():
    geography = pd.DataFrame(
        {
            "pincode": ["110001", "110001", "110002", "110003"],
            "mapping_status": ["mapped", "mapped", "mapped", "mapped"],
            "district_code": ["510", "", "510", "510.5"],
        }
    )
    assert classify_exclusion("110001", geography) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert classify_exclusion("110002", geography) is None
    assert classify_exclusion("110003", geography) == EXCLUDE_AMBIGUOUS_DISTRICT
    assert build_pincode_district_lookup(geography) == {"110002": 510}


def test_conflicting_pincode_mappings_are_ambiguous():
    geography = pd.DataFrame(
        {"pincode": ["110001", "110001"], "mapping_status": ["mapped", "mapped"],
         "district_code": ["510", "511"]}
    )
    assert classify_exclusion("110001", geography) == EXCLUDE_AMBIGUOUS_DISTRICT


def test_unmapped_pincode_exclusion(tmp_path):
    geography = _basic_geography(("110001",))
    portfolio = _basic_portfolio([{"pincode": "999999"}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    assert result["valid_rows"] == 0
    assert result["reconciliation_status"] == "pass"
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_OUTSIDE_PROJECT_SCOPE]


def test_independent_reconciliation_and_excluded_rupees(tmp_path):
    geography = _basic_geography(("110001", "110002"))
    portfolio = _basic_portfolio([
        {"pincode": "110001", "balance outstanding": "1000", "account number": "A1"},
        {"pincode": "110001", "balance outstanding": "-500", "account number": "A2"},
        {"pincode": "110001", "balance outstanding": "", "account number": "A3"},
        {"pincode": "110001", "balance outstanding": "abc", "account number": "A4"},
        {"pincode": "999999", "balance outstanding": "300", "account number": "A5"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    assert result["source_balance_total"] == 800
    assert result["valid_source_exposure"] == 1000
    assert pd.read_csv(tmp_path / "out" / "exposure_reconciliation_v1.csv").loc[
        lambda frame: frame["metric"] == "aggregated_exposure_total", "value"
    ].iloc[0] == 1000
    assert result["excluded_exposure_total"] == -200
    assert result["excluded_exposure_by_reason"][EXCLUDE_NEGATIVE_BALANCE] == -500
    assert result["excluded_exposure_by_reason"][EXCLUDE_MISSING_BALANCE] == 0
    assert result["excluded_exposure_by_reason"][EXCLUDE_OUTSIDE_PROJECT_SCOPE] == 300
    assert result["parseable_balance_rows"] == 3
    assert result["missing_balance_rows"] == 1
    assert result["invalid_balance_rows"] == 1
    assert result["discrepancy_rupees"] == 0
    assert result["reconciliation_status"] == "pass"


def test_negative_balance_excludes_negative_and_keeps_zero(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([
        {"account number": "A1", "balance outstanding": "-500"},
        {"account number": "A2", "balance outstanding": "0"},
        {"account number": "A3", "balance outstanding": "1000"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    assert result["valid_rows"] == 2
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_NEGATIVE_BALANCE]


def test_missing_balance_is_explicit_not_zero(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"balance outstanding": ""}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_BALANCE]


def test_invalid_balance_is_explicit_not_zero(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"balance outstanding": "not-a-number"}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_BALANCE]
    assert result["source_balance_total"] == 0


def test_exclusion_priority_negative_before_geography(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"pincode": "999999", "balance outstanding": "-100"}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_NEGATIVE_BALANCE]


def test_exclusion_priority_missing_balance_before_missing_dimensions(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"balance outstanding": "", "branch ID": "", "agri sector": ""}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_BALANCE]


def test_missing_branch_and_sector_priority(tmp_path):
    geography = _basic_geography()
    branch_missing = _basic_portfolio([{"branch ID": "", "agri sector": ""}])
    portfolio_path, geography_path = _write_inputs(tmp_path, branch_missing, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_BRANCH]


def test_missing_branch_id_excludes_only_the_missing_branch_row(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([
        {"account number": "A1", "branch ID": "BR101"},
        {"account number": "A2", "branch ID": ""},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    result = aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    assert result["valid_rows"] == 1
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_BRANCH]


def test_missing_sector_exclusion(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"agri sector": ""}])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")
    report = pd.read_csv(tmp_path / "out" / "exclusion_report_v1.csv")
    assert report["exclusion_reason"].tolist() == [EXCLUDE_MISSING_SECTOR]


def test_empty_portfolio_writes_empty_outputs(tmp_path):
    portfolio = pd.DataFrame(
        columns=[
            "pincode",
            "branch ID",
            "agri sector",
            "balance outstanding",
            "account number",
        ]
    )
    geography = _basic_geography()
    portfolio_path, geography_path = _write_inputs(
        tmp_path, portfolio, geography
    )
    output_dir = tmp_path / "out"

    result = aggregate_exposure(portfolio_path, geography_path, output_dir)

    assert result["portfolio_rows"] == 0
    assert result["reconciliation_status"] == "pass"
    assert (output_dir / "exposure_reconciliation_v1.csv").exists()

    account_exposure_path = output_dir / "exposure_by_account_v1.csv"
    assert account_exposure_path.exists()

    account_exposure = pd.read_csv(account_exposure_path)
    assert list(account_exposure.columns) == [
        "account_ref",
        "district",
        "agri sector",
        "branch ID",
        "exposure_balance_outstanding",
    ]
    assert account_exposure.empty


def test_basic_aggregation_output_files_schemas_and_types(tmp_path):
    geography = _basic_geography(("110001", "110002"))
    portfolio = _basic_portfolio([
        {"pincode": "110001", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "1000"},
        {"pincode": "110002", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "500"},
        {"pincode": "110002", "branch ID": "BR102", "agri sector": "Crop Production", "balance outstanding": "250"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    output_dir = tmp_path / "out"
    result = aggregate_exposure(portfolio_path, geography_path, output_dir)

    expected_files = (
        "exposure_by_district_sector_branch_v1.csv",
        "exposure_district_totals_v1.csv",
        "exposure_reconciliation_v1.csv",
        "exclusion_report_v1.csv",
        "exposure_by_account_v1.csv",
    )
    assert all((output_dir / name).exists() for name in expected_files)
    assert result["portfolio_rows"] == 3
    assert result["valid_rows"] == 3
    assert result["reconciliation_status"] == "pass"
    assert result["discrepancy_rupees"] == 0

    agg = pd.read_csv(output_dir / "exposure_by_district_sector_branch_v1.csv")
    assert set(agg.columns) == {
        "district",
        "agri sector",
        "branch ID",
        "exposure_balance_outstanding",
        "account_count",
    }
    assert pd.api.types.is_integer_dtype(agg["exposure_balance_outstanding"])
    assert pd.api.types.is_integer_dtype(agg["account_count"])
    assert int(agg["exposure_balance_outstanding"].sum()) == 1750

    account_exposure = pd.read_csv(output_dir / "exposure_by_account_v1.csv")
    assert list(account_exposure.columns) == [
        "account_ref",
        "district",
        "agri sector",
        "branch ID",
        "exposure_balance_outstanding",
    ]
    assert len(account_exposure) == 3
    assert account_exposure["account_ref"].notna().all()
    assert account_exposure["account_ref"].ne("").all()
    assert account_exposure["account_ref"].is_unique
    assert int(account_exposure["exposure_balance_outstanding"].sum()) == 1750

    district_totals = pd.read_csv(output_dir / "exposure_district_totals_v1.csv")
    assert set(district_totals.columns) == {"district", "total_exposure"}
    assert pd.api.types.is_integer_dtype(district_totals["total_exposure"])
    assert int(district_totals["total_exposure"].sum()) == 1750

    reconciliation = pd.read_csv(output_dir / "exposure_reconciliation_v1.csv")
    assert set(reconciliation.columns) == {"metric", "value", "status", "detail"}
    assert (
        reconciliation.loc[
            reconciliation["metric"] == "aggregated_exposure_total",
            "status",
        ].iloc[0]
        == "pass"
    )

    exclusion = pd.read_csv(output_dir / "exclusion_report_v1.csv")
    assert set(exclusion.columns) == {"pincode", "account_ref", "exclusion_reason"}


def test_aggregation_output_contains_no_pii(tmp_path):
    geography = _basic_geography()
    portfolio = _basic_portfolio([{"account number": "sensitive-account"}])
    portfolio["customer ID"] = ["CUSTOMER-SECRET"]
    portfolio["customer name"] = ["Customer Secret Name"]
    portfolio["borrowers address"] = ["Sensitive Customer Address"]
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, geography)
    aggregate_exposure(portfolio_path, geography_path, tmp_path / "out")

    forbidden_values = (
        "sensitive-account",
        "CUSTOMER-SECRET",
        "Customer Secret Name",
        "Sensitive Customer Address",
    )
    for name in (
        "exposure_by_district_sector_branch_v1.csv",
        "exposure_district_totals_v1.csv",
        "exposure_reconciliation_v1.csv",
        "exclusion_report_v1.csv",
        "exposure_by_account_v1.csv",
    ):
        frame = pd.read_csv(tmp_path / "out" / name)
        assert not {
            "customer name",
            "customer ID",
            "account number",
            "borrowers address",
        } & set(frame.columns)
        file_text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        for forbidden in forbidden_values:
            assert forbidden not in file_text


def test_canonical_pseudonym_trims_whitespace():
    reference = _pseudonymise_account("  10671078828  ")
    assert reference == _pseudonymise_account("10671078828")
    assert _pseudonymise_account("") == ""
    assert _pseudonymise_account(None) == ""


def test_missing_account_number_is_excluded_not_counted(tmp_path):
    portfolio = _basic_portfolio([
        {"pincode": "110001", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "1000"},
        {"account number": "", "pincode": "110001", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "700"},
    ])
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, _basic_geography(("110001",)))
    output_dir = tmp_path / "out"
    result = aggregate_exposure(portfolio_path, geography_path, output_dir)
    agg = pd.read_csv(output_dir / "exposure_by_district_sector_branch_v1.csv")
    account_exposure = pd.read_csv(output_dir / "exposure_by_account_v1.csv")

    assert int(agg["account_count"].sum()) == 1
    assert int(agg["exposure_balance_outstanding"].sum()) == 1000
    assert len(account_exposure) == 1
    assert int(account_exposure["exposure_balance_outstanding"].sum()) == 1000
    assert result["excluded_exposure_by_reason"] == {EXCLUDE_MISSING_ACCOUNT: 700}
    assert result["reconciliation_status"] == "pass"


def test_duplicate_account_number_excludes_every_copy_like_r2(tmp_path):
    rows = [
        {"pincode": "110001", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "1000"},
        {"pincode": "110001", "branch ID": "BR101", "agri sector": "Horticulture", "balance outstanding": "400"},
        {"pincode": "110001", "branch ID": "BR102", "agri sector": "Crop Production", "balance outstanding": "250"},
    ]
    rows[0]["account number"] = "DUP1"
    rows[1]["account number"] = "DUP1"
    rows[2]["account number"] = "UNIQUE"
    portfolio = _basic_portfolio(rows)
    portfolio_path, geography_path = _write_inputs(tmp_path, portfolio, _basic_geography(("110001",)))
    output_dir = tmp_path / "out"
    result = aggregate_exposure(portfolio_path, geography_path, output_dir)
    agg = pd.read_csv(output_dir / "exposure_by_district_sector_branch_v1.csv")
    account_exposure = pd.read_csv(output_dir / "exposure_by_account_v1.csv")

    assert int(agg["account_count"].sum()) == 1
    assert int(agg["exposure_balance_outstanding"].sum()) == 250
    assert len(account_exposure) == 1
    assert int(account_exposure["exposure_balance_outstanding"].sum()) == 250
    assert result["excluded_exposure_by_reason"] == {EXCLUDE_DUPLICATE_ACCOUNT: 1400}
    assert result["reconciliation_status"] == "pass"
    excl = pd.read_csv(output_dir / "exclusion_report_v1.csv")
    assert excl["exclusion_reason"].tolist() == [
        EXCLUDE_DUPLICATE_ACCOUNT,
        EXCLUDE_DUPLICATE_ACCOUNT,
    ]
