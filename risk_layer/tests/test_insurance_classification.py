"""Self-contained tests for R2 insurance classification."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

import risk_layer.exposure_aggregation as insurance_module

from risk_layer.exposure_aggregation import (
    IRULE_EXPIRED,
    IRULE_EXPIRING_WITHIN_30_DAYS,
    IRULE_INSURED_ACTIVE,
    IRULE_PENDING,
    IRULE_UNINSURED,
    _generate_synthetic_insurance_sidecar,
    _pseudonymise_account,
    run_insurance_classification,
)


def _run_real(tmp_path: Path, rows):
    portfolio = pd.DataFrame(rows)
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    output_dir = tmp_path / "out"
    result = run_insurance_classification(
        portfolio_path, output_dir, portfolio_insurance_source="real"
    )
    classified = pd.read_csv(output_dir / "insurance_classification_v1.csv")
    invalid = pd.read_csv(output_dir / "insurance_validation_report_v1.csv")
    return result, classified, invalid


def test_real_sidecar_active_status(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2025-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    assert result["classified_rows"] == 1
    assert classified["insurance_status"].tolist() == [IRULE_INSURED_ACTIVE]
    assert classified["insurance_data_source"].tolist() == ["real"]
    assert invalid.empty


@pytest.mark.parametrize(
    ("start_date", "end_date", "expected"),
    [
        ("2026-01-01", "2026-11-30", IRULE_EXPIRING_WITHIN_30_DAYS),
        ("2026-01-01", "2026-10-31", IRULE_EXPIRED),
        ("2027-01-15", "2027-02-15", IRULE_PENDING),
    ],
)
def test_real_sidecar_statuses(tmp_path, start_date, end_date, expected):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": start_date,
        "insurance_end_date": end_date,
    }])
    assert result["classified_rows"] == 1
    assert classified["insurance_status"].tolist() == [expected]


def test_expired_before_reporting_date(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-10-30",
    }])
    assert result["classified_rows"] == 1
    assert classified["insurance_status"].tolist() == [IRULE_EXPIRED]
    assert invalid.empty


def test_configurable_window_unambiguous_boundaries(tmp_path):
    portfolio = pd.DataFrame([{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-11-15",
    }])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)

    window_30_dir = tmp_path / "window_30"
    window_10_dir = tmp_path / "window_10"
    result_30 = run_insurance_classification(portfolio_path, window_30_dir, window=30)
    result_10 = run_insurance_classification(portfolio_path, window_10_dir, window=10)

    classified_30 = pd.read_csv(window_30_dir / "insurance_classification_v1.csv")
    classified_10 = pd.read_csv(window_10_dir / "insurance_classification_v1.csv")
    assert classified_30["insurance_status"].tolist() == [IRULE_EXPIRING_WITHIN_30_DAYS]
    assert classified_10["insurance_status"].tolist() == [IRULE_INSURED_ACTIVE]


def test_uninsured_status(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "N",
        "insurance_start_date": "",
        "insurance_end_date": "",
    }])
    assert classified["insurance_status"].tolist() == [IRULE_UNINSURED]
    assert result["reconciliation_status"] == "pass"
    assert result["accounted_rows"] == result["portfolio_rows"]
    assert result["unaccounted_rows"] == 0


@pytest.mark.parametrize(
    ("start_date", "end_date"),
    [
        ("", "2026-10-31"),
        ("2026-01-01", ""),
        ("not-a-date", "2026-10-31"),
        ("2026-11-05", "2026-11-03"),
    ],
)
def test_invalid_insurance_dates_are_reported(tmp_path, start_date, end_date):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": start_date,
        "insurance_end_date": end_date,
    }])
    assert classified.empty
    assert result["invalid_rows"] == 1
    assert invalid["validation_reason"].tolist() == ["missing_or_invalid_insurance_data"]


@pytest.mark.parametrize("reporting_date", ["", "not-a-date", "2026/10/31", "20261031"])
def test_missing_or_invalid_reporting_dates_are_reported(tmp_path, reporting_date):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": reporting_date,
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    assert classified.empty
    assert result["invalid_rows"] == 1
    assert invalid["validation_reason"].tolist() == ["missing_or_invalid_reporting_date"]


def test_missing_reporting_date_column_is_reported(tmp_path):
    portfolio = pd.DataFrame([{
        "account number": "A1",
        "crop_insurance_available": "N",
        "insurance_start_date": "",
        "insurance_end_date": "",
    }])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(portfolio_path, tmp_path / "out")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")
    assert result["invalid_rows"] == 1
    assert invalid["validation_reason"].tolist() == ["missing_or_invalid_reporting_date"]


def test_synthetic_pipeline_rejects_blank_or_invalid_reporting_dates_without_fallback(tmp_path):
    portfolio = pd.DataFrame([
        {"account number": "A1", "reporting_date": ""},
        {"account number": "A2", "reporting_date": "not-a-date"},
    ])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)

    result = run_insurance_classification(
        portfolio_path, tmp_path / "out", seed=73, allow_synthetic_sidecar=True
    )
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["invalid_rows"] == 2
    assert result["classified_rows"] == 0
    assert invalid["validation_reason"].tolist() == [
        "missing_or_invalid_reporting_date",
        "missing_or_invalid_reporting_date",
    ]


def test_accounts_use_their_own_reporting_dates(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-10-31",
        },
        {
            "account number": "A2",
            "reporting_date": "2026-12-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
    ])
    assert result["classified_rows"] == 2
    by_ref = {
        row["account_ref"]: row["insurance_status"]
        for row in classified.to_dict("records")
    }
    assert by_ref[_pseudonymise_account("A1")] == IRULE_EXPIRED
    assert by_ref[_pseudonymise_account("A2")] == IRULE_EXPIRED


def test_each_successfully_classified_row_has_one_unique_status(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [
        {
            "account number": "STATUS-A",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
        {
            "account number": "STATUS-B",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
    ])

    allowed_statuses = {
        IRULE_INSURED_ACTIVE,
        IRULE_EXPIRING_WITHIN_30_DAYS,
        IRULE_EXPIRED,
        IRULE_PENDING,
        IRULE_UNINSURED,
    }
    assert result["classified_rows"] == len(classified) == 2
    assert classified["insurance_status"].notna().all()
    assert set(classified["insurance_status"]) <= allowed_statuses
    assert classified["insurance_status"].map(lambda value: value in allowed_statuses).sum() == len(classified)
    assert classified["account_ref"].is_unique
    assert len(set(classified["account_ref"])) == len(classified)


def test_synthetic_sidecar_is_reproducible_and_order_independent():
    accounts = ["A1", "A2", "A3"]
    first = _generate_synthetic_insurance_sidecar(accounts, seed=73)
    second = _generate_synthetic_insurance_sidecar(list(reversed(accounts)), seed=73)
    third = _generate_synthetic_insurance_sidecar(accounts, seed=73)

    assert first.equals(third)
    first_by_ref = first.set_index("account_ref").sort_index()
    second_by_ref = second.set_index("account_ref").sort_index()
    assert first_by_ref.equals(second_by_ref)
    assert set(first["insurance_data_source"]) == {"synthetic"}


def test_synthetic_reporting_dates_pair_with_each_account():
    accounts = ["A1", "A2"]
    reporting_dates = ["2026-10-31", "2027-01-31"]
    sidecar = _generate_synthetic_insurance_sidecar(
        accounts,
        seed=73,
        reporting_dates=reporting_dates,
    )

    rows_by_ref = sidecar.set_index("account_ref")
    first_reporting = date.fromisoformat(reporting_dates[0])
    first = rows_by_ref.loc[_pseudonymise_account("A1")]
    assert date.fromisoformat(first["insurance_start_date"]) > first_reporting

    second_reporting = date.fromisoformat(reporting_dates[1])
    second = rows_by_ref.loc[_pseudonymise_account("A2")]
    second_end = date.fromisoformat(second["insurance_end_date"])
    assert second_reporting < second_end <= second_reporting + timedelta(days=30)
    assert second_end > first_reporting + timedelta(days=30)


@pytest.mark.parametrize(
    ("account_numbers", "reporting_dates"),
    [
        (["A1", "A2"], ["2026-10-31"]),
        (["A1"], ["2026-10-31", "2027-01-31"]),
    ],
)
def test_synthetic_reporting_date_list_length_must_match(account_numbers, reporting_dates):
    with pytest.raises(ValueError, match="exactly one date"):
        _generate_synthetic_insurance_sidecar(
            account_numbers,
            seed=73,
            reporting_dates=reporting_dates,
        )


@pytest.mark.parametrize("reporting_date", ["", "not-a-date", "2026/10/31", "20261031"])
def test_synthetic_explicit_invalid_reporting_date_is_rejected(reporting_date):
    with pytest.raises(ValueError, match="invalid reporting_date"):
        _generate_synthetic_insurance_sidecar(
            ["A1"],
            seed=73,
            reporting_dates=[reporting_date],
        )


def test_synthetic_missing_explicit_reporting_date_is_rejected():
    with pytest.raises(ValueError, match="invalid reporting_date"):
        _generate_synthetic_insurance_sidecar(
            ["A1"],
            seed=73,
            reporting_dates=[None],
        )


def test_synthetic_empty_explicit_reporting_dates_are_rejected():
    with pytest.raises(ValueError, match="exactly one date"):
        _generate_synthetic_insurance_sidecar(
            ["A1"],
            seed=73,
            reporting_dates=[],
        )


def test_synthetic_invalid_date_for_blank_account_is_rejected():
    with pytest.raises(ValueError, match="invalid reporting_date"):
        _generate_synthetic_insurance_sidecar(
            [""],
            seed=73,
            reporting_dates=["not-a-date"],
        )


def test_synthetic_invalid_date_for_duplicate_account_is_rejected():
    with pytest.raises(ValueError, match="invalid reporting_date"):
        _generate_synthetic_insurance_sidecar(
            ["A1", " A1 "],
            seed=73,
            reporting_dates=["2026-10-31", "not-a-date"],
        )


def test_synthetic_omitted_reporting_dates_preserve_backward_compatibility():
    omitted = _generate_synthetic_insurance_sidecar(["A1", "A2"], seed=73)
    explicit = _generate_synthetic_insurance_sidecar(
        ["A1", "A2"],
        seed=73,
        reporting_dates=["2026-10-31", "2026-10-31"],
    )
    assert omitted.equals(explicit)


def test_synthetic_dates_follow_each_account_reporting_date():
    accounts = ["A1", "A2"]
    reporting_dates = ["2026-10-31", "2027-01-31"]
    sidecar = _generate_synthetic_insurance_sidecar(
        accounts,
        seed=73,
        reporting_dates=reporting_dates,
    )
    assert set(sidecar["insurance_data_source"]) == {"synthetic"}
    assert len(sidecar) == 2

    same_accounts = list(reversed(accounts))
    reordered_dates = list(reversed(reporting_dates))
    reordered = _generate_synthetic_insurance_sidecar(
        same_accounts,
        seed=73,
        reporting_dates=reordered_dates,
    )
    assert sidecar.set_index("account_ref").sort_index().equals(
        reordered.set_index("account_ref").sort_index()
    )


def test_different_fixed_seeds_can_change_synthetic_records():
    accounts = ["A1", "A2", "A3", "A4", "A5"]
    first = _generate_synthetic_insurance_sidecar(accounts, seed=73)
    second = _generate_synthetic_insurance_sidecar(accounts, seed=74)
    assert not first.equals(second)


@pytest.mark.parametrize("seed", [True, "73", -1, 1 << 64])
def test_invalid_synthetic_seed_is_rejected(tmp_path, seed):
    portfolio = pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
    ])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    with pytest.raises((TypeError, ValueError)):
        run_insurance_classification(portfolio_path, tmp_path / "out", seed=seed)


def test_synthetic_generation_labels_output_and_is_fixed_seed(tmp_path):
    portfolio = pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
        {"account number": "A2", "reporting_date": "2026-10-31"},
    ])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = run_insurance_classification(
        portfolio_path, first_dir, seed=73, allow_synthetic_sidecar=True
    )
    second = run_insurance_classification(
        portfolio_path, second_dir, seed=73, allow_synthetic_sidecar=True
    )

    first_output = pd.read_csv(first_dir / "insurance_classification_v1.csv")
    second_output = pd.read_csv(second_dir / "insurance_classification_v1.csv")
    assert first["reconciliation_status"] == "pass"
    assert first_output.equals(second_output)
    assert set(first_output["insurance_data_source"]) == {"synthetic"}


def test_pseudonym_trims_whitespace_and_missing_is_empty():
    assert _pseudonymise_account("  A1  ") == _pseudonymise_account("A1")
    assert _pseudonymise_account("") == ""
    assert _pseudonymise_account(None) == ""


def test_output_schema_and_no_pii(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "customer name": "Private Name",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "N",
        "insurance_start_date": "",
        "insurance_end_date": "",
    }])
    expected = {
        "account_ref",
        "crop_insurance_available",
        "insurance_start_date",
        "insurance_end_date",
        "reporting_date",
        "insurance_status",
        "insurance_30day_window_applied",
        "insurance_data_source",
    }
    assert set(classified.columns) == expected
    assert not {"account number", "customer name", "customer ID", "phone"} & set(classified.columns)
    classified_text = (tmp_path / "out" / "insurance_classification_v1.csv").read_text(encoding="utf-8")
    assert "A1" not in classified_text
    assert "Private Name" not in classified_text


def test_independent_sidecar_csv_is_matched_by_account_ref_and_takes_precedence(tmp_path):
    portfolio = pd.DataFrame([
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
        {
            "account number": "A2",
            "reporting_date": "2026-12-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2027-12-31",
        },
    ])
    sidecar_path = tmp_path / "independent_sidecar.csv"
    pd.DataFrame([
        {
            "account_ref": _pseudonymise_account("A2"),
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2027-01-15",
        },
        {
            "account_ref": _pseudonymise_account("A1"),
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-11-15",
        },
    ]).to_csv(sidecar_path, index=False)
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)

    result = run_insurance_classification(
        portfolio_path,
        tmp_path / "out",
        sidecar_input=sidecar_path,
    )
    classified = pd.read_csv(tmp_path / "out" / "insurance_classification_v1.csv")
    by_ref = classified.set_index("account_ref")

    assert result["classified_rows"] == 2
    assert by_ref.loc[_pseudonymise_account("A1"), "insurance_status"] == IRULE_EXPIRING_WITHIN_30_DAYS
    assert by_ref.loc[_pseudonymise_account("A1"), "insurance_data_source"] == "real"
    assert by_ref.loc[_pseudonymise_account("A2"), "insurance_status"] == IRULE_EXPIRING_WITHIN_30_DAYS
    assert by_ref.loc[_pseudonymise_account("A2"), "reporting_date"] == "2026-12-31"
    assert by_ref.loc[_pseudonymise_account("A2"), "insurance_end_date"] == "2027-01-15"


def test_independent_sidecar_dataframe_reports_missing_extra_and_blank_refs(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
        {"account number": "A2", "reporting_date": "2026-10-31"},
    ]).to_csv(portfolio_path, index=False)
    sidecar = pd.DataFrame([
        {
            "account_ref": _pseudonymise_account("A1"),
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
        {
            "account_ref": _pseudonymise_account("A3"),
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
        {
            "account_ref": "",
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
    ])

    result = run_insurance_classification(
        portfolio_path,
        tmp_path / "out",
        sidecar_input=sidecar,
    )
    classified = pd.read_csv(tmp_path / "out" / "insurance_classification_v1.csv")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["classified_rows"] == 1
    assert result["portfolio_rows"] == 2
    assert result["invalid_rows"] == 1
    assert result["accounted_rows"] == 2
    assert result["unaccounted_rows"] == 0
    assert result["reconciliation_status"] == "pass"
    assert result["extra_sidecar_account_refs"] == [_pseudonymise_account("A3")]
    assert classified["insurance_data_source"].tolist() == ["real"]
    assert "insurance_data_source" not in sidecar.columns
    assert set(invalid["validation_reason"]) == {
        "missing_sidecar_record",
        "extra_sidecar_account_ref",
        "missing_sidecar_account_ref",
    }


def test_independent_sidecar_duplicate_records_are_never_classified(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
    ]).to_csv(portfolio_path, index=False)
    ref = _pseudonymise_account("A1")
    sidecar = pd.DataFrame([
        {
            "account_ref": ref,
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
        {
            "account_ref": ref,
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
    ])

    result = run_insurance_classification(
        portfolio_path,
        tmp_path / "out",
        sidecar_input=sidecar,
    )
    classified = pd.read_csv(tmp_path / "out" / "insurance_classification_v1.csv")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert classified.empty
    assert result["duplicate_sidecar_account_refs"] == [ref]
    assert len(invalid) == 1
    assert invalid["validation_reason"].tolist() == ["duplicate_sidecar_account_ref"]
    assert invalid["account_ref"].tolist() == [ref]
    assert result["accounted_rows"] == result["portfolio_rows"] == 1


@pytest.mark.parametrize(
    ("portfolio_account", "malformed_ref"),
    [
        ("RAW-CUSTOMER-ACCOUNT-77", "RAW-CUSTOMER-ACCOUNT-77"),
        ("A1", "arbitrary-sidecar-reference"),
    ],
)
def test_independent_sidecar_rejects_malformed_refs_without_leaking(
    tmp_path, portfolio_account, malformed_ref
):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([{
        "account number": portfolio_account,
        "reporting_date": "2026-10-31",
    }]).to_csv(portfolio_path, index=False)
    sidecar = pd.DataFrame([
        {
            "account_ref": malformed_ref,
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
        {
            "account_ref": malformed_ref,
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
    ])
    output_dir = tmp_path / "out"

    result = run_insurance_classification(
        portfolio_path,
        output_dir,
        sidecar_input=sidecar,
    )
    invalid = pd.read_csv(output_dir / "insurance_validation_report_v1.csv")
    generated_csvs = list(output_dir.glob("*.csv"))

    assert len(generated_csvs) == 2
    assert "invalid_account_ref" in invalid["validation_reason"].tolist()
    invalid_ref_rows = invalid.loc[
        invalid["validation_reason"] == "invalid_account_ref", "account_ref"
    ]
    assert invalid_ref_rows.isna().all()
    assert result["duplicate_sidecar_account_refs"] == []
    assert result["classified_rows"] == 0
    assert result["invalid_rows"] == result["portfolio_rows"] == 1
    for output_path in generated_csvs:
        assert malformed_ref not in output_path.read_text(encoding="utf-8")



def test_multiple_malformed_sidecar_refs_are_counted_without_leaking(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
    ]).to_csv(portfolio_path, index=False)

    malformed_refs = [
        "RAW-CUSTOMER-ACCOUNT-77",
        "another-invalid-reference",
        "bad-ref-003",
    ]

    sidecar = pd.DataFrame([
        {
            "account_ref": ref,
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        }
        for ref in malformed_refs
    ])

    output_dir = tmp_path / "out"
    result = run_insurance_classification(
        portfolio_path,
        output_dir,
        sidecar_input=sidecar,
    )

    invalid = pd.read_csv(
        output_dir / "insurance_validation_report_v1.csv"
    )

    assert result["invalid_sidecar_account_ref_rows"] == 3
    assert result["classified_rows"] == 0
    assert result["invalid_rows"] == 1
    assert sorted(invalid["validation_reason"].tolist()) == [
        "invalid_account_ref",
        "missing_sidecar_record",
    ]

    report_text = (
        output_dir / "insurance_validation_report_v1.csv"
    ).read_text(encoding="utf-8")

    for ref in malformed_refs:
        assert ref not in report_text


def test_independent_sidecar_validates_duplicate_and_missing_portfolio_accounts(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
        {"account number": "A1", "reporting_date": "2026-10-31"},
        {"account number": "", "reporting_date": "2026-10-31"},
    ]).to_csv(portfolio_path, index=False)
    sidecar = pd.DataFrame([
        {
            "account_ref": _pseudonymise_account("A1"),
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
        },
    ])

    result = run_insurance_classification(
        portfolio_path,
        tmp_path / "out",
        sidecar_input=sidecar,
    )
    classified = pd.read_csv(tmp_path / "out" / "insurance_classification_v1.csv")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert classified.empty
    assert result["duplicate_portfolio_account_refs"] == [_pseudonymise_account("A1")]
    assert result["invalid_rows"] == result["accounted_rows"] == 3
    assert result["unaccounted_rows"] == 0
    assert sorted(invalid["validation_reason"]) == [
        "duplicate_portfolio_account_ref",
        "missing_account_number",
    ]


def test_duplicate_sidecar_account_ref_is_rejected(tmp_path, monkeypatch):
    portfolio = pd.DataFrame([{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    ref = _pseudonymise_account("A1")
    duplicate_rows = pd.DataFrame([
        {
            "account_ref": ref,
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
            "insurance_data_source": "real",
        },
        {
            "account_ref": ref,
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
            "insurance_data_source": "real",
        },
    ])
    monkeypatch.setattr(
        insurance_module,
        "_generate_insurance_sidecar",
        lambda portfolio: duplicate_rows,
    )

    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(portfolio_path, tmp_path / "out")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["duplicate_sidecar_account_refs"] == [ref]
    assert result["portfolio_rows"] == 1
    assert result["invalid_rows"] == 1
    assert result["accounted_rows"] == 1
    assert result["unaccounted_rows"] == 0
    assert "duplicate_sidecar_account_ref" in invalid["validation_reason"].values


def test_missing_matching_sidecar_record_is_rejected(tmp_path, monkeypatch):
    portfolio = pd.DataFrame([{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    monkeypatch.setattr(
        insurance_module,
        "_generate_insurance_sidecar",
        lambda portfolio: pd.DataFrame(columns=[
            "account_ref",
            "crop_insurance_available",
            "insurance_start_date",
            "insurance_end_date",
            "insurance_data_source",
        ]),
    )

    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(portfolio_path, tmp_path / "out")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["invalid_rows"] == 1
    assert invalid["validation_reason"].tolist() == ["missing_sidecar_record"]
    assert result["accounted_rows"] == result["portfolio_rows"]
    assert result["unaccounted_rows"] == 0


def test_extra_sidecar_account_ref_is_reported(tmp_path, monkeypatch):
    portfolio = pd.DataFrame([{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    ref = _pseudonymise_account("A1")
    extra_ref = _pseudonymise_account("A2")
    sidecar = pd.DataFrame([
        {
            "account_ref": ref,
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
            "insurance_data_source": "real",
        },
        {
            "account_ref": extra_ref,
            "crop_insurance_available": "N",
            "insurance_start_date": "",
            "insurance_end_date": "",
            "insurance_data_source": "real",
        },
    ])
    monkeypatch.setattr(
        insurance_module,
        "_generate_insurance_sidecar",
        lambda portfolio: sidecar,
    )

    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(portfolio_path, tmp_path / "out")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["extra_sidecar_account_refs"] == [extra_ref]
    assert extra_ref in invalid["account_ref"].values
    assert "extra_sidecar_account_ref" in invalid["validation_reason"].values
    assert result["accounted_rows"] == result["portfolio_rows"]


def test_duplicate_portfolio_account_numbers_in_real_sidecar_are_invalid(tmp_path):
    portfolio = pd.DataFrame([
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
        },
    ])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(portfolio_path, tmp_path / "out")

    assert result["portfolio_rows"] == 2
    assert result["invalid_rows"] == 2
    assert result["accounted_rows"] == 2
    assert result["unaccounted_rows"] == 0
    assert result["duplicate_portfolio_account_refs"] == [_pseudonymise_account("A1")]
    assert result["duplicate_sidecar_account_refs"] == [_pseudonymise_account("A1")]


def test_duplicate_portfolio_account_numbers_in_synthetic_sidecar_are_invalid(tmp_path):
    portfolio = pd.DataFrame([
        {"account number": "A1", "reporting_date": "2026-10-31"},
        {"account number": "A1", "reporting_date": "2026-10-31"},
    ])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)
    result = run_insurance_classification(
        portfolio_path, tmp_path / "out", allow_synthetic_sidecar=True
    )

    assert result["duplicate_sidecar_account_refs"] == []
    assert result["duplicate_portfolio_account_refs"] == [_pseudonymise_account("A1")]
    assert result["invalid_rows"] == 2
    assert result["accounted_rows"] == 2
    assert result["unaccounted_rows"] == 0


def test_n_with_dates_is_inconsistent(tmp_path):
    result, classified, invalid = _run_real(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "N",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    assert classified.empty
    assert result["invalid_rows"] == 1
    assert invalid["validation_reason"].tolist() == ["inconsistent_insurance_record"]


def test_missing_account_number_has_explicit_validation_reason(tmp_path):
    portfolio = pd.DataFrame([{
        "account number": "",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "N",
        "insurance_start_date": "",
        "insurance_end_date": "",
    }])
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio.to_csv(portfolio_path, index=False)

    result = run_insurance_classification(portfolio_path, tmp_path / "out")
    invalid = pd.read_csv(tmp_path / "out" / "insurance_validation_report_v1.csv")

    assert result["invalid_rows"] == 1
    assert result["accounted_rows"] == 1
    assert result["unaccounted_rows"] == 0
    assert invalid["validation_reason"].tolist() == ["missing_account_number"]


def test_real_independent_sidecar_does_not_require_synthetic_seed(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
        }
    ]).to_csv(portfolio_path, index=False)

    sidecar = pd.DataFrame([
        {
            "account_ref": _pseudonymise_account("A1"),
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
            "insurance_data_source": "real",
        }
    ])

    result = run_insurance_classification(
        portfolio_path,
        tmp_path / "out",
        sidecar_input=sidecar,
        seed=None,
    )

    classified = pd.read_csv(
        tmp_path / "out" / "insurance_classification_v1.csv"
    )

    assert result["classified_rows"] == 1
    assert result["invalid_rows"] == 0
    assert classified["insurance_data_source"].tolist() == ["real"]


def test_independent_sidecar_rejects_invalid_provenance(tmp_path):
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame([
        {
            "account number": "A1",
            "reporting_date": "2026-10-31",
        }
    ]).to_csv(portfolio_path, index=False)

    sidecar = pd.DataFrame([
        {
            "account_ref": _pseudonymise_account("A1"),
            "crop_insurance_available": "Y",
            "insurance_start_date": "2026-01-01",
            "insurance_end_date": "2026-12-31",
            "insurance_data_source": "unverified",
        }
    ])

    with pytest.raises(ValueError, match="insurance_data_source"):
        run_insurance_classification(
            portfolio_path,
            tmp_path / "out",
            sidecar_input=sidecar,
        )


# ---------------------------------------------------------------------------
# Review fixes: provenance, synthetic opt-in, keyed pseudonyms
# ---------------------------------------------------------------------------

def _write_portfolio(tmp_path: Path, rows) -> Path:
    portfolio_path = tmp_path / "portfolio.csv"
    pd.DataFrame(rows).to_csv(portfolio_path, index=False)
    return portfolio_path


def test_portfolio_insurance_columns_default_to_synthetic_provenance(tmp_path):
    portfolio_path = _write_portfolio(tmp_path, [{
        "account number": "A1",
        "reporting_date": "2026-10-31",
        "crop_insurance_available": "Y",
        "insurance_start_date": "2026-01-01",
        "insurance_end_date": "2026-12-31",
    }])
    run_insurance_classification(portfolio_path, tmp_path / "out")
    classified = pd.read_csv(tmp_path / "out" / "insurance_classification_v1.csv")
    assert classified["insurance_data_source"].tolist() == ["synthetic"]


def test_portfolio_insurance_source_must_be_declared_real_or_synthetic(tmp_path):
    portfolio_path = _write_portfolio(tmp_path, [{"account number": "A1", "reporting_date": "2026-10-31"}])
    with pytest.raises(ValueError, match="portfolio_insurance_source"):
        run_insurance_classification(portfolio_path, tmp_path / "out", portfolio_insurance_source="unknown")


def test_synthetic_insurance_generation_is_refused_without_explicit_opt_in(tmp_path):
    portfolio_path = _write_portfolio(tmp_path, [{"account number": "A1", "reporting_date": "2026-10-31"}])
    with pytest.raises(ValueError, match="allow_synthetic_sidecar"):
        run_insurance_classification(portfolio_path, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_pseudonym_requires_secret_key(monkeypatch):
    monkeypatch.delenv("QWRF_PSEUDONYM_KEY", raising=False)
    with pytest.raises(RuntimeError, match="QWRF_PSEUDONYM_KEY"):
        _pseudonymise_account("A1")
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "too-short")
    with pytest.raises(RuntimeError, match="QWRF_PSEUDONYM_KEY"):
        _pseudonymise_account("A1")
    assert _pseudonymise_account("") == ""


def test_pseudonym_is_keyed_not_plain_sha256(monkeypatch):
    import hashlib
    ref = _pseudonymise_account("10671078828")
    assert ref != hashlib.sha256(b"10671078828").hexdigest()[:16]
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "a-different-secret-key-value")
    assert _pseudonymise_account("10671078828") != ref
