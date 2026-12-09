"""R1: Exposure aggregation by district, agri sector, and branch ID.

Aggregates ``balance outstanding`` from the synthetic portfolio by
``(district, agri sector, branch ID)`` using the geography master for
pincode-to-district mapping.  Excludes accounts that fall outside the
project scope, have missing/missing dimensions, or contain negative
balances.  All output is pseudonymised — no personal identifiers are
written to CSV.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Exclusion reason constants
# ---------------------------------------------------------------------------

EXCLUDE_OUTSIDE_PROJECT_SCOPE = "outside_project_scope"
EXCLUDE_AMBIGUOUS_DISTRICT = "ambiguous_district"
EXCLUDE_AMBIGUOUS_STATE = "ambiguous_state"
EXCLUDE_MISSING_BALANCE = "missing_balance"
EXCLUDE_MISSING_BRANCH = "missing_branch"
EXCLUDE_MISSING_SECTOR = "missing_sector"
EXCLUDE_MISSING_ACCOUNT = "missing_account_number"
EXCLUDE_DUPLICATE_ACCOUNT = "duplicate_account_number"
EXCLUDE_NEGATIVE_BALANCE = "negative_balance"


# ---------------------------------------------------------------------------
# Shared pseudonymisation and district-code normalization
# ---------------------------------------------------------------------------
PSEUDONYM_KEY_ENV = "QWRF_PSEUDONYM_KEY"
_MIN_PSEUDONYM_KEY_BYTES = 16


def _pseudonym_key() -> bytes:
    """Return the secret HMAC key for account pseudonyms.

    The key is read from the environment and never stored in the repository.
    Without it, account numbers could be recovered by hashing candidate numbers,
    so pseudonymisation refuses to run.
    """
    key = os.environ.get(PSEUDONYM_KEY_ENV, "").encode("utf-8")
    if len(key) < _MIN_PSEUDONYM_KEY_BYTES:
        raise RuntimeError(
            f"{PSEUDONYM_KEY_ENV} must be set to a secret of at least "
            f"{_MIN_PSEUDONYM_KEY_BYTES} bytes before pseudonymising accounts"
        )
    return key


def _pseudonymise_account(account_number: str | None) -> str:
    """Return a keyed (HMAC-SHA256) pseudonym after trimming whitespace."""
    normalised = "" if account_number is None else str(account_number).strip()
    if not normalised:
        return ""
    digest = hmac.new(_pseudonym_key(), normalised.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:16]


def _is_pseudonymised_account_ref(account_ref: str) -> bool:
    """Check that an account reference has the canonical 16-character hash form."""
    return len(account_ref) == 16 and all(
        character in "0123456789abcdef" for character in account_ref
    )


def _normalize_district_code(value) -> int | None:
    """Normalize a district code, accepting integral decimals but rejecting fractions."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    numeric = pd.to_numeric(pd.Series([text]), errors="coerce").iloc[0]
    if pd.isna(numeric) or not float(numeric).is_integer():
        return None
    return int(numeric)


# ---------------------------------------------------------------------------
# Geography lookup helpers
# ---------------------------------------------------------------------------
def build_normalized_pincode_lookup(geography: pd.DataFrame) -> dict:
    """Build one normalized lookup entry per pincode for reuse during R1."""
    grouped = {}
    for _, row in geography.iterrows():
        pincode_value = row.get("pincode")
        if pincode_value is None or pd.isna(pincode_value):
            continue
        pincode = str(pincode_value).strip()
        if not pincode:
            continue

        details = grouped.setdefault(
            pincode,
            {"statuses": set(), "district_codes": set(), "invalid_district_code": False},
        )
        status_value = row.get("mapping_status")
        if status_value is not None and not pd.isna(status_value):
            status = str(status_value).strip().lower()
            if status:
                details["statuses"].add(status)

        if "district_code" in geography.columns:
            code = _normalize_district_code(row.get("district_code"))
            if code is not None:
                details["district_codes"].add(code)
            else:
                details["invalid_district_code"] = True

    lookup = {}
    for pincode in sorted(grouped):
        details = grouped[pincode]
        statuses = details["statuses"]
        codes = details["district_codes"]
        if not statuses:
            status = ""
        elif len(statuses) > 1:
            status = "conflicting_mapping_status"
        else:
            status = next(iter(statuses))

        lookup[pincode] = {
            "mapping_status": status,
            "district_codes": codes,
            "district_code": next(iter(codes)) if len(codes) == 1 else None,
            "invalid_district_code": details["invalid_district_code"],
        }
    return lookup


def build_pincode_district_lookup(geography: pd.DataFrame) -> dict:
    """Map each valid pincode to one normalized integer district code."""
    lookup = {}
    for pincode, details in build_normalized_pincode_lookup(geography).items():
        if (
            details["mapping_status"] == "mapped"
            and details["district_code"] is not None
            and len(details["district_codes"]) == 1
            and not details["invalid_district_code"]
        ):
            lookup[pincode] = details["district_code"]
    return lookup


def build_district_name_lookup(geography: pd.DataFrame) -> dict:
    """Map ``district_code`` -> canonical district name.

    Returns a dict with entries for district codes that appear in the
    geography master for ``mapped`` pincodes.  Missing/NaN district codes
    are skipped.
    """
    lookup = {}
    for _, row in geography.iterrows():
        code = row.get("district_code")
        code_int = _normalize_district_code(code)
        if code_int is None:
            continue
        name = row.get("canonical_district_name")
        if not name:
            continue
        if code_int not in lookup:
            lookup[code_int] = str(name)
    return lookup


# ---------------------------------------------------------------------------
# Helper: classify a pincode exclusion reason
# ---------------------------------------------------------------------------

def classify_exclusion(pincode: str, geography: pd.DataFrame) -> str | None:
    """Return the exclusion reason for a pincode, or ``None`` if mapped."""
    lookup = build_normalized_pincode_lookup(geography)
    details = lookup.get(str(pincode).strip())
    if details is None:
        return EXCLUDE_OUTSIDE_PROJECT_SCOPE

    status = details["mapping_status"]
    if status == "conflicting_mapping_status":
        return EXCLUDE_AMBIGUOUS_DISTRICT
    if status == "outside_project_scope":
        return EXCLUDE_OUTSIDE_PROJECT_SCOPE
    if status == "ambiguous_district":
        return EXCLUDE_AMBIGUOUS_DISTRICT
    if status == "ambiguous_state":
        return EXCLUDE_AMBIGUOUS_STATE
    if status == "mapped":
        codes = details["district_codes"]
        if len(codes) == 0 or len(codes) > 1 or details["invalid_district_code"]:
            return EXCLUDE_AMBIGUOUS_DISTRICT
        return None
    return EXCLUDE_OUTSIDE_PROJECT_SCOPE


def _classify_account_exclusion(
    row: pd.Series,
    geography_lookup: dict,
    duplicate_accounts: frozenset = frozenset(),
) -> str | None:
    """Apply the documented R1 priority in one shared function.

    Priority:
    1. negative balance
    2. missing or non-numeric balance
    3. missing account number
    4. duplicate account number (every row of a repeated number is excluded,
       matching the R2 rule)
    5. missing branch ID
    6. missing agri sector
    7. geography mapping
    """
    balance_text = str(row.get("balance outstanding", "")).strip()
    if balance_text:
        try:
            balance = int(balance_text)
        except (TypeError, ValueError):
            balance = None
        if balance is not None and balance < 0:
            return EXCLUDE_NEGATIVE_BALANCE
    if not balance_text:
        return EXCLUDE_MISSING_BALANCE
    try:
        int(balance_text)
    except (TypeError, ValueError):
        return EXCLUDE_MISSING_BALANCE

    account_number = str(row.get("account number", "")).strip()
    if not account_number:
        return EXCLUDE_MISSING_ACCOUNT
    if account_number in duplicate_accounts:
        return EXCLUDE_DUPLICATE_ACCOUNT

    if not str(row.get("branch ID", "")).strip():
        return EXCLUDE_MISSING_BRANCH
    if not str(row.get("agri sector", "")).strip():
        return EXCLUDE_MISSING_SECTOR

    pincode = str(row.get("pincode", "")).strip()
    details = geography_lookup.get(pincode)
    if details is None:
        return EXCLUDE_OUTSIDE_PROJECT_SCOPE

    status = details["mapping_status"]
    if status == "conflicting_mapping_status":
        return EXCLUDE_AMBIGUOUS_DISTRICT
    if status == "outside_project_scope":
        return EXCLUDE_OUTSIDE_PROJECT_SCOPE
    if status == "ambiguous_district":
        return EXCLUDE_AMBIGUOUS_DISTRICT
    if status == "ambiguous_state":
        return EXCLUDE_AMBIGUOUS_STATE
    if status == "mapped":
        codes = details["district_codes"]
        if len(codes) == 0 or len(codes) > 1 or details["invalid_district_code"]:
            return EXCLUDE_AMBIGUOUS_DISTRICT
        return None
    return EXCLUDE_OUTSIDE_PROJECT_SCOPE


# ---------------------------------------------------------------------------
# Main aggregation function
# ---------------------------------------------------------------------------

def aggregate_exposure(
    portfolio_path: str | Path,
    geography_path: str | Path,
    output_dir: str | Path,
) -> dict:
    """Run the R1 exposure aggregation pipeline.

    Parameters
    ----------
    portfolio_path: path to the synthetic portfolio CSV
    geography_path: path to the geography master CSV
    output_dir: directory where the four output CSVs will be written

    Returns
    -------
    dict with keys::

        * ``portfolio_rows`` — total rows in the input portfolio
        * ``valid_rows`` — rows that passed all exclusion filters
        * ``reconciliation_status`` — ``"pass"`` when totals match
        * ``discrepancy_rupees`` — absolute difference between aggregated
          and portfolio ``balance outstanding`` totals
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    portfolio = pd.read_csv(portfolio_path, dtype=str).fillna("")
    geography = pd.read_csv(geography_path, dtype=str).fillna("")

    portfolio_rows = len(portfolio)

    account_numbers = portfolio["account number"].str.strip() if "account number" in portfolio.columns else pd.Series(dtype=str)
    account_counts = account_numbers[account_numbers != ""].value_counts()
    duplicate_accounts = frozenset(account_counts[account_counts > 1].index)

    # ------------------------------------------------------------------
    # Build lookup tables from geography master
    # ------------------------------------------------------------------
    geography_lookup = build_normalized_pincode_lookup(geography)
    pincode_district = build_pincode_district_lookup(geography)
    district_name_lookup = build_district_name_lookup(geography)

    # ------------------------------------------------------------------
    # Apply exclusions per row
    # ------------------------------------------------------------------
    exclusion_reasons = []
    valid_rows_list = []
    source_balance_total = 0
    excluded_exposure_by_reason = {}
    parseable_balance_rows = 0
    missing_balance_rows = 0
    invalid_balance_rows = 0

    for _, row in portfolio.iterrows():
        pincode = str(row.get("pincode", "")).strip()
        balance_str = str(row.get("balance outstanding", "")).strip()
        branch_id = str(row.get("branch ID", "")).strip()
        agri_sector = str(row.get("agri sector", "")).strip()
        account_number = str(row.get("account number", "")).strip()

        balance = None
        if balance_str:
            try:
                balance = int(balance_str)
                parseable_balance_rows += 1
            except (TypeError, ValueError):
                balance = None
                invalid_balance_rows += 1
        else:
            missing_balance_rows += 1
        if balance is not None:
            source_balance_total += balance

        reason = _classify_account_exclusion(row, geography_lookup, duplicate_accounts)
        if reason is not None:
            exclusion_reasons.append(reason)
            excluded_exposure_by_reason[reason] = (
                excluded_exposure_by_reason.get(reason, 0) + (balance if balance is not None else 0)
            )
            continue

        district_code = pincode_district[pincode]

        # 5) Pseudonymise account_ref
        account_ref = _pseudonymise_account(account_number)

        valid_rows_list.append(
            {
                "district": district_code,
                "agri sector": agri_sector,
                "branch ID": branch_id,
                "exposure_balance_outstanding": balance,
                "account_ref": account_ref,
                "pincode": pincode,
            }
        )

    valid_rows = len(valid_rows_list)

    if valid_rows_list:
        agg_df = pd.DataFrame(valid_rows_list)
    else:
        agg_df = pd.DataFrame(
            columns=["district", "agri sector", "branch ID",
                     "exposure_balance_outstanding", "account_ref"]
        )

    # ------------------------------------------------------------------
    # Output: account-level exposure for downstream risk modelling (R5)
    # ------------------------------------------------------------------
    account_exposure_columns = [
        "account_ref",
        "district",
        "agri sector",
        "branch ID",
        "exposure_balance_outstanding",
    ]

    account_exposure = (
        agg_df[account_exposure_columns].copy()
        if not agg_df.empty
        else pd.DataFrame(columns=account_exposure_columns)
    )

    account_exposure.to_csv(
        output_dir / "exposure_by_account_v1.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Aggregate exposure by (district, agri sector, branch ID)
    # ------------------------------------------------------------------
    if not agg_df.empty:
        aggregated = (
            agg_df.groupby(["district", "agri sector", "branch ID"], as_index=False)
            .agg(
                exposure_balance_outstanding=("exposure_balance_outstanding", "sum"),
                account_count=("account_ref", "count"),
            )
            .sort_values(["district", "agri sector", "branch ID"])
            .reset_index(drop=True)
        )
    else:
        aggregated = pd.DataFrame(
            columns=["district", "agri sector", "branch ID",
                     "exposure_balance_outstanding", "account_count"]
        )

    # ------------------------------------------------------------------
    # Output 1: exposure_by_district_sector_branch_v1.csv
    # ------------------------------------------------------------------
    aggregated.to_csv(
        output_dir / "exposure_by_district_sector_branch_v1.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Output 2: exposure_district_totals_v1.csv
    # ------------------------------------------------------------------
    district_totals = (
        aggregated.groupby("district", as_index=False)
        .agg(total_exposure=("exposure_balance_outstanding", "sum"))
        .sort_values("district")
        .reset_index(drop=True)
    )
    district_totals.to_csv(
        output_dir / "exposure_district_totals_v1.csv", index=False
    )

    # ------------------------------------------------------------------
    # Output 3: exposure_reconciliation_v1.csv
    # ------------------------------------------------------------------
    # Independent source and aggregation totals
    valid_balance_total = sum(r["exposure_balance_outstanding"] for r in valid_rows_list)
    aggregated_total = int(aggregated["exposure_balance_outstanding"].sum()) if not aggregated.empty else 0
    excluded_exposure_total = sum(excluded_exposure_by_reason.values())
    discrepancy = abs(source_balance_total - (aggregated_total + excluded_exposure_total))

    recon_rows = []
    recon_rows.append(
        {
            "metric": "aggregated_exposure_total",
            "value": aggregated_total,
            "status": "pass" if discrepancy == 0 else "fail",
            "detail": f"Source total: {source_balance_total}; Valid source exposure: {valid_balance_total}; Aggregated: {aggregated_total}",
        }
    )
    recon_rows.append(
        {
            "metric": "source_portfolio_total_balance_outstanding",
            "value": source_balance_total,
            "status": "pass" if discrepancy == 0 else "fail",
            "detail": "Original source sum of all parseable balances, including excluded negative balances",
        }
    )
    recon_rows.append(
        {
            "metric": "valid_source_exposure",
            "value": valid_balance_total,
            "status": "pass" if valid_balance_total == aggregated_total else "fail",
            "detail": "Source balance sum for accounts that pass every validation rule",
        }
    )
    recon_rows.append(
        {
            "metric": "parseable_balance_rows",
            "value": parseable_balance_rows,
            "status": "note",
            "detail": "Portfolio records with integer-parseable balances",
        }
    )
    recon_rows.append(
        {
            "metric": "missing_balance_rows",
            "value": missing_balance_rows,
            "status": "note",
            "detail": "Portfolio records with blank balances; excluded without a rupee contribution",
        }
    )
    recon_rows.append(
        {
            "metric": "invalid_balance_rows",
            "value": invalid_balance_rows,
            "status": "note",
            "detail": "Portfolio records with non-numeric balances; excluded without a rupee contribution",
        }
    )
    recon_rows.append(
        {
            "metric": "excluded_exposure_total",
            "value": excluded_exposure_total,
            "status": "pass" if source_balance_total == aggregated_total + excluded_exposure_total else "fail",
            "detail": "Parseable balance amount excluded under R1 rules; missing or invalid balances contribute zero",
        }
    )
    recon_rows.append(
        {
            "metric": "reconciliation_discrepancy",
            "value": discrepancy,
            "status": "pass" if discrepancy == 0 else "fail",
            "detail": "Source total minus (aggregated exposure plus excluded exposure)",
        }
    )

    # Per-exclusion reason count and rupee breakdown
    reason_counts = pd.Series(exclusion_reasons).value_counts().to_dict() if exclusion_reasons else {}
    for reason, count in sorted(reason_counts.items()):
        recon_rows.append(
            {
                "metric": f"excluded_{reason}",
                "value": count,
                "status": "note",
                "detail": f"{count} accounts excluded for {reason}; excluded exposure rupees: {excluded_exposure_by_reason.get(reason, 0)}",
            }
        )
        recon_rows.append(
            {
                "metric": f"excluded_exposure_{reason}",
                "value": excluded_exposure_by_reason.get(reason, 0),
                "status": "note",
                "detail": f"Excluded rupee amount for {reason}",
            }
        )
    recon_rows.append(
        {
            "metric": "portfolio_total_balance_outstanding",
            "value": source_balance_total,
            "status": "note",
            "detail": "Original source portfolio sum of parseable balances",
        }
    )

    recon_df = pd.DataFrame(recon_rows)
    recon_df.to_csv(output_dir / "exposure_reconciliation_v1.csv", index=False)

# ------------------------------------------------------------------
    # Output 4: exclusion_report_v1.csv
    # ------------------------------------------------------------------
    # Build exclusion report using the exact same shared classification logic
    exclusion_entries = []
    for _, row in portfolio.iterrows():
        pincode = str(row.get("pincode", "")).strip()
        account_number = str(row.get("account number", "")).strip()
        account_ref = _pseudonymise_account(account_number)
        reason = _classify_account_exclusion(row, geography_lookup, duplicate_accounts)
        if reason is not None:
            exclusion_entries.append(
                {"pincode": pincode, "account_ref": account_ref, "exclusion_reason": reason}
            )

    if exclusion_entries:
        excl_df = pd.DataFrame(exclusion_entries)
        expected_cols = ["pincode", "account_ref", "exclusion_reason"]
        excl_df = excl_df[[c for c in expected_cols if c in excl_df.columns]]
        for c in expected_cols:
            if c not in excl_df.columns:
                excl_df[c] = ""
    else:
        excl_df = pd.DataFrame(columns=["pincode", "account_ref", "exclusion_reason"])

    excl_df.to_csv(output_dir / "exclusion_report_v1.csv", index=False)

    # ------------------------------------------------------------------
    # Reconciliation result
    # ------------------------------------------------------------------
    reconciliation_status = "pass" if discrepancy == 0 else "fail"

    return {
        "portfolio_rows": portfolio_rows,
        "valid_rows": valid_rows,
        "reconciliation_status": reconciliation_status,
        "discrepancy_rupees": discrepancy,
        "source_balance_total": source_balance_total,
        "valid_source_exposure": valid_balance_total,
        "excluded_exposure_total": excluded_exposure_total,
        "excluded_exposure_by_reason": dict(sorted(excluded_exposure_by_reason.items())),
        "parseable_balance_rows": parseable_balance_rows,
        "missing_balance_rows": missing_balance_rows,
        "invalid_balance_rows": invalid_balance_rows,
    }


# ======================================================================
# R2: Insurance coverage assessment
# ======================================================================

IRULE_INSURED_ACTIVE = "insured_active"
IRULE_EXPIRING_WITHIN_30_DAYS = "expiring_within_30_days"
IRULE_EXPIRED = "expired"
IRULE_PENDING = "pending"
IRULE_UNINSURED = "uninsured"
IRULE_30DAY_WINDOW = 30


def _parse_date(date_str: str) -> date | None:
    """Parse a date string in YYYY-MM-DD format.

    Returns a datetime.date object or None if unparseable.
    """
    if date_str is None:
        return None
    text = str(date_str).strip()
    if (
        len(text) != 10
        or text[4] != "-"
        or text[7] != "-"
        or not (text[:4] + text[5:7] + text[8:]).isdigit()
    ):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _generate_insurance_sidecar(
    portfolio: pd.DataFrame,
    geo: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate the insurance sidecar CSV from the synthetic portfolio.

    The sidecar is keyed by account_ref (deterministic SHA-256 pseudonym
    of the portfolio's account number).  Fields that are blank/missing in
    the portfolio are carried through as blank strings.

    Returns a DataFrame with columns:
        account_ref, crop_insurance_available, insurance_start_date,
        insurance_end_date.
    """
    import hashlib

    rows = []
    for _, row in portfolio.iterrows():
        account_number = str(row.get("account number", "")).strip()
        account_ref = _pseudonymise_account(account_number) if account_number else ""

        crop_insurance = str(row.get("crop_insurance_available", "")).strip()
        start_date = str(row.get("insurance_start_date", "")).strip()
        end_date = str(row.get("insurance_end_date", "")).strip()

        rows.append(
            {
                "account_ref": account_ref,
                "crop_insurance_available": crop_insurance,
                "insurance_start_date": start_date,
                "insurance_end_date": end_date,
            }
        )

    return pd.DataFrame(rows)


def _validate_synthetic_seed(seed) -> None:
    """Validate a synthetic sidecar seed with a clear caller-facing error."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed > (1 << 64) - 1:
        raise ValueError("seed must be between 0 and 18446744073709551615")


def _generate_synthetic_insurance_sidecar(
    account_numbers: list[str],
    window: int = IRULE_30DAY_WINDOW,
    seed: int = 73,
    reporting_dates: list[str] | None = None,
) -> pd.DataFrame:
    """Generate a deterministic synthetic insurance sidecar for demonstration.

    The original synthetic portfolio (SYNTHETIC_not_PNB_data_portfolio_v1.csv)
    has no insurance-related columns.  This function creates a synthetic sidecar
    explicitly labelled with Y/N values and valid date ranges for demonstration
    and test purposes.

    Rules (deterministic per account number):
      - 60% : ``Y`` with realistic start/end dates that map to the five
              business statuses (insured_active, expiring_within_30_days,
              expired, pending).
      - 20% : ``N`` with blank dates  (explicitly uninsured).
      - 20% : blank availability with all dates empty  (missing/unknown).
    The ``seed`` argument controls overall reproducibility; per-account
    determinism is achieved via SHA-256 hashing of the account number.
    ``reporting_dates`` may supply one reporting date per account; synthetic
    insurance dates are generated relative to those dates.

    Returns a DataFrame with columns:
        account_ref, crop_insurance_available, insurance_start_date,
        insurance_end_date.
    """
    if reporting_dates is not None:
        try:
            reporting_date_count = len(reporting_dates)
        except TypeError as exc:
            raise ValueError(
                "reporting_dates must contain exactly one date per account_number"
            ) from exc
        if reporting_date_count != len(account_numbers):
            raise ValueError(
                "reporting_dates must contain exactly one date per account_number"
            )
        parsed_reporting_dates = []
        for index, reporting_text in enumerate(reporting_dates):
            reporting = _parse_date(reporting_text)
            if reporting is None:
                account_number = account_numbers[index]
                raise ValueError(
                    "invalid reporting_date for account "
                    f"{account_number!r}: {reporting_text!r}"
                )
            parsed_reporting_dates.append(reporting)
    else:
        fallback_reporting = date(2026, 10, 31)
        parsed_reporting_dates = [fallback_reporting] * len(account_numbers)

    _validate_synthetic_seed(seed)
    import random

    rows_by_ref = {}
    for index, acct in enumerate(account_numbers):
        account_number = "" if acct is None else str(acct).strip()
        acct_ref = _pseudonymise_account(account_number)
        if not acct_ref or acct_ref in rows_by_ref:
            continue
        reporting = parsed_reporting_dates[index]
        account_seed = int.from_bytes(
            hashlib.sha256(account_number.encode("utf-8")).digest()[:8],
            "big",
        )
        rng = random.Random((seed ^ account_seed) & ((1 << 64) - 1))

        r = rng.random()
        if r < 0.6:
            status_r = rng.random()
            if status_r < 0.25:
                start_date = reporting - timedelta(days=rng.randint(30, 365))
                end_date = reporting + timedelta(days=rng.randint(31, 365))
            elif status_r < 0.5:
                start_date = reporting - timedelta(days=rng.randint(30, 365))
                end_date = reporting + timedelta(days=rng.randint(1, window))
            elif status_r < 0.75:
                start_date = reporting - timedelta(days=rng.randint(30, 365))
                end_date = reporting - timedelta(days=rng.randint(0, 30))
            else:
                start_date = reporting + timedelta(days=rng.randint(1, 90))
                end_date = start_date + timedelta(days=rng.randint(30, 180))
            crop = "Y"
            start_str = start_date.isoformat()
            end_str = end_date.isoformat()
        elif r < 0.8:
            crop = "N"
            start_str = ""
            end_str = ""
        else:
            crop = ""
            start_str = ""
            end_str = ""

        rows_by_ref[acct_ref] = {
            "account_ref": acct_ref,
            "crop_insurance_available": crop,
            "insurance_start_date": start_str,
            "insurance_end_date": end_str,
            "insurance_data_source": "synthetic",
        }

    return pd.DataFrame(list(rows_by_ref.values()))


def _generate_synthetic_sidecar(
    account_numbers: list[str],
    window: int = IRULE_30DAY_WINDOW,
    seed: int = 73,
    reporting_dates: list[str] | None = None,
) -> pd.DataFrame:
    """Convenience alias for ``_generate_synthetic_insurance_sidecar``.

    Kept for backward compatibility with any external imports.
    """
    return _generate_synthetic_insurance_sidecar(
        account_numbers,
        window=window,
        seed=seed,
        reporting_dates=reporting_dates,
    )


def _classify_insurance(
    crop_insurance: str,
    start_date_str: str,
    end_date_str: str,
    reporting_date: str,
    window: int = IRULE_30DAY_WINDOW,
) -> tuple[str, bool]:
    """Classify an account's insurance status based on the rules.

    Returns (status, window_applied) where status is one of:
        insured_active, expiring_within_30_days, expired, pending, uninsured.

    Validation takes priority: missing/invalid dates, start after end,
    etc.  Invalid records return (None, True) so the caller can report
    them separately.

    Rule order (pending checked before expiry):
      1. N -> uninsured
      2. Y with missing start date -> validation error -> None
      3. Y with missing end date -> validation error -> None
      4. Y with start after end -> validation error -> None
      5. Y with future start date -> pending
      6. Y with end <= reporting_date -> expired
      7. Y with end > reporting_date and end <= reporting_date + window -> expiring_within_30_days
      8. Y with end > reporting_date + window -> insured_active
    """
    # Normalise crop_insurance flag
    # Blank/whitespace-only = missing data, not "uninsured"
    if not crop_insurance or not crop_insurance.strip():
        return None, True  # missing/invalid - caller will report

    flag = crop_insurance.strip().upper()

    # Rule 1: N -> uninsured
    if flag == "N":
        return IRULE_UNINSURED, True

    # Rule 2-4: Y records need valid dates
    if flag == "Y":
        start_date = _parse_date(start_date_str)
        end_date = _parse_date(end_date_str)

        # Missing start date -> validation error
        if start_date is None:
            return None, True  # caller will report as invalid
        # Missing end date -> validation error
        if end_date is None:
            return None, True
        # Start date after end date -> validation error
        if start_date > end_date:
            return None, True

        # Rule 5: Future start date -> pending
        # We compare start_date against reporting_date; if start_date > reporting_date -> pending
        # But we need reporting_date as a date object
        reporting_dt = _parse_date(reporting_date)
        if reporting_dt is None:
            return None, True

        # Actually let me re-read the rules more carefully:
        # "Y with a future insurance_start_date -> pending"
        # This means if the start date is in the future relative to reporting_date
        if reporting_dt and start_date > reporting_dt:
            return IRULE_PENDING, True

        # Rule 6: Y with insurance_end_date on or before reporting_date -> expired
        if end_date <= reporting_dt:
            return IRULE_EXPIRED, True

        # Rule 7: Y with insurance_end_date after reporting_date and on or before reporting_date + 30 days -> expiring_within_30_days
        cutoff_dt = reporting_dt + timedelta(days=window)
        if reporting_dt < end_date <= cutoff_dt:
            return IRULE_EXPIRING_WITHIN_30_DAYS, True

        # Rule 8: Y with insurance_end_date beyond reporting_date + 30 days -> insured_active
        if end_date > cutoff_dt:
            return IRULE_INSURED_ACTIVE, True

    # Default fallthrough (should not happen with well-formed input)
    return IRULE_UNINSURED, True


def _validate_insurance_record(
    crop_insurance: str,
    start_date_str: str,
    end_date_str: str,
) -> str | None:
    """Return a validation reason, or None when the insurance record is valid."""
    flag = str(crop_insurance or "").strip().upper()
    start_text = str(start_date_str or "").strip()
    end_text = str(end_date_str or "").strip()

    if flag == "N":
        if start_text or end_text:
            return "inconsistent_insurance_record"
        return None

    if flag != "Y":
        return "missing_or_invalid_insurance_data"

    start_date = _parse_date(start_text)
    end_date = _parse_date(end_text)
    if start_date is None or end_date is None:
        return "missing_or_invalid_insurance_data"
    if start_date > end_date:
        return "missing_or_invalid_insurance_data"
    return None


def run_insurance_classification(
    portfolio_path: str | Path,
    output_dir: str | Path,
    window: int = IRULE_30DAY_WINDOW,
    seed: int = 73,
    sidecar_input: str | Path | pd.DataFrame | None = None,
    portfolio_insurance_source: str = "synthetic",
    allow_synthetic_sidecar: bool = False,
) -> dict:
    """Run the R2 insurance classification pipeline.

    Parameters
    ----------
    portfolio_path: path to the synthetic portfolio CSV
    output_dir: directory where insurance_classification_v1.csv will be written
    window: 30-day window configurable parameter (default 30)
    seed: deterministic seed used only for synthetic sidecar generation
    sidecar_input: optional independent sidecar CSV path or DataFrame. The
        sidecar must contain pseudonymous account_ref and insurance fields.
        When omitted, portfolio insurance columns take precedence over
        deterministic synthetic generation.
    portfolio_insurance_source: provenance of the insurance columns in the
        portfolio, either ``"real"`` or ``"synthetic"``. It must be declared
        by the caller; it defaults to ``"synthetic"`` because every portfolio
        in this repository is synthetic.
    allow_synthetic_sidecar: must be True before the pipeline generates
        random insurance records for a portfolio that has no insurance
        columns and no sidecar. Without it the run is refused, so invented
        coverage cannot reach the risk layer by default.

    Returns
    -------
    dict with keys:
        - portfolio_rows: total rows in the input portfolio
        - classified_rows: number of accounts successfully classified
        - invalid_accounts: list of account_ref values that failed validation
        - reconciliation_status: "pass" when classification complete
        - discrepancy_rupees: always 0 (no financial reconciliation for R2)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    portfolio = pd.read_csv(portfolio_path, dtype=str).fillna("")
    portfolio_rows = len(portfolio)

    # ------------------------------------------------------------------
    # Use an independently supplied sidecar when present; otherwise preserve
    # the existing portfolio-column and synthetic generation behavior.
    # ------------------------------------------------------------------
    if portfolio_insurance_source not in {"real", "synthetic"}:
        raise ValueError("portfolio_insurance_source must be 'real' or 'synthetic'")
    has_independent_sidecar = sidecar_input is not None
    invalid_sidecar_ref_indices = set()
    if has_independent_sidecar:
        if isinstance(sidecar_input, pd.DataFrame):
            sidecar = sidecar_input.copy()
        elif isinstance(sidecar_input, (str, Path)):
            sidecar = pd.read_csv(sidecar_input, dtype=str)
        else:
            raise TypeError("sidecar_input must be a CSV path, DataFrame, or None")

        sidecar = sidecar.fillna("")
        required_sidecar_columns = {
            "account_ref",
            "crop_insurance_available",
            "insurance_start_date",
            "insurance_end_date",
        }
        missing_sidecar_columns = sorted(
            required_sidecar_columns - set(sidecar.columns)
        )
        if missing_sidecar_columns:
            raise ValueError(
                "sidecar_input is missing required columns: "
                + ", ".join(missing_sidecar_columns)
            )
        sidecar = sidecar.reset_index(drop=True)
        normalized_refs = []
        for index, value in enumerate(sidecar["account_ref"].tolist()):
            ref = str(value).strip()
            if ref and not _is_pseudonymised_account_ref(ref):
                invalid_sidecar_ref_indices.add(index)
                normalized_refs.append("")
            else:
                normalized_refs.append(ref)
        sidecar["account_ref"] = normalized_refs
        if "insurance_data_source" not in sidecar.columns:
            sidecar["insurance_data_source"] = "real"
        else:
            sidecar["insurance_data_source"] = (
                sidecar["insurance_data_source"].astype(str).str.strip()
            )
            sidecar.loc[
                sidecar["insurance_data_source"] == "",
                "insurance_data_source",
            ] = "real"

        allowed_sources = {"real", "synthetic"}
        invalid_sources = sorted(
            set(sidecar["insurance_data_source"]) - allowed_sources
        )
        if invalid_sources:
            raise ValueError(
                "insurance_data_source must contain only 'real' or 'synthetic'"
            )

    elif "crop_insurance_available" in portfolio.columns:
        # Portfolio contains insurance columns — use the real sidecar generator
        sidecar = _generate_insurance_sidecar(portfolio)
        sidecar["insurance_data_source"] = portfolio_insurance_source
    else:
        if not allow_synthetic_sidecar:
            raise ValueError(
                "portfolio has no insurance columns and no sidecar_input was given; "
                "pass allow_synthetic_sidecar=True to generate synthetic insurance "
                "records for development and testing"
            )
        # No insurance columns in the portfolio — use the deterministic
        # synthetic sidecar generator for demonstration/testing purposes.
        # This ensures the classification pipeline produces meaningful
        # results (all five business statuses) without inventing real PNB data.
        account_numbers_for_synthetic = []
        reporting_dates_for_synthetic = []
        if "account number" in portfolio.columns:
            account_counts = {}
            for account_number in (
                str(value).strip() for value in portfolio["account number"].tolist()
            ):
                if account_number:
                    ref = _pseudonymise_account(account_number)
                    account_counts[ref] = account_counts.get(ref, 0) + 1

            for _, prow in portfolio.iterrows():
                account_number = str(prow.get("account number", "")).strip()
                reporting_date = (
                    str(prow.get("reporting_date", "")).strip()
                    if "reporting_date" in portfolio.columns
                    else ""
                )
                account_ref = _pseudonymise_account(account_number)
                if (
                    account_number
                    and account_ref
                    and account_counts.get(account_ref, 0) == 1
                    and _parse_date(reporting_date) is not None
                ):
                    account_numbers_for_synthetic.append(account_number)
                    reporting_dates_for_synthetic.append(reporting_date)

        sidecar = _generate_synthetic_insurance_sidecar(
            account_numbers_for_synthetic,
            seed=seed,
            reporting_dates=reporting_dates_for_synthetic,
        )

    # Build a lookup without silently overwriting duplicate sidecar refs.
    sidecar_lookup = {}
    sidecar_ref_counts = {}
    blank_sidecar_ref_rows = 0
    for row_index, (_, srow) in enumerate(sidecar.iterrows()):
        if row_index in invalid_sidecar_ref_indices:
            continue
        ref = str(srow.get("account_ref", "")).strip()
        if not ref:
            blank_sidecar_ref_rows += 1
            continue
        sidecar_ref_counts[ref] = sidecar_ref_counts.get(ref, 0) + 1
        if sidecar_ref_counts[ref] == 1:
            sidecar_lookup[ref] = srow

    duplicate_sidecar_refs = sorted(
        ref for ref, count in sidecar_ref_counts.items() if count > 1
    )
    portfolio_refs = {
        _pseudonymise_account(str(prow.get("account number", "")).strip())
        for _, prow in portfolio.iterrows()
    }
    portfolio_refs.discard("")
    portfolio_ref_counts = {}
    for _, prow in portfolio.iterrows():
        account_number = str(prow.get("account number", "")).strip()
        ref = _pseudonymise_account(account_number)
        if ref:
            portfolio_ref_counts[ref] = portfolio_ref_counts.get(ref, 0) + 1
    duplicate_portfolio_refs = sorted(
        ref for ref, count in portfolio_ref_counts.items() if count > 1
    )
    extra_sidecar_refs = sorted(set(sidecar_lookup) - portfolio_refs)

    # ------------------------------------------------------------------
    # Classify each portfolio account
    # ------------------------------------------------------------------
    classified_rows = []
    invalid_accounts = []
    invalid_records = []
    portfolio_invalid_rows = 0

    if invalid_sidecar_ref_indices:
        invalid_records.append({
            "account_ref": "",
            "validation_reason": "invalid_account_ref",
        })
    if has_independent_sidecar:
        if blank_sidecar_ref_rows:
            invalid_records.append({
                "account_ref": "",
                "validation_reason": "missing_sidecar_account_ref",
            })
    for ref in duplicate_sidecar_refs:
        invalid_records.append({
            "account_ref": ref,
            "validation_reason": "duplicate_sidecar_account_ref",
        })
    for ref in extra_sidecar_refs:
        invalid_records.append({
            "account_ref": ref,
            "validation_reason": "extra_sidecar_account_ref",
        })

    for _, prow in portfolio.iterrows():
        account_number = str(prow.get("account number", "")).strip()
        account_ref = _pseudonymise_account(account_number) if account_number else ""
        reporting_date = str(prow.get("reporting_date", "")).strip()

        if not account_number:
            invalid_accounts.append("")
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": "",
                "validation_reason": "missing_account_number",
            })
            continue

        if account_ref in duplicate_portfolio_refs:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": account_ref,
                "validation_reason": "duplicate_portfolio_account_ref",
            })
            continue

        reporting_dt = _parse_date(reporting_date)
        if reporting_dt is None:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": account_ref,
                "validation_reason": "missing_or_invalid_reporting_date",
            })
            continue

        if account_ref in duplicate_sidecar_refs:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            continue

        # Look up sidecar record by account_ref
        srow = sidecar_lookup.get(account_ref)

        # Case: missing sidecar record
        if srow is None:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": account_ref,
                "validation_reason": "missing_sidecar_record",
            })
            continue

        crop_insurance = srow.get("crop_insurance_available", "") or ""
        start_date = srow.get("insurance_start_date", "") or ""
        end_date = srow.get("insurance_end_date", "") or ""

        validation_reason = _validate_insurance_record(
            crop_insurance, start_date, end_date
        )
        if validation_reason is not None:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": account_ref,
                "validation_reason": validation_reason,
            })
            continue

        status, window_applied = _classify_insurance(
            crop_insurance, start_date, end_date, reporting_date, window
        )

        # Handle validation errors (status is None)
        if status is None:
            invalid_accounts.append(account_ref)
            portfolio_invalid_rows += 1
            invalid_records.append({
                "account_ref": account_ref,
                "validation_reason": "missing_or_invalid_insurance_data",
            })
            continue

        # Every successfully processed account receives exactly one status
        classified_rows.append(
            {
                "account_ref": account_ref,
                "crop_insurance_available": crop_insurance,
                "insurance_start_date": start_date,
                "insurance_end_date": end_date,
                "reporting_date": reporting_date,
                "insurance_status": status,
                "insurance_30day_window_applied": window_applied,
                "insurance_data_source": srow.get("insurance_data_source", "real"),
            }
        )

    # ------------------------------------------------------------------
    # Write classified insurance output
    output_df = pd.DataFrame(
        classified_rows,
        columns=[
            "account_ref",
            "crop_insurance_available",
            "insurance_start_date",
            "insurance_end_date",
            "reporting_date",
            "insurance_status",
            "insurance_30day_window_applied",
            "insurance_data_source",
        ],
    )
    output_df.to_csv(
        output_dir / "insurance_classification_v1.csv",
        index=False,
    )

    # Keep one report row per distinct reference/reason finding. Portfolio
    # row counts are tracked separately and remain row-based.
    unique_invalid_records = []
    seen_invalid_findings = set()
    for record in invalid_records:
        finding = (record["account_ref"], record["validation_reason"])
        if finding not in seen_invalid_findings:
            seen_invalid_findings.add(finding)
            unique_invalid_records.append(record)

    # Write invalid account validation report
    invalid_df = pd.DataFrame(
        unique_invalid_records,
        columns=["account_ref", "validation_reason"],
    )
    invalid_df.to_csv(
        output_dir / "insurance_validation_report_v1.csv",
        index=False,
    )

    # Account-level reconciliation
    accounted_rows = len(classified_rows) + portfolio_invalid_rows
    unaccounted_rows = portfolio_rows - accounted_rows

    reconciliation_status = (
        "pass" if unaccounted_rows == 0 else "fail"
    )

    return {
        "portfolio_rows": portfolio_rows,
        "classified_rows": len(classified_rows),
        "invalid_accounts": invalid_accounts,
        "invalid_rows": portfolio_invalid_rows,
        "accounted_rows": accounted_rows,
        "unaccounted_rows": unaccounted_rows,
        "invalid_sidecar_account_ref_rows": len(invalid_sidecar_ref_indices),
        "duplicate_sidecar_account_refs": duplicate_sidecar_refs,
        "extra_sidecar_account_refs": extra_sidecar_refs,
        "duplicate_portfolio_account_refs": duplicate_portfolio_refs,
        "reconciliation_status": reconciliation_status,
        "discrepancy_rupees": 0,
    }