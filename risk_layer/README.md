# R1: Exposure Aggregation by District, Agri Sector, and Branch ID

## Purpose

The R1 exposure aggregation module aggregates `balance outstanding` from a synthetic loan portfolio by the dimensions of **(district, agri sector, branch ID)** using a geography master for pincode-to-district mapping. The module applies explicit validation and exclusion rules, produces four output CSVs, and ensures no personally identifiable information (PII) appears in any output.

This is **synthetic portfolio analysis** and is **not validated against real PNB borrower data**. The synthetic portfolio contains 5,000 accounts used for development and testing purposes only.

## Input Files

### Synthetic Portfolio (`SYNTHETIC_not_PNB_data_portfolio_v1.csv`)

- **5,000 rows** of loan account data
- Relevant fields per row:
  - `pincode` — 6-digit postal code used for district lookup
  - `balance outstanding` — exposure measure in rupees (integer, **not** `sanction amount`)
  - `branch ID` — e.g. `BR101`
  - `agri sector` — e.g. `Horticulture`, `Farm Mechanization`, `Crop Production`, `Non-Agri`, `Irrigation`
  - `account number` — used for keyed pseudonymisation (HMAC-SHA256, first 16 hex chars; see below)
  - `customer ID`, `customer name`, `borrowers address` — **excluded from all outputs** (PII)

### Geography Master (`geography_master_v1.csv`)

- **19,300 entries** mapping pincodes to districts
- Columns relevant to R1:
  - `pincode` — 6-digit string
  - `mapping_status` — one of: `mapped`, `outside_project_scope`, `ambiguous_district`, `ambiguous_state`
  - `district_code` — integer 502–523 (may be NaN for non-mapped pincodes)
  - `canonical_district_name` — district name string
  - `state_name`, `state_code`, `cluster_id`, `climate_zone` — not used in aggregation

## Aggregation Dimensions

Output is grouped by the tuple **(district, agri sector, branch ID)** where:

- **district** — derived from pincode via the geography master (`district_code` integer 502–523)
- **agri sector** — the `agri sector` field from the portfolio
- **branch ID** — the `branch ID` field from the portfolio

Rows are aggregated by summing `balance outstanding` within each group and counting the number of accounts.

## Exposure Measure

- **`balance outstanding`** — the rupee amount is the exposure measure
- **`sanction amount`** is **never** used; doing so would produce incorrect results
- Aggregated totals are sums of `balance outstanding` only

## Validation and Exclusion Rules

Accounts are screened in the following order. Accounts failing any check are excluded with a recorded reason and never enter exposure totals.

| Rule | Condition | Exclusion Reason |
|---|---|---|
| Negative balance | `balance outstanding < 0` | `negative_balance` |
| Missing balance (empty) | `balance outstanding` is blank | `missing_balance` |
| Non-numeric balance | `balance outstanding` cannot be parsed as integer | `missing_balance` |
| Missing account number | `account number` is blank | `missing_account_number` |
| Duplicate account number | `account number` appears on more than one portfolio row; every copy is excluded, matching the R2 rule | `duplicate_account_number` |
| Missing branch ID | `branch ID` field is blank/empty | `missing_branch` |
| Missing agri sector | `agri sector` field is blank/empty | `missing_sector` |
| Unmapped pincode | Pincode not present in geography master | `outside_project_scope` |
| Ambiguous district | `mapping_status == ambiguous_district` | `ambiguous_district` |
| Ambiguous state | `mapping_status == ambiguous_state` | `ambiguous_state` |
| Duplicate/conflicting pincode | Same pincode maps to >1 district_code in geography master | `ambiguous_district` |

The priority order is: negative balance, missing balance, missing account number, duplicate account number, missing branch, missing sector, then geography.

> **Note**: Zero (`0`) balance is treated as valid and included in exposure totals. Only strictly negative values are excluded.

## Account Reference Pseudonymisation

- Each account's `account number` is hashed using **HMAC-SHA256** with a secret key
- The output is the **first 16 hexadecimal characters** of the digest
- The key is read from the environment variable `QWRF_PSEUDONYM_KEY` (at least 16 bytes). It is never stored in the repository. If the variable is unset or too short, pseudonymisation raises an error and nothing is written
- The reference is deterministic for a given key: the same account number and key always produce the same reference. Changing the key changes every reference, so keep the key fixed for the life of a dataset and store it in the approved secret store
- An unkeyed hash is not used, because account numbers can be recovered by hashing candidate numbers
- Original account numbers, customer IDs, names, and addresses **never appear** in any output CSV
- These references are pseudonyms, not anonymisation or encryption. Anyone holding the key can recompute them, so the key must be access-controlled

## Generated Output Files

All CSVs are written to the directory supplied through the required `output_dir` parameter.

### 1. `exposure_by_district_sector_branch_v1.csv`

- grouped by **(district, agri sector, branch ID)**
- Columns: `district`, `agri sector`, `branch ID`, `exposure_balance_outstanding`, `account_count`
- `exposure_balance_outstanding` is integer rupees; `account_count` is integer count

### 2. `exposure_district_totals_v1.csv`

- grouped by **district** only
- Columns: `district`, `total_exposure`
- `total_exposure` is integer rupees sum across all agri sectors and branch IDs within the district

### 3. `exposure_reconciliation_v1.csv`

- Reconciliation of portfolio total vs aggregated total
- Columns: `metric`, `value`, `status`, `detail`
- Includes:
  - `aggregated_exposure_total` — sum of all valid aggregated exposure
  - `source_portfolio_total_balance_outstanding` — sum of all parseable source balances, including excluded balances
  - Per-exclusion‑reason breakdown rows (e.g. `excluded_negative_balance`)
  - Status: `pass` when totals match, `fail` otherwise

### 4. `exclusion_report_v1.csv`

- One row per excluded account
- Columns: `pincode`, `account_ref`, `exclusion_reason`
- `account_ref` is the keyed HMAC-SHA256 first‑16‑hex pseudonym (not the original account number)
- No PII columns (no customer name, ID, or address)

### 5. `exposure_by_account_v1.csv`

- One row per valid, unique account included in the R1 exposure aggregation
- Columns: `account_ref`, `district`, `agri sector`, `branch ID`, `exposure_balance_outstanding`
- `account_ref` is the keyed HMAC-SHA256 first-16-hex pseudonym, not the original account number
- `exposure_balance_outstanding` is the account-level outstanding exposure in integer rupees
- Original account numbers, customer IDs, names, addresses, and pincodes are not included in this file
- Accounts excluded by R1 validation, including missing or duplicate account numbers, do not appear
- The sum of account-level exposure should reconcile with the valid aggregated exposure total
- This output supports downstream account-level risk modelling (R5); it is not a credit-risk score or lending decision

## How to Run

### Install dependencies

```cmd
pip install pandas pytest
```

### R1: Exposure aggregation

There is no R1 command-line entry point. Run the public Python API from the repository root:

```python
from risk_layer.exposure_aggregation import aggregate_exposure

result = aggregate_exposure(
    portfolio_path="path/to/synthetic_portfolio.csv",
    geography_path="path/to/geography_master.csv",
    output_dir="risk_layer_test_output",
)
print(result)
```

R1 reconciliation uses `source_balance_total = aggregated_exposure_total + excluded_exposure_total`.
Missing and invalid balances contribute zero rupee exposure and are reported as `missing_balance`.

### R2: Insurance classification

There is no R2 command-line entry point. For an independent real insurance
sidecar, pass its CSV path or a pandas DataFrame through `sidecar_input`:

```python
from risk_layer.exposure_aggregation import run_insurance_classification

result = run_insurance_classification(
    portfolio_path="path/to/synthetic_portfolio.csv",
    output_dir="risk_layer_test_output",
    sidecar_input="path/to/insurance_sidecar.csv",
)
print(result)
```

The sidecar must contain `account_ref`, `crop_insurance_available`,
`insurance_start_date`, and `insurance_end_date` columns. `account_ref` must be
the same keyed (HMAC-SHA256, `QWRF_PSEUDONYM_KEY`) first-16-hex pseudonym used in the outputs.
References that do not match the canonical 16-character lowercase hexadecimal
format are rejected and reported as `invalid_account_ref` without echoing the
submitted value.
`insurance_data_source` is optional and defaults to `real`. A supplied
independent sidecar takes precedence over insurance columns in the portfolio.
The caller asserts the provenance of a supplied sidecar, so set
`insurance_data_source` in the sidecar to `synthetic` when it is synthetic.
For an already-loaded DataFrame, pass that object to `sidecar_input` instead
of the CSV path.

If the portfolio has `crop_insurance_available` columns and no sidecar is given,
those columns are used. Their provenance must be declared with
`portfolio_insurance_source="real"` or `"synthetic"`; the default is
`"synthetic"` because every portfolio in this repository is synthetic.

To run the synthetic demonstration instead, omit `sidecar_input` and use a
portfolio without a `crop_insurance_available` column. This path is refused
unless you pass `allow_synthetic_sidecar=True`, so invented coverage cannot
reach the risk layer by default. Synthetic records are
labelled `insurance_data_source="synthetic"` and generated deterministically
using `seed`; each record's dates are relative to that account's valid
`reporting_date`. The seed must be an integer from `0` through
`18446744073709551615`. For backward-compatible direct calls to the synthetic
generator, omitted `reporting_dates` use the 2026-10-31 fallback; explicit
dates must match the account count and be valid `YYYY-MM-DD` dates.

R2 uses one account-level result for each portfolio row. Duplicate non-empty portfolio account references are explicitly invalid and receive `duplicate_portfolio_account_ref`; neither real nor synthetic sidecars classify duplicate portfolio rows.

R2 validation also reports:

- `missing_or_invalid_reporting_date` for a missing or invalid account reporting date.
- `missing_account_number` for a portfolio row with a blank account number.
- `missing_sidecar_record` when no sidecar record matches the portfolio account.
- `duplicate_sidecar_account_ref` when a non-empty sidecar account reference occurs more than once.
- `extra_sidecar_account_ref` when a sidecar reference is absent from the portfolio.
- `missing_sidecar_account_ref` for blank independent-sidecar references.
- `invalid_account_ref` for malformed independent-sidecar references; the submitted value is not included in the report.
- `missing_or_invalid_insurance_data` for invalid `Y` dates or missing/invalid date formats.
- `inconsistent_insurance_record` for `N` with one or more insurance dates present.

The validation report retains the `account_ref` and `validation_reason` columns
and contains at most one row for each distinct reference/reason finding.
`reconciliation_status = "pass"` means every portfolio row has exactly one
disposition: classified or invalid. It does **not** mean the independent
sidecar is anomaly-free. Missing, duplicate, extra, blank, and malformed
sidecar references are reported separately. Extra sidecar references are
represented in the report even though they do not belong to a portfolio row.

### Running the test suite

```cmd
python -m pytest risk_layer/tests -v
```

The tests create small DataFrames and temporary CSV files; they do not require private or external data files.

## Validation Results

Run the command above to validate the current implementation. The tests use synthetic data and temporary files and do not require private or external data files.

---

> **Disclaimer**: This module processes a synthetic dataset generated for development purposes. It does not represent validated financial analysis of actual Punjab National Bank (PNB) customer data. All figures, exclusion counts, and reconciliation results apply solely to the synthetic portfolio.

### R5: trained account-level risk score (`trained_risk_score.py`)

- **Score.** `risk_score` = 100 x calibrated P(SMA 2 or NPA) from a sigmoid-calibrated logistic regression. Insurance status, insurance gap and exposure are model features, and each account's per-feature contributions are reported in `contributions`. They are not separately weighted terms, so this differs from the roadmap section 3.1 weighted-sum design, which needs weights agreed with PNB.
- **Priority classes** are relative bands from the training distribution of calibrated probabilities: Low up to the 50th percentile, Medium to the 75th, High to the 90th, Critical above. About 10% of training accounts are Critical by construction. The bands are ranks, not absolute risk levels.
- **Insurance features follow R2 exactly** (`r2_insurance_status`), including `expiring_within_30_days`. Records R2 would reject are `invalid_insurance_record`, and their `insurance_gap` is left missing (with an imputer indicator), never counted as uninsured.
- **Labels are never imputed.** A missing `asset class` or `y_stress` raises an error.
- **Upstream probabilities are not features.** `p` (Issue #72) and `scenario_adjusted_stress` are excluded to avoid stacking leakage. `p` is evaluated only as a comparison baseline. Issue #72 selected its model on the test set, so any upstream `p` inherits that limitation; this pipeline does not tune on test data.
- **Metrics cover the shipped model.** `risk_model_metrics_v1.json` includes `logistic_calibrated_shipped`, the model that produces the scores, alongside the uncalibrated logistic, gradient-boosted, fixed-weight, `p`-only and shuffled-label comparisons. Baseline scaling uses training statistics only.
- **Exposure join.** When `exposure_by_account_v1.csv` is supplied, R1 exposure is joined by verified unique `account_ref` before features are built. Unmatched, missing or duplicate references fail loudly; exposure is never filled with zero.
- **Provenance.** `risk_score_config_v1.json` records the dataset version inferred from the input file names, the input file names and SHA-256 hashes, the score and class definitions, and the model-selection facts.
- **Pseudonyms** use the single keyed implementation in `exposure_aggregation.py`. `QWRF_PSEUDONYM_KEY` must be set; there is no default key.
- **Temporal split.** Training years 2015-2017, test years 2018-2019; other years are rejected.

### Verification script (`verify_risk_layer.ps1`, Windows PowerShell)

Set `QWRF_PSEUDONYM_KEY` (16+ bytes) first; the script stops without it. It generates v5 into a new temporary folder, runs R1 with `geography_master/geography_master_v1.csv`, runs R5, checks the outputs, and deletes only that temporary folder. It does not touch `financial_train_test_data/` or the tracked `synthetic_training_report_v5.csv`.
