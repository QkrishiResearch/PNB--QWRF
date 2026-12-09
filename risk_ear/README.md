# Risk Layer: Exposure at Risk (R3) and District/Branch Summaries (R4)

Implements **Issue #74 (R3, R4)** in `risk_ear/`. Everything here runs on **synthetic** data. The numbers describe a development portfolio. They are not PNB results, not an approved credit rating and not an expected-loss estimate.

## 1. Inputs (read-only; paths are relative to the repository root)

| Input | Path | Used for |
|---|---|---|
| Portfolio (#72, v7 test set) | `asset_class_forecast/v7_dataset/results/synthetic_training_v7_test.csv` | Accounts, balance outstanding, crop, district, branch |
| R1 and R2 (#73) | `risk_layer/exposure_aggregation.py` | R1 exposure control totals and exclusions; R2 insurance status per `account_ref` |
| M6 (#72) | `asset_class_forecast/train1/results/best_model_test_predictions_5class.csv` | `p = P(SMA 2) + P(NPA)` per account |
| M3 (#51) | `yield_forecast/results/production_forecast_v1.csv` (`XGBoost` rows) | Production forecast and scenario range per district, crop and year |
| Geography (#42/#6) | `geography_master/geography_master_v1.csv` | `climate_zone`, used **only** as a grouping column, never as a risk label |

v7 is the leak-free dataset that #72's merged models were trained and scored on. The v6 portfolio is not used: its labels match the current M6 predictions on only 85.9% of rows.

### How M6 predictions are linked to accounts

`inputs_loader.attach_m6_predictions` **joins on a key, not row order**. #72's `train_benchmark.py` writes five non-identifying loan attributes next to every test prediction: `snapshot_year`, `branch ID`, `sanction amount`, `rate of interest` and `loan_age_days`. Together they are unique in the v7 test set. Before writing them, #72 checks that its feature matrix is in test-set row order.

The join is accepted **only** if all of these hold, otherwise it raises:

- the link columns are present (a prediction file without them is refused);
- the key is unique and complete on both sides, and the join is one-to-one with no unmatched rows;
- each joined `y_true` equals the portfolio's `asset class`;
- all five class probabilities are present and sum to 1, and `p_stress_sma2_npa = P(SMA 2) + P(NPA)`.

Reordering the prediction file, even within one class, does not change any account's probability; a test checks this. Account numbers are then replaced by the keyed pseudonym `account_ref` (HMAC-SHA256 from #73), and every raw identifier column is dropped before any calculation.

## 2. Method

For each account that R1 does not exclude:

- **Shortfall share** for the account's district, crop and year, clipped to [0, 1]:
  `shortfall = max(0, (baseline − forecast) / baseline)`
  - `baseline = predicted_area_1000_ha × baseline_mean_kg_per_ha / 1000` (normal yield on the **forecast** area). The realised target-year area `area_1000_ha` is deliberately not used, because it is outcome data.
  - Computed three times: against the point forecast, the scenario-range high bound (`shortfall_low_risk`) and the scenario-range low bound (`shortfall_high_risk`). #51 low bounds can be negative production, which is why the share is clipped at 1.
- **Credit EaR**: `credit_ear = balance × p`.
- **Gross EaR** (low, point, high): `balance × min(1, p + k·shortfall)`, with `k = 0.30` (`shortfall_uplift.k_shortfall`). The production shortfall is **added on top of** the stress probability.
- **Net EaR**: gross EaR × the insurance residual factor for the account's R2 status.

**How to read the gross and net figures.** `p + k·shortfall` is a stress probability raised by a forecast production shortfall. It is a forecast-adjusted exposure index (the point forecast and the M3 range, not the C1–C4 scenarios), **not** a calibrated probability and **not** an expected loss.
- Because the shortfall only adds, gross EaR is never below credit EaR (`balance × p`). When the forecast shows no shortfall, the two are equal. Since #92 (zero-anchored yield forecast), 506 accounts have a point shortfall, of at most 14.5% of production: all 498 accounts from 2018 and 8 from 2019.
- `k = 0.30` means a 100% production loss would add 30 percentage points to the stress rate. It is a synthetic assumption that needs PNB agreement.
- **Possible double counting:** M6 already uses the realised `yield_anomaly_zscore` as a feature, so part of the weather effect may be in `p` already.
- This replaces an earlier `0.7·p + 0.3·shortfall` blend. That blend pulled EaR *below* `balance × p` whenever there was no shortfall.

**Insurance residual factor.** Insurance never removes credit risk. `rho_active = (1 − 0.15)(1 − 0.10)(1 − 0.20)(1 − 0.10) = 0.5508`, so an `insured_active` account keeps a residual factor of 0.4492. `expiring_within_30_days` keeps 0.7246. `pending`, `expired` and `uninsured` keep 1.0. **Assumption:** cover is applied to the whole balance, because the data has no insured amount. Insurance adequacy cannot be assessed.

All weights and frictions are in `ear_config_v1.json` and are tagged `synthetic_assumption`. They are not calibrated to PNB LGD or PMFBY claims data.

**Missing values** are not imputed. An account without a usable M3 forecast keeps `NaN` shortfall and EaR. An account with a point forecast but no scenario range keeps `NaN` low/high EaR (`m3_scenario_range_available = False`); the run does not abort. In R4, a district or branch EaR total is `NaN` if any of its accounts lacks a value, so it is never under-stated by treating missing as zero. `ear_covered_account_count` and `ear_covered_balance` show the coverage. Every v7 test account currently matches an M3 forecast (996 of 996).

**Fail-closed inputs.** The run stops with a specific error when:
- M3 has two different rows for the same district, crop and year;
- the geography master gives a district two climate zones;
- an account's district is missing from the geography master;
- `insurance_30day_window_days` is not 30. R2 labels the status `expiring_within_30_days`, and the status scales are keyed on that label.

**Uncertainty:** #50's 80% intervals under-cover (73–76% empirical coverage), and #51's scenario ranges are exploratory.

## 3. Outputs (`risk_ear/results/`)

| File | Grain | Content |
|---|---|---|
| `exposure_at_risk_v1.csv` | account (`account_ref`) | balance, insurance status, `p_stress_m6`, shortfall shares, credit/gross/net EaR |
| `district_risk_summary_v1.csv` | district (with `climate_zone` as a label) | counts by insurance status, mean p, EaR totals |
| `branch_risk_summary_v1.csv` | branch | same as district |
| `ear_reconciliation_v1.csv` | check | 9 checks: R1 vs R3 vs R4 exposure in total **and district by district**, account counts, EaR coverage and net EaR |

Current totals (996 accounts, 13 districts, 185 branches; all 9 reconciliation checks pass):

| Measure | ₹ |
|---|---|
| Balance outstanding (= R1 total) | 614,273,812 |
| Credit EaR (`balance × p`) | 191,604,312 |
| Net credit EaR | 146,839,252 |
| Gross EaR low / point / high | 191,604,312 / 194,290,595 / 251,658,502 |
| Net EaR low / point / high | 146,839,252 / 148,859,662 / 190,390,389 |

These figures use the M6 predictions retrained after the #94 yield-anomaly fix (mean `p` 0.293, previously 0.351), and the zero-anchored M3 forecast from #92.

`account_ref` values depend on the pseudonym key in use, so they differ between machines with different keys. All other values are deterministic.

## 4. Run and test

macOS / Linux:

```bash
export QWRF_PSEUDONYM_KEY='<secret of at least 16 bytes; never commit it>'
python3 risk_ear/run_risk_ear.py
python3 -m pytest risk_ear -q
```

Windows PowerShell:

```powershell
$env:QWRF_PSEUDONYM_KEY = "<secret of at least 16 bytes; never commit it>"
.venv\Scripts\python.exe risk_ear\run_risk_ear.py
.venv\Scripts\python.exe -m pytest risk_ear -q
```

The tests set their own test-only key. They re-run the whole pipeline in a temporary folder and compare it with the committed results (all columns except `account_ref`). They also cover the key join and its rejection cases, the fail-closed inputs, missing forecasts staying `NaN` in R4, the district-level reconciliation, the forecast-area baseline, the shortfall clipping, the reconciliation and the absence of raw identifiers.

R1/R2 intermediate files are written to `risk_ear/staging_r1_r2/`, which is git-ignored.

## 5. Limitations

- Synthetic portfolio and synthetic asset-class labels: M6 recovers the generator's rule, so `p` is not evidence of real-world skill.
- The shortfall uplift `k`, insurance frictions and status scales are assumptions.
- M3 forecasts are district × crop. Every account with the same district, crop and year gets the same shortfall.
- Association, not causation: a production shortfall does not establish that a given loan will default.
- The C1–C4 scenario engine (#76) is not yet used. Scenario-adjusted EaR comes later.
