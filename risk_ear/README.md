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

The #72 prediction file has no account key; it is written in the row order of the v7 test portfolio. `inputs_loader.attach_m6_predictions` links it by position and accepts the link **only** if all of these hold, otherwise it raises:

- same row count;
- every account number present and unique;
- the full `y_true` sequence identical, row for row, to the portfolio's `asset class`;
- all five class probabilities present and summing to 1, and `p_stress_sma2_npa = P(SMA 2) + P(NPA)`.

Account numbers are then replaced by the keyed pseudonym `account_ref` (HMAC-SHA256 from #73), and every raw identifier column is dropped before any calculation. A key-based join would be stronger; it needs #72 to write `account_ref` into its prediction file.

## 2. Method

For each account that R1 does not exclude:

- **Shortfall share** for the account's district, crop and year, clipped to [0, 1]:
  `shortfall = max(0, (baseline − forecast) / baseline)`
  - `baseline = predicted_area_1000_ha × baseline_mean_kg_per_ha / 1000` (normal yield on the **forecast** area). The realised target-year area `area_1000_ha` is deliberately not used, because it is outcome data.
  - Computed three times: against the point forecast, the scenario-range high bound (`shortfall_low_risk`) and the scenario-range low bound (`shortfall_high_risk`). #51 low bounds can be negative production, which is why the share is clipped at 1.
- **Credit EaR**: `credit_ear = balance × p`.
- **Gross EaR** (low, point, high): `balance × min(1, 0.7·p + 0.3·shortfall)`.
- **Net EaR**: gross EaR × the insurance residual factor for the account's R2 status.

**How to read the gross and net figures.** The 0.7/0.3 blend is a weighted index of a probability and a production-shortfall share. It is **not** a probability and **not** an expected loss. When the forecast shows no shortfall (true for 956 of 996 accounts at the point forecast), the blend gives `0.7·p`, so gross EaR comes out **below** credit EaR (₹15.2 crore vs ₹21.7 crore). The blend weights need agreement with PNB before these figures are used for decisions.

**Insurance residual factor.** Insurance never removes credit risk. `rho_active = (1 − 0.15)(1 − 0.10)(1 − 0.20)(1 − 0.10) = 0.5508`, so an `insured_active` account keeps a residual factor of 0.4492. `expiring_within_30_days` keeps 0.7246. `pending`, `expired` and `uninsured` keep 1.0. **Assumption:** cover is applied to the whole balance, because the data has no insured amount. Insurance adequacy cannot be assessed.

All weights and frictions are in `ear_config_v1.json` and are tagged `synthetic_assumption`. They are not calibrated to PNB LGD or PMFBY claims data.

**Missing values** are not imputed: an account without a usable M3 forecast keeps `NaN` shortfall and EaR. Every v7 test account currently matches an M3 forecast (996 of 996).

**Uncertainty:** #50's 80% intervals under-cover (73–76% empirical coverage), and #51's scenario ranges are exploratory.

## 3. Outputs (`risk_ear/results/`)

| File | Grain | Content |
|---|---|---|
| `exposure_at_risk_v1.csv` | account (`account_ref`) | balance, insurance status, `p_stress_m6`, shortfall shares, credit/gross/net EaR |
| `district_risk_summary_v1.csv` | district (with `climate_zone` as a label) | counts by insurance status, mean p, EaR totals |
| `branch_risk_summary_v1.csv` | branch | same as district |
| `ear_reconciliation_v1.csv` | check | 7 checks: R1 vs R3 vs R4 exposure, account counts and net EaR |

Current totals (996 accounts, 13 districts, 185 branches; all 7 reconciliation checks pass):

| Measure | ₹ |
|---|---|
| Balance outstanding (= R1 total) | 614,273,812 |
| Credit EaR (`balance × p`) | 217,279,573 |
| Net credit EaR | 161,674,845 |
| Net EaR low / point / high | 113,172,392 / 113,211,276 / 155,665,138 |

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

The tests set their own test-only key. They re-run the whole pipeline in a temporary folder and compare it with the committed results (all columns except `account_ref`). They also cover the M6 link checks, the forecast-area baseline, the shortfall clipping, the reconciliation and the absence of raw identifiers.

R1/R2 intermediate files are written to `risk_ear/staging_r1_r2/`, which is git-ignored.

## 5. Limitations

- Synthetic portfolio and synthetic asset-class labels: M6 recovers the generator's rule, so `p` is not evidence of real-world skill.
- The blend weights, insurance frictions and status scales are assumptions.
- M3 forecasts are district × crop. Every account with the same district, crop and year gets the same shortfall.
- Association, not causation: a production shortfall does not establish that a given loan will default.
- The C1–C4 scenario engine (#76) is not yet used. Scenario-adjusted EaR comes later.
