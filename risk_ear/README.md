# Risk Layer — Exposure at Risk (R3) & District/Branch Summaries (R4)

Implements **Issue #74 (`R3`, `R4`)** in `risk_ear/` using synthetic/public datasets only (descriptive analysis, not an approved bank credit rating).

## 1. Inputs (Read-Only)
- **R1 & R2 (`#73`):** `github_repo/risk_layer/exposure_aggregation.py` (`aggregate_exposure`, `run_insurance_classification`) producing pseudonymised `account_ref` exposure (`balance outstanding`) and 5-class insurance status.
- **M6 (`#72`):** `github_repo/asset_class_forecast/train1/results/best_model_test_predictions_5class.csv` (`p_stress_sma2_npa = P(SMA 2) + P(NPA)`, Option A).
- **M3 (`#51`):** `github_repo/yield_forecast/results/production_forecast_v1.csv` (`XGBoost` point forecast + `scenario_range_low` / `scenario_range_high`).
- **Geography (`#42` / `#6`):** `github_repo/geography_master/geography_master_v1.csv` (`climate_zone` joined **strictly as a grouping column**, never as a risk label).

## 2. Synthetic Assumptions & Uncertainty Caveats (`ear_config_v1.json`)
- **All blending & insurance mitigation parameters are synthetic assumptions** (not calibrated to real PNB LGD or PMFBY claims):
  - `w_stress = 0.70`, `w_shortfall = 0.30`
  - Insurance frictions: `exclusion_rate = 0.15`, `deductible_share = 0.10`, `basis_risk_factor = 0.20`, `payout_delay_penalty = 0.10` (`rho_active = 0.5508`, so `insured_active` `residual_factor = 0.4492 > 0` — **insurance never removes credit risk**).
- **Uncertainty caveat:** Issue `#50` default 80% intervals undercover overall (`73–76%` empirical coverage); `#51` scenario bounds are exploratory.
- **No silent imputation:** Missing upstream forecasts remain `NaN`.

## 3. Outputs (`risk_ear/results/`)
- `exposure_at_risk_v1.csv` — Account-level (`account_ref`) R3 EaR (`credit_ear`, `gross_ear_{low,point,high}`, `insurance_residual_factor`, `net_credit_ear`, `net_ear_{low,point,high}`).
- `district_risk_summary_v1.csv` — R4 descriptive district summary (grouped with `climate_zone`).
- `branch_risk_summary_v1.csv` — R4 descriptive branch summary.
- `ear_reconciliation_v1.csv` — Reconciles R3 and R4 totals 100% against `#73` R1 portfolio control totals.

## 4. Exact Run & Test Commands
```powershell
$env:QWRF_PSEUDONYM_KEY="your-16-byte-or-longer-secret"
.venv\Scripts\python.exe risk_ear\run_risk_ear.py
.venv\Scripts\python.exe -m pytest risk_ear\tests\test_risk_ear.py -v
```
