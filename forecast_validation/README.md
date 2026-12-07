# Shared Time-Aware Validation Harness (Issue #52)

**Module:** `forecast_validation/`  
**Depends On:** Issue #7 (`ml_ready_dataset/ml_ready_dataset_v1.csv`)  
**Audits Forecasters:**
- **Issue #49 (`area_forecast/area_forecast_v1.csv`):** Pre-sowing sown area forecast (`1000_ha`)
- **Issue #50 (`yield_forecast/results/predictions_forward_chaining_v1.csv`):** Retrospective yield anomaly (`kg_per_ha_anomaly`)
- **Issue #51 (`yield_forecast/results/production_forecast_v1.csv`):** Integrated production & scenario envelopes (`1000_tons`)

---

## 1. Architecture & Components

| File | Purpose |
|---|---|
| `splitter.py` | Shared forward-chaining splitter (`expanding`, `fixed_origin`, `explicit`) + `LeakageError` enforcement; directly imported by `#49` (`area_forecast/build_area_forecast.py`), `#50` (`yield_forecast/folds.py`), and `#51` (`yield_forecast/issue_51_production_forecast.py`) |
| `leakage_checks.py` | Real end-to-end perturbation audits calling `#49` (`run_area_forecast`), `#50` (`run_training_pipeline`), and `#51` (`compute_production_forecast`) directly under `2018`-target + `2019` corruption, auditing actual selected features & horizons, zero silent imputation, and dynamically recording pass/fail counts without hardcoding |
| `metrics.py` | Standardized MAE, RMSE, Skill vs Climatology (%), interval integrity checks (`low <= pred <= high`), and empirical interval coverage |
| `sample_flags.py` | Standardized per-crop sample coverage, zero-inflation, minor-acreage, and low-sample flags derived from Issue #7 |
| `validate_forecasters.py` | One-command CLI generating consolidated validation CSVs & Markdown report (exits non-zero if any audit check fails) |
| `tests/test_forecast_validation.py` | Automated test suite (11 tests covering splitter wiring, dynamic pass/fail recording, deliberate leakage detection, real pipeline audits, and `tmp_path` reproducibility) |

---

## 2. Reproduction & Test Commands

Run from repository root:

```powershell
# Generate the full consolidated validation report in one command:
python forecast_validation/validate_forecasters.py

# Run Issue #52 unit & deliberate-leakage detection tests:
python -m pytest forecast_validation/tests -v

# Run full repository test suite:
python run_tests.py
```

---

## 3. Outputs (`forecast_validation/results/`)

* `validation_summary_v1.csv` — Unified MAE, RMSE, Skill vs Climatology, and PI/scenario coverage across all 3 forecasters
* `crop_sample_flags_v1.csv` — Per-crop sample counts, zero counts, fold test sizes, and suitability tags (`11` crops)
* `leakage_audit_report_v1.csv` — Pass/fail summary of split audits, weather horizons, and perturbation invariance tests
* `validation_report_v1.md` — Consolidated human-readable validation report

---

## 4. Scientific & Governance Constraints

* **Zero silent imputation:** Missing values stay `NaN` (`missing` is never converted to `0`).
* **Association is not causation:** Correlational relationships between weather metrics and crop outcomes do not prove causality or validate operational early warning where metrics do not decisively beat baselines.
* **No real PNB data in Git:** All validation runs on public ICRISAT/IMD/ERA5 datasets integrated in Issue #7.
