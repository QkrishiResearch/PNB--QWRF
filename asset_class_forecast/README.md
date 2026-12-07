# Issue #72 — Crop Loan Credit Risk Modeling Deliverable (`issue_72/`)

This directory is the self-contained deliverable for **GitHub Issue #72**: end-to-end synthetic dataset construction (`v6` and `v7`), feature engineering (`v1` baseline vs. `v2` enhanced), and multi-model benchmarking across **5-class** (`STANDARD`, `SMA-0`, `SMA-1`, `SMA-2`, `NPA`) and **3-class** (`STANDARD`, `SMA`, `NPA`) agricultural loan risk formulations.

---

## 1. Directory Structure

```text
issue_72/
├── README.md                          # This master guide
├── FEATURE_ENGINEERING_TRACKING.md    # Side-by-side comparison of FE v1 vs. FE v2
├── v6_dataset/                        # Synthetic v6 dataset generation, verification & 7 CSVs
│   ├── README.md
│   ├── generate_v6.py
│   ├── synthetic_training_config_v6.json
│   ├── verify_v6.py
│   └── results/                       # 7 v6 CSV files (10,004 train / 996 test, 45 cols)
├── v7_dataset/                        # Leak-free v7 dataset generation, verification & 9 CSVs
│   ├── README.md
│   ├── build_v7_anomalies.py
│   ├── generate_v7.py
│   ├── verify_v7.py
│   └── results/                       # 9 v7 CSV files (includes weather & yield anomalies)
├── feature_engineering_v1/            # Baseline FE pipeline (untouched reference)
│   └── ...                            # fe_v6.py, PDF report (15 tree / 28 linear features)
├── feature_engineering_v2/            # Enhanced FE pipeline (+insurance/weather/chickpea fixes)
│   ├── fe_v6_v2.py                    # 18 tree / 31 linear features
│   ├── feature_pipeline_v2.joblib
│   └── tables/
└── train1/                            # Multi-model training, CV, test evaluation & reports
    ├── README.md
    ├── model_utils.py
    ├── train_benchmark.py
    ├── generate_issue72_deliverables.py
    ├── tests/
    │   └── test_issue72_deliverables.py
    └── results/
        ├── ISSUE_72_BENCHMARK_RESULTS_REPORT.md
        ├── benchmark_5class_v1_vs_v2.csv
        ├── benchmark_3class_v1_vs_v2.csv
        ├── best_5class_model.joblib
        ├── best_3class_model.joblib
        ├── best_model_test_predictions_5class.csv
        ├── best_model_test_predictions_3class.csv
        ├── feature_importance_best_5class.csv
        ├── feature_importance_best_3class.csv
        ├── per_group_pg_table.csv
        ├── per_group_pg_district_crop.csv
        ├── confusion_matrix_5class.csv
        ├── confusion_matrix_3class.csv
        └── calibration_bins_5class_stress.csv
```

---

## 2. Dataset Evolution: `v6_dataset/` vs. `v7_dataset/`

| Aspect | `v6_dataset/` | `v7_dataset/` |
| :--- | :--- | :--- |
| **Role** | Original 11,000-loan synthetic benchmark (`10,004` train / `996` test, `45` cols) | Leak-free extension adding explicit anomaly tables (`9` CSVs total) |
| **Validation Protocol** | 5-year `LOYO` caveat across `2015–2019` | Train-only `LOYO` (`2015–2017`) + forward-chaining (`2018–2019`) |
| **Key Additions** | `52`-row Top-4 district crop allocation & `23`-col PNB layouts | `v7_weather_anomalies.csv` (`780` rows) & `v7_yield_anomalies.csv` (`1,235` rows) |
| **Verification** | `verify_v6.py` | `verify_v7.py` |

See [`v6_dataset/README.md`](v6_dataset/README.md) and [`v7_dataset/README.md`](v7_dataset/README.md) for full file inventories, schemas, and data dictionaries.

---

## 3. Feature Engineering: `feature_engineering_v1/` vs. `feature_engineering_v2/`

| Dimension | `feature_engineering_v1/` (Baseline) | `feature_engineering_v2/` (`fe_v6_v2.py`) |
| :--- | :--- | :--- |
| **Tree Features** | `15` features | `18` features |
| **Linear Features** | `28` features | `31` features |
| **Key Additions / Fixes** | Baseline weather/yield/loan encoding | Added `ins_expired`, `ins_pending`, `dry_spell_kharif`; fixed `chickpea` pre-sowing `kharif` rain alignment; `log_sanction` for linear models |
| **Artifacts** | `fe_v6.py`, PDF report | `fe_v6_v2.py`, `tables/`, `feature_pipeline_v2.joblib` |

See [`FEATURE_ENGINEERING_TRACKING.md`](FEATURE_ENGINEERING_TRACKING.md) for the detailed feature-by-feature comparison.

---

## 4. Model Benchmarks (`train1/`)

Full results, model comparisons, and interpretations are documented in [`train1/results/ISSUE_72_BENCHMARK_RESULTS_REPORT.md`](train1/results/ISSUE_72_BENCHMARK_RESULTS_REPORT.md).

### Track 1 — 5-Class Benchmark (`STANDARD`, `SMA-0`, `SMA-1`, `SMA-2`, `NPA`)

| Model (v2 FE) | Test Acc | Macro-F1 | Test LogLoss | Ord. MAE | QWK | Stress AUC | Stress Brier | Merged 3c Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost v2** | 0.3986 | 0.3051 | **1.3680** | 1.0653 | 0.5273 | 0.8062 | 0.1727 | 0.6024 |
| **HistGBR v2** | 0.3956 | **0.3165** | 1.4633 | **1.0090** | **0.5579** | **0.8223** | — | — |
| **RandomForest v2** | **0.4006** | — | 1.3747 | — | — | — | **0.1616** | — |
| **MajorityPrior** | 0.2992 | 0.0921 | 1.5789 | — | — | — | — | — |

### Track 2 — 3-Class Benchmark (`STANDARD`, `SMA`, `NPA`)

| Model (v2 FE) | Test Acc | Macro-F1 | Test LogLoss | QWK | NPA F1 | NPA AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGBR v2** | **0.6135** | **0.5706** | 0.7990 | **0.5246** | **0.4330** | **0.8404** |
| **CatBoost v2** | 0.6094 | 0.5522 | **0.7733** | 0.5224 | — | 0.8222 |
| **MajorityPrior** | 0.5402 | 0.2338 | 0.9875 | — | — | — |

### Top Predictive Features (Permutation Importance)

1. `yield_anomaly_zscore` (`+0.3568` 5-class / `+0.3663` 3-class)
2. `dry_spell_kharif` (`+0.0820` 5-class / `+0.0706` 3-class)
3. `ins_active` (`+0.0430` 5-class / `+0.0461` 3-class)
4. `rate of interest` (`+0.0347` 5-class / `+0.0317` 3-class)
5. `crop` (`+0.0161` 5-class / `+0.0147` 3-class)

---

## 5. Reproducibility Commands

Run from the workspace root (`QWeatherRiskF/`) using `.venv\Scripts\python.exe`:

```powershell
# One-command full pipeline (verify -> FE v2 -> train -> deliverables -> tests):
python asset_class_forecast\run_all.py

# Quick verification (verify datasets -> deliverables -> tests using saved models):
python asset_class_forecast\run_all.py --quick
```
