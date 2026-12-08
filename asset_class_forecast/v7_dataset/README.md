# `v7` Zero-Test-Leakage Crop-Loan Dataset (`issue_72/v7_dataset/`)

> **Notice:** `SYNTHETIC — not PNB data.` Seed `2026`. Identical in portfolio structure, Top-4 crop shares (`2015–2017`), and crop-weather sensitivity rules to `v6`, while eliminating all `2018–2019` test-year leakage from training anomaly baselines.

---

## 1. Why `v7` Exists (`v6` vs. `v7` Upgrade)
In `v5` and `v6`, weather and yield anomaly z-scores used `5`-year **LOYO** (`weather_anomalies_v1.csv`), so `2018–2019` observations entered the normal mean/SD of `2015–2017` training rows.  
`v7` keeps `100%` of `2015–2017` training rows populated (avoiding pure forward-chaining's `2015–2016` `NaN` dropout) while strictly enforcing **zero test-year leakage**:
- **Train (`2015, 2016, 2017`):** `LOYO` strictly within `{2015, 2016, 2017}` (`2015 ← {2016, 2017}`, `2016 ← {2015, 2017}`, `2017 ← {2015, 2016}`).
- **Test (`2018, 2019`):** Strictly prior-year expanding normals (`2018 ← {2015, 2016, 2017}`, `2019 ← {2015, 2016, 2017, 2018}`).
- **Zero Silent Imputation:** Rare `2`-year ties with zero training SD remain `NaN` (`12` `yield_anomaly_zscore` rows in `2015–2017` marked `zero_baseline_std`).

---

## 2. Files in This Folder

### Scripts
| File | Role |
|---|---|
| `build_v7_anomalies.py` | Recomputes train-only `LOYO` + prior-year test weather (`780` rows) & yield (`1,235` rows) z-scores from `crop_long_v1.csv` |
| `generate_v7.py` | Generates `v7` synthetic crop-loan dataset (`signal_variance_share = 0.9784`, `noise_sd = 0.25`) |
| `verify_v7.py` | Runs structural checks, **`2018–2019` mutation-invariance test**, and `HistGradientBoostingClassifier` controls |

### Deliverables (`results/`)
| File | Rows × Cols | Description |
|---|---:|---|
| `synthetic_training_v7_train.csv` | `10,004 × 45` | Full modelling training matrix (`2015–2017`, zero test leakage) |
| `synthetic_training_v7_test.csv` | `996 × 45` | Full modelling test matrix (`2018–2019`, prior-year normals) |
| `Financial_data_PNB_SYNTHETIC_v7_train.csv` | `10,004 × 23` | Official 23-column PNB layout (`20` loan + `3` insurance fields) — train split |
| `Financial_data_PNB_SYNTHETIC_v7_test.csv` | `996 × 23` | Official 23-column PNB layout — test split |
| `synthetic_training_v7_data_dictionary.csv` | `45` fields | Column roles explicitly documenting train-only `LOYO` + forward-chaining test |
| `district_top4_crop_allocation_v7.csv` | `52` rows | District-wise Top-4 crop shares (`2015–2017` reference) |
| `synthetic_training_report_v7.csv` | `26` rows | Run metadata, SHA-256 checksums, crop counts, and class breakdown |
| `v7_weather_anomalies.csv` | `780` rows | Audit-ready district × year × `12` weather anomaly lookup with `training_years` provenance |
| `v7_yield_anomalies.csv` | `1,235` rows | Audit-ready district × year × `19` crop yield anomaly lookup with `training_years` provenance |

---

## 3. Verified Results (`verify_v7.py`) & Reproduction
- **Mutation Test (`PASS`):** Corrupting all `2018–2019` raw weather and yield values in memory left `2015–2017` `v7` z-scores bit-for-bit identical.
- **Baseline `HistGradientBoostingClassifier` (`Train 2015–17` → `Test 2018–19`):**
  - Raw `27` features: `Acc = 0.3504`, `Macro-F1 = 0.3220`
  - `+ derived expired/pending flags` (`29` features): `Acc = 0.3554`, `Macro-F1 = 0.3329` (vs. `Majority Acc = 0.2992`, `Shuffled Macro-F1 = 0.0923`)

```powershell
.venv\Scripts\python.exe issue_72\v7_dataset\generate_v7.py
.venv\Scripts\python.exe issue_72\v7_dataset\verify_v7.py
```
