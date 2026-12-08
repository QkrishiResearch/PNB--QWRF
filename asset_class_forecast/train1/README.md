# Issue #72 — Asset-Class Model Benchmark (`issue_72/train1/`)

Evaluates tuned linear, ordinal, random forest, and gradient-boosted models on the **`v6` synthetic crop-loan dataset** (`2015–2017` train = `10,004` rows; `2018–2019` test = `996` rows), comparing **`feature_engineering_v1`** (`15` tree / `28` linear cols) against **`feature_engineering_v2`** (`18` tree / `31` linear cols).

All hyperparameters were tuned strictly inside `TRAIN` (`2015–2017`) using **3-fold `GroupKFold` (grouped by `snapshot_year`)** minimizing validation Log-Loss; `TEST (2018–2019)` was scored once after locking parameters.

---

## 1. Track 1 — 5-Class (`Standard`, `SMA 0`, `SMA 1`, `SMA 2`, `NPA`)

| Feature Set | Model | CV Log-Loss | Test Acc | Macro-F1 | Test Log-Loss | QWK | Stress ROC-AUC (`SMA 2+NPA`) | Merged 3-Class Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` | `MajorityPrior` | — | `0.2992` | `0.0921` | `1.5789` | `0.0000` | `0.5000` | `0.5402` |
| `v1` | `RandomForest` | `1.5953` | `0.3635` | `0.2224` | `1.4546` | `0.3828` | `0.7327` | `0.5633` |
| `v1` | `CatBoost` | `1.6162` | `0.3936` | `0.2918` | `1.4450` | `0.5075` | `0.7761` | `0.5622` |
| `v1` | `XGBoost` | `1.6085` | `0.4006` | `0.2872` | `1.4587` | `0.4850` | `0.7945` | `0.5783` |
| `v1` | `HistGBR` | `1.8082` | `0.3916` | `0.3098` | `1.5209` | `0.5196` | `0.8090` | `0.5502` |
| **`v2`** | **`CatBoost` (Best Overall)** | `1.6587` | **`0.4217`** | **`0.3240`** | **`1.2959`** | `0.5624` | **`0.8340`** | **`0.6556`** |
| **`v2`** | **`RandomForest`** | **`1.5418`** | `0.4096` | `0.2933` | `1.3592` | `0.5438` | `0.8296` | `0.6295` |
| **`v2`** | **`XGBoost`** | `1.6370` | `0.4046` | `0.2981` | `1.4363` | `0.5400` | `0.7962` | `0.5934` |
| **`v2`** | **`HistGBR` (Best QWK / MAE)** | `1.8226` | `0.4036` | `0.3182` | `1.4300` | **`0.5730`** | `0.8271` | `0.6094` |

*(Regularized `LogisticRegression` & `OrdinalCascade` reached `0.6798` / `0.6621` Stress ROC-AUC on `v2` but overfit `Log-Loss` `1.7417` / `2.0432` relative to tree ensembles.)*

---

## 2. Track 2 — Direct 3-Class (`Standard`, `SMA`, `NPA`)

| Feature Set | Model | CV Log-Loss | Test Acc | Macro-F1 | Test Log-Loss | QWK | NPA F1 | NPA ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1`/`v2` | `MajorityPrior` | — | `0.5402` | `0.2338` | `0.9875` | `0.0000` | `0.0000` | `0.5000` |
| `v1` | `CatBoost` | `1.0263` | `0.5934` | `0.5628` | `0.8253` | `0.5124` | `0.4498` | `0.8297` |
| `v1` | `HistGBR` | `1.1425` | `0.5653` | `0.5319` | `0.8748` | `0.4251` | **`0.5034`** | `0.8576` |
| **`v2`** | **`CatBoost` (Best Log-Loss)** | `1.0411` | `0.6486` | `0.5966` | **`0.7419`** | `0.5590` | `0.4199` | `0.8361` |
| **`v2`** | **`HistGBR` (Best Acc / F1 / QWK)** | `1.1132` | **`0.6606`** | **`0.6250`** | `0.7911` | **`0.5769`** | `0.5033` | `0.8609` |
| **`v2`** | **`RandomForest`** | **`0.9299`** | `0.6245` | `0.5043` | `0.7848` | `0.4111` | `0.2234` | **`0.8645`** |
| **`v2`** | **`XGBoost`** | `1.0140` | `0.6325` | `0.5825` | `0.7974` | `0.5114` | `0.4574` | `0.8582` |

---

## 3. Key Findings & Top Drivers (`v2` Test Permutation Importance)
1. **`feature_engineering_v2` outperformed `v1` across both tracks:** Test Log-Loss improved from `1.4450 → 1.2959` (5-class) and `0.8253 → 0.7419` (3-class), while 3-class accuracy jumped from `59.34% → 66.06%`.
2. **Top Feature Drivers (`best_5class` / `best_3class` CatBoost):**
   - `yield_anomaly_zscore` (`+0.4074` / `+0.3643` Log-Loss importance)
   - **`dry_spell_kharif`** (`+0.1154` / `+0.1024` — newly added in `v2`, #2 overall)
   - `crop` (`+0.0686` / `+0.0340`)
   - `ins_active` (`+0.0418` / `+0.0358`)
   - `rate of interest` (`+0.0374` / `+0.0277`)
3. **Practical Recommendation:** Use **`5`-class `CatBoost` (`v2`)** in production pipelines so calibrated **`p = P(SMA 2) + P(NPA)`** (`0.8340` ROC-AUC, `0.1543` Brier) feeds directly into Risk Scoring & QAOA Problem A, while presenting the **merged 3-class view (`65.56%` Acc)** or direct **3-class `HistGBR` (`66.06%` Acc, `0.8609` NPA ROC-AUC)** for high-level portfolio reporting.

## 4. Saved Deliverables (`train1/results/`)
- `benchmark_5class_v1_vs_v2.csv`, `benchmark_3class_v1_vs_v2.csv`
- `best_model_test_predictions_5class.csv`, `best_model_test_predictions_3class.csv`
- `feature_importance_best_5class.csv`, `feature_importance_best_3class.csv`
- `best_5class_model.joblib`, `best_3class_model.joblib`
- `per_group_pg_table.csv` (`98` year × district × crop groups, Option A `p_g_model` + `p_g_weighted` + `raw_stress_rate_observed`) & `per_group_pg_district_crop.csv` (`49` district × crop groups)
- `confusion_matrix_5class.csv`, `confusion_matrix_3class.csv`, `calibration_bins_5class_stress.csv`
- Verification script & tests: `generate_issue72_deliverables.py`, `tests/test_issue72_deliverables.py` (`6 passed`)
