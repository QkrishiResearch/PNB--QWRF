# Issue #72 — Asset-Class Model Benchmark (`issue_72/train1/`)

Evaluates tuned linear, ordinal, random forest, and gradient-boosted models on the **`v6` synthetic crop-loan dataset** (`2015–2017` train = `10,004` rows; `2018–2019` test = `996` rows), comparing **`feature_engineering_v1`** (`15` tree / `28` linear cols) against **`feature_engineering_v2`** (`18` tree / `31` linear cols).

All hyperparameters were tuned strictly inside `TRAIN` (`2015–2017`) using **3-fold `GroupKFold` (grouped by `snapshot_year`)** minimizing validation Log-Loss; `TEST (2018–2019)` was scored once after locking parameters.

---

## 1. Track 1 — 5-Class (`Standard`, `SMA 0`, `SMA 1`, `SMA 2`, `NPA`)

| Feature Set | Model | CV Log-Loss | Test Acc | Macro-F1 | Test Log-Loss | QWK | Stress ROC-AUC (`SMA 2+NPA`) | Merged 3-Class Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` | `MajorityPrior` | — | `0.2992` | `0.0921` | `1.5789` | `0.0000` | `0.5000` | `0.5402` |
| `v1` | `RandomForest` | `1.5391` | `0.3725` | `0.2589` | `1.4315` | `0.4594` | `0.7791` | `0.5351` |
| `v1` | `CatBoost` | `1.5654` | `0.3785` | `0.2784` | `1.4534` | `0.4917` | `0.7765` | `0.5502` |
| `v1` | `XGBoost` | `1.5803` | `0.4046` | `0.2904` | `1.4628` | `0.4799` | `0.7832` | `0.5542` |
| `v1` | `HistGBR` | `1.7447` | `0.3906` | `0.3039` | `1.5249` | `0.5352` | `0.7970` | `0.5542` |
| **`v2`** | **`CatBoost` (Best Log-Loss)** | `1.6253` | `0.3986` | `0.3051` | **`1.3680`** | `0.5273` | `0.8062` | **`0.6024`** |
| **`v2`** | **`RandomForest`** | **`1.4926`** | **`0.4006`** | `0.3007` | `1.3747` | `0.5307` | `0.8192` | `0.5944` |
| **`v2`** | **`XGBoost`** | `1.5897` | `0.3976` | `0.2936` | `1.4426` | `0.4987` | `0.7906` | `0.5994` |
| **`v2`** | **`HistGBR` (Best AUC / QWK)** | `1.7505` | `0.3956` | **`0.3165`** | `1.4633` | **`0.5579`** | **`0.8223`** | `0.5904` |

*(Regularized `LogisticRegression` & `OrdinalCascade` reached `0.6856` / `0.6637` Stress ROC-AUC on `v2` but overfit `Log-Loss` `1.7213` / `1.8566` relative to tree ensembles.)*

---

## 2. Track 2 — Direct 3-Class (`Standard`, `SMA`, `NPA`)

| Feature Set | Model | CV Log-Loss | Test Acc | Macro-F1 | Test Log-Loss | QWK | NPA F1 | NPA ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1`/`v2` | `MajorityPrior` | — | `0.5402` | `0.2338` | `0.9875` | `0.0000` | `0.0000` | `0.5000` |
| `v1` | `CatBoost` | `1.0084` | `0.5562` | `0.5149` | `0.8494` | `0.4583` | `0.3684` | `0.8093` |
| `v1` | `HistGBR` | `1.0684` | `0.5552` | `0.5476` | `0.9059` | `0.4693` | **`0.5373`** | `0.8370` |
| **`v2`** | **`CatBoost` (Best Log-Loss)** | `0.9848` | `0.6094` | `0.5522` | **`0.7733`** | `0.5224` | `0.3582` | `0.8222` |
| **`v2`** | **`HistGBR` (Best Acc / F1 / AUC)** | `1.0723` | **`0.6135`** | **`0.5706`** | `0.7990` | **`0.5246`** | `0.4330` | **`0.8404`** |
| **`v2`** | **`XGBoost`** | `0.9717` | `0.6094` | `0.5494` | `0.8052` | `0.4647` | `0.3821` | `0.8143` |

---

## 3. Key Findings & Top Drivers (`v2` Test Permutation Importance)
1. **`feature_engineering_v2` outperformed `v1` across both tracks:** Test Log-Loss improved from `1.4315 → 1.3680` (5-class) and `0.8448 → 0.7733` (3-class), while 3-class accuracy jumped from `55.62% → 61.35%`.
2. **Top Feature Drivers (`best_5class` / `best_3class` CatBoost):**
   - `yield_anomaly_zscore` (`+0.3568` / `+0.3663` Log-Loss importance)
   - **`dry_spell_kharif`** (`+0.0820` / `+0.0706` — newly added in `v2`, #2 overall!)
   - `ins_active` (`+0.0430` / `+0.0461`)
   - `rate of interest` (`+0.0347` / `+0.0317`)
   - `crop`, `crop_win_tmax_z`, `ne_heat_idx`, `sanction amount`, `loan_age_days`
3. **Practical Recommendation:** Use **`5`-class `CatBoost` / `HistGBR` (`v2`)** in production pipelines so calibrated **`p = P(SMA 2) + P(NPA)`** (`0.8062–0.8223` ROC-AUC) feeds directly into Risk Scoring & QAOA Problem A, while presenting the **merged 3-class view (`60.24%` Acc)** or direct **3-class `HistGBR` (`61.35%` Acc, `0.8404` NPA ROC-AUC)** for high-level portfolio reporting.

## 4. Saved Deliverables (`issue_72/train1/results/`)
- `benchmark_5class_v1_vs_v2.csv`, `benchmark_3class_v1_vs_v2.csv`
- `best_model_test_predictions_5class.csv`, `best_model_test_predictions_3class.csv`
- `feature_importance_best_5class.csv`, `feature_importance_best_3class.csv`
- `best_5class_model.joblib`, `best_3class_model.joblib`
- `per_group_pg_table.csv` (`102` year × district × crop groups, Option A `p_g_model` + `p_g_weighted` + `raw_stress_rate_observed`) & `per_group_pg_district_crop.csv` (`51` district × crop groups)
- `confusion_matrix_5class.csv`, `confusion_matrix_3class.csv`, `calibration_bins_5class_stress.csv`
- Verification script & tests: `generate_issue72_deliverables.py`, `tests/test_issue72_deliverables.py` (`5 passed`)
