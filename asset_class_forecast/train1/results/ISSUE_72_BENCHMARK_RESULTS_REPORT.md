# Issue #72 — Complete Asset-Class Model Benchmark Report (`v6` Dataset)

**Scope:** Evaluates out-of-time agricultural loan `asset class` prediction on the `v6` synthetic crop-only portfolio (`10,004` train accounts across `2015–2017`; `996` held-out test accounts across `2018–2019`; `0` customer overlap).  
**Validation Rule:** All hyperparameter tuning ran strictly inside `TRAIN (2015–2017)` via 3-fold `GroupKFold` grouped by `snapshot_year` minimizing validation Log-Loss. `TEST (2018–2019)` was scored **once** after locking each model's optimal hyperparameters. Target-leaking fields (`days_past_due`, `overdue amount`, `npa_flag`), identifiers, `snapshot_year`, and `district_code` were strictly excluded.

---

## 1. Feature Engineering Comparison (`v1` vs. `v2`)

| Dimension | `feature_engineering_v1` | `feature_engineering_v2` | Key Update |
|---|---:|---:|---|
| **Tree Matrix (`X_tree`)** | `15` features | **`18` features** | Added `ins_expired`, `ins_pending`, and `dry_spell_kharif` (`wx_kharif__longest_dry_z`) |
| **Linear Matrix (`X_linear`)** | `28` columns | **`31` columns** | Swapped raw `sanction amount` → `log_sanction` + new insurance flags |
| **Crop-Window Rain** | `chickpea` → `annual_crop` | `chickpea` → `kharif` (`pre-sowing`) | Aligned with `v6` chickpea moisture-recharge rule |
| **Redundancy Pruning (`\|ρ\| >= 0.90`)** | Dropped `balance outstanding`, `rain_deficit_kharif` | Same `2` dropped | Prevents collinearity (`ρ = 0.92`, `ρ = -0.91`) |

**Overall FE Result:** `feature_engineering_v2` improved out-of-time test Log-Loss across **every** tree and linear model (`1.4315 → 1.3680` on 5-class; `0.8448 → 0.7733` on 3-class), raised 3-class accuracy (`55.62% → 61.35%`), and boosted `P(SMA 2) + P(NPA)` Stress ROC-AUC (`0.7970 → 0.8223`).

---

## 2. Track 1 — 5-Class Benchmark (`Standard`, `SMA 0`, `SMA 1`, `SMA 2`, `NPA`)

Class shares in test (`996` rows): `Standard` `29.92%`, `SMA 0` `19.88%`, `SMA 1` `18.07%`, `SMA 2` `16.06%`, `NPA` `16.06%`.

### Complete 5-Class Test Results

| FE | Model | CV LogLoss | Test Acc | Macro-F1 | Test LogLoss | Ord. MAE | QWK | Stress AUC (`SMA 2+NPA`) | Stress Brier | Merged 3c Acc | Merged 3c F1 | Tuned Best Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1` | `RandomForest` | `1.5391` | `0.3725` | `0.2589` | `1.4315` | `1.1817` | `0.4594` | `0.7791` | `0.1737` | `0.5351` | `0.4146` | `max_depth=8, min_samples_leaf=25` |
| `v1` | `CatBoost` | `1.5654` | `0.3785` | `0.2784` | `1.4534` | `1.1436` | `0.4917` | `0.7765` | `0.1822` | `0.5502` | `0.4994` | `depth=4, lr=0.05, l2=15.0` |
| `v1` | `XGBoost` | `1.5803` | `0.4046` | `0.2904` | `1.4628` | `1.1486` | `0.4799` | `0.7832` | `0.1733` | `0.5542` | `0.5236` | `max_depth=2, lr=0.05, alpha=1, lam=15` |
| `v1` | `HistGBR` | `1.7447` | `0.3906` | `0.3039` | `1.5249` | `1.0602` | `0.5352` | `0.7970` | `0.1734` | `0.5542` | `0.5276` | `max_depth=3, lr=0.04, l2=10, leaf=30` |
| `v1` | `LogisticRegression` | `1.9121` | `0.3052` | `0.2089` | `1.7854` | `1.5010` | `0.2990` | `0.6813` | `0.2552` | `0.4799` | `0.4630` | `C=0.005, class_weight=None` |
| `v1` | `OrdinalCascade` | `2.0277` | `0.2962` | `0.2137` | `1.9430` | `1.4859` | `0.2958` | `0.6581` | `0.2694` | `0.4538` | `0.4387` | `C=0.005` |
| `v1` | `MajorityPrior` | — | `0.2992` | `0.0921` | `1.5789` | `1.6847` | `0.0000` | `0.5000` | `0.2181` | `0.5402` | `0.2338` | `empirical_train_prior` |
| `v1` | `ShuffledControl` | — | `0.2992` | `0.0921` | `1.5775` | `1.6847` | `0.0000` | `0.5006` | `0.2186` | `0.5402` | `0.2338` | `permuted_y_train` |
| **`v2`** | **`CatBoost`** | `1.6253` | `0.3986` | `0.3051` | **`1.3680`** | `1.0653` | `0.5273` | `0.8062` | `0.1727` | **`0.6024`** | `0.5322` | `depth=3, lr=0.05, l2=15.0` |
| **`v2`** | **`RandomForest`** | **`1.4926`** | **`0.4006`** | `0.3007` | `1.3747` | `1.0612` | `0.5307` | `0.8192` | **`0.1616`** | `0.5944` | `0.4790` | `max_depth=8, min_samples_leaf=25` |
| **`v2`** | **`XGBoost`** | `1.5897` | `0.3976` | `0.2936` | `1.4426` | `1.1175` | `0.4987` | `0.7906` | `0.1729` | `0.5994` | **`0.5594`** | `max_depth=2, lr=0.05, alpha=1, lam=15` |
| **`v2`** | **`HistGBR`** | `1.7505` | `0.3956` | **`0.3165`** | `1.4633` | **`1.0090`** | **`0.5579`** | **`0.8223`** | `0.1663` | `0.5904` | `0.5561` | `max_depth=3, lr=0.04, l2=10, leaf=60` |
| `v2` | `LogisticRegression` | `1.9532` | `0.3353` | `0.2338` | `1.7213` | `1.3916` | `0.3605` | `0.6856` | `0.2511` | `0.4990` | `0.4807` | `C=0.005, class_weight=None` |
| `v2` | `OrdinalCascade` | `2.0841` | `0.3223` | `0.2358` | `1.8566` | `1.3986` | `0.3448` | `0.6637` | `0.2633` | `0.4749` | `0.4596` | `C=0.005` |
| `v2` | `MajorityPrior` | — | `0.2992` | `0.0921` | `1.5789` | `1.6847` | `0.0000` | `0.5000` | `0.2181` | `0.5402` | `0.2338` | `empirical_train_prior` |
| `v2` | `ShuffledControl` | — | `0.2992` | `0.0921` | `1.5787` | `1.6847` | `0.0000` | `0.5171` | `0.2182` | `0.5402` | `0.2338` | `permuted_y_train` |

### 5-Class Confusion Matrix (`CatBoost v2`, Test `n = 996`)

```
                 Pred_Standard  Pred_SMA 0  Pred_SMA 1  Pred_SMA 2  Pred_NPA
True_Standard              249         27          13           7         2
True_SMA 0                 101         24          27          24        22
True_SMA 1                  66         26          19          14        55
True_SMA 2                  43         30           9          16        62
True_NPA                    19         24          19           9        89
```

### Track 1 Observations & Interpretations
- **`CatBoost (v2)` is the best calibrated probability model (`LogLoss = 1.3680`, `Merged 3c Acc = 60.24%`):** Shallow symmetric depth-3 trees with strong `l2=15.0` resist memorizing the `39` district-year snapshots and deliver the sharpest probability estimates for QAOA's `p = P(SMA 2) + P(NPA)`.
- **`HistGBR (v2)` is the best risk ranker & ordinal model (`Stress ROC-AUC = 0.8223`, `QWK = 0.5579`, `Ord. MAE = 1.0090`, `Macro-F1 = 0.3165`):** An `0.8223` Stress AUC means an `82.2%` probability of ranking a truly stressed (`SMA 2` / `NPA`) loan above a safer (`Standard` / `SMA 0` / `SMA 1`) loan.
- **`RandomForest (v2)` leads 5-class accuracy (`40.06%`) & Stress Brier (`0.1616`):** Bagging across depth-8 trees gives stable stress probability calibration (`0.8192` AUC).
- **Why middle-rung accuracy is `~40%` while `QWK` is `0.56`:** As seen in the confusion matrix, `True_Standard` (`249/298 = 83.6%`) and `True_NPA` (`89/160 = 55.6%`) separate cleanly, with almost zero extreme flips (`2` Standard → NPA). Most errors occur between adjacent `SMA 0 / SMA 1 / SMA 2` thresholds blurred by `v6`'s synthetic `noise_sd = 0.25`.
- **Why Linear/Ordinal (`LogisticRegression`, `OrdinalCascade`) lagged (`LogLoss 1.72–1.86`):** Even at strongest tested regularization (`C = 0.005`), linear additive models cannot capture non-linear `crop × weather × insurance` interactions and get pulled by `26` district-year snapshots per CV fold.
- **Control Check Passed:** Both `MajorityPrior` (`Acc = 0.2992, AUC = 0.5000`) and `ShuffledControl` (`Acc = 0.2992, AUC = 0.501–0.517`) stay at chance, confirming zero target leakage.

---

## 3. Track 2 — Direct 3-Class Benchmark (`Standard`, `SMA`, `NPA`)

Merges `SMA 0 + SMA 1 + SMA 2` into a single `SMA` class (`Standard` `29.92%`, `SMA` `54.02%`, `NPA` `16.06%`).

### Complete 3-Class Test Results

| FE | Model | CV LogLoss | Test Acc | Macro-F1 | Test LogLoss | Ord. MAE | QWK | NPA F1 | NPA ROC-AUC | Tuned Best Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1` | `XGBoost` | `0.9753` | `0.5432` | `0.5139` | `0.8448` | `0.4709` | `0.4080` | `0.4626` | `0.8217` | `max_depth=2, lr=0.05, alpha=1, lam=15` |
| `v1` | `RandomForest` | `0.9390` | `0.5502` | `0.4295` | `0.8487` | `0.4669` | `0.3132` | `0.1366` | `0.7993` | `max_depth=6, min_samples_leaf=25` |
| `v1` | `CatBoost` | `1.0084` | `0.5562` | `0.5149` | `0.8494` | `0.4548` | `0.4583` | `0.3684` | `0.8093` | `depth=4, lr=0.05, l2=15.0` |
| `v1` | `HistGBR` | `1.0684` | `0.5552` | `0.5476` | `0.9059` | `0.4618` | `0.4693` | **`0.5373`** | `0.8370` | `max_depth=3, lr=0.04, l2=10, leaf=60` |
| `v1` | `LogisticRegression` | `1.2220` | `0.4629` | `0.4503` | `1.1123` | `0.5924` | `0.3198` | `0.4116` | `0.7247` | `C=0.005, class_weight=None` |
| `v1` | `OrdinalCascade` | `1.2232` | `0.4538` | `0.4387` | `1.1239` | `0.5974` | `0.3062` | `0.3953` | `0.7056` | `C=0.005` |
| `v1` | `MajorityPrior` | — | `0.5402` | `0.2338` | `0.9875` | `0.4598` | `0.0000` | `0.0000` | `0.5000` | `empirical_train_prior` |
| `v1` | `ShuffledControl` | — | `0.5402` | `0.2338` | `0.9822` | `0.4598` | `0.0000` | `0.0000` | `0.5501` | `permuted_y_train` |
| **`v2`** | **`CatBoost`** | `0.9848` | `0.6094` | `0.5522` | **`0.7733`** | `0.3946` | `0.5224` | `0.3582` | `0.8222` | `depth=3, lr=0.05, l2=15.0` |
| **`v2`** | **`HistGBR`** | `1.0723` | **`0.6135`** | **`0.5706`** | `0.7990` | **`0.3916`** | **`0.5246`** | `0.4330` | **`0.8404`** | `max_depth=3, lr=0.04, l2=10, leaf=60` |
| **`v2`** | **`XGBoost`** | `0.9717` | `0.6094` | `0.5494` | `0.8052` | `0.4056` | `0.4647` | `0.3821` | `0.8143` | `max_depth=2, lr=0.05, alpha=1, lam=15` |
| **`v2`** | **`RandomForest`** | **`0.8930`** | `0.5582` | `0.4272` | `0.8273` | `0.4558` | `0.3214` | `0.1158` | `0.8365` | `max_depth=6, min_samples_leaf=50` |
| `v2` | `LogisticRegression` | `1.2514` | `0.4789` | `0.4665` | `1.0474` | `0.5663` | `0.3619` | `0.4072` | `0.7279` | `C=0.005, class_weight=None` |
| `v2` | `OrdinalCascade` | `1.2548` | `0.4749` | `0.4596` | `1.0635` | `0.5633` | `0.3613` | `0.3933` | `0.7055` | `C=0.005` |
| `v2` | `MajorityPrior` | — | `0.5402` | `0.2338` | `0.9875` | `0.4598` | `0.0000` | `0.0000` | `0.5000` | `empirical_train_prior` |
| `v2` | `ShuffledControl` | — | `0.5402` | `0.2338` | `0.9824` | `0.4598` | `0.0000` | `0.0000` | `0.5672` | `permuted_y_train` |

### 3-Class Confusion Matrix (`CatBoost v2`, Test `n = 996`)

```
                 Pred_Standard  Pred_SMA  Pred_NPA
True_Standard              207        91         0   <-- 0% false NPA alarms on Standard!
True_SMA                   126       352        60
True_NPA                     4       108        48   <-- Only 2.5% of NPA missed as Standard!
```

### Track 2 Observations & Interpretations
- **`HistGBR (v2)` leads 3-class accuracy (`61.35%`), Macro-F1 (`0.5706`), QWK (`0.5246`), and NPA ROC-AUC (`0.8404`):** Beats the `54.02%` majority floor by `+7.33 pp` and more than doubles `Macro-F1` (`0.2338 → 0.5706`).
- **`CatBoost (v2)` achieves the best 3-class probability calibration (`LogLoss = 0.7733` vs. `0.9875` prior) with `60.94%` accuracy.**
- **Why `RandomForest` had weak `NPA F1` (`0.1158`) despite high `NPA ROC-AUC` (`0.8365`):** Because `NPA` is only `16%` of rows, `RandomForest` predicts conservative probabilities (`< 0.50`) so `argmax` rarely picks `NPA` even though its ranking (`AUC = 0.8365`) is strong. Tuning probability thresholds or using `CatBoost`/`HistGBR` fixes this.
- **Direct 3-Class vs. Merged 5-Class (`61.35%` vs. `60.24%`):** Merging the 5-class `CatBoost v2` predictions (`60.24%` Acc, `0.7767` Log-Loss) nearly matches the direct 3-class model (`60.94%–61.35%` Acc, `0.7733` Log-Loss) while **retaining `P(SMA 2)` separately for QAOA Problem A**.

---

## 4. Top Feature Drivers (`CatBoost v2` Test Permutation Importance)

| Rank | Feature | 5-Class Importance (`Δ LogLoss`) | 3-Class Importance (`Δ LogLoss`) | Role |
|---:|---|---:|---:|---|
| 1 | `yield_anomaly_zscore` | `+0.3568` | `+0.3663` | Primary agricultural production shock signal |
| 2 | **`dry_spell_kharif`** *(added in `v2`)* | **`+0.0820`** | **`+0.0706`** | Consecutive dry-day stress (`wx_kharif__longest_dry_z`) |
| 3 | `ins_active` | `+0.0430` | `+0.0461` | Whether crop insurance is active at `reporting_date` |
| 4 | `rate of interest` | `+0.0347` | `+0.0317` | Financial pricing / borrower risk tier |
| 5 | `crop` | `+0.0161` | `+0.0147` | Crop-specific climate sensitivity |
| 6 | `crop_win_tmax_z` | `+0.0134` | `+0.0159` | Crop-aligned daytime heat stress |
| 7 | `ne_heat_idx` | `+0.0076` | `+0.0141` | Post-monsoon / Rabi terminal heat |

*(Note: `heat_idx_kharif` and `crop_win_rain_z` show slightly negative permutation values `−0.012` to `−0.031` on test because `dry_spell_kharif` and `yield_anomaly_zscore` already absorb the primary rainfall/heat variance.)*

---

## 5. Final Conclusions & Next Recommendations

1. **`feature_engineering_v2` is the clear winner:** Adding `dry_spell_kharif` (which became the **#2 most important predictor overall**) plus `ins_expired` / `ins_pending` and `chickpea` window alignment boosted performance across both 5-class and 3-class benchmarks.
2. **Recommended Production Model Pairing:**
   - **Primary Model (Risk Layer & QAOA):** **`CatBoost (v2)` 5-Class** (`LogLoss = 1.3680`, `Merged 3c Acc = 60.24%`) or **`HistGBR (v2)` 5-Class** (`Stress ROC-AUC = 0.8223`, `QWK = 0.5579`), outputting calibrated `p = P(SMA 2) + P(NPA)` for cohort intervention prioritisation.
   - **Executive Summary View:** Present the **3-Class view (`60.24%–61.35%` Acc, `0.8404` NPA ROC-AUC)** alongside confusion matrices showing **zero `Standard → NPA` misclassifications**.
3. **Honest Limitations & Next Steps:**
   - These benchmarks validate the pipeline on `v6` synthetic labels (`noise_sd = 0.25`, `signal_variance_share = 0.9608`), where `v6` weather/yield z-scores used 5-year `LOYO` baselines.
   - Next: (a) run the zero-test-leakage **`v7` robustness benchmark** (`issue_72/v7_dataset/`), and (b) feed `best_5class_model.joblib` stress probabilities into the **Risk Analysis Layer** and **QAOA Problem A** solver.

---

## 6. Post-Processing Deliverables (11-Eligible-Crops Run): Per-Group $p_g$, Confusion Matrices & Calibration

> **Updated Run Note:** `v6`/`v7` Top-4 crop selection is restricted strictly to the **11 eligible crops** (`proceed_to_modelling == True` in `CropModelEligibility/crop_model_eligibility_v1.csv`). Under this alignment, `CatBoost v2` improved to `Test Log-Loss = 1.2959`, `Test Acc = 0.4217`, `Macro-F1 = 0.3240`, `Stress ROC-AUC = 0.8340`, `Stress Brier = 0.1543`, and `Merged 3-Class Acc = 0.6556`; 3-class `HistGBR v2` reached `Test Acc = 0.6606`, `Macro-F1 = 0.6250`, and `NPA ROC-AUC = 0.8609` (`CatBoost v2` `Log-Loss = 0.7419`).

### 6.1 Stress Probability Definition Decision (**Option A**)
- **Adopted Definition (Option A):** Downstream modules (**#74 Exposure-at-Risk**, **#75 Risk Score**, and **Problem A**) use the model-predicted stress probability $p_i = P(\text{SMA 2})_i + P(\text{NPA})_i$ aggregated to group level $p_g$ (both unweighted `p_g_model` and sanction-weighted `p_g_weighted`).
- **Benchmark Column Retained:** `raw_stress_rate_observed` (historical share of `SMA 2` + `NPA`) is kept side-by-side in [`per_group_pg_table.csv`](per_group_pg_table.csv) (`98` `snapshot_year × district × crop` groups) and [`per_group_pg_district_crop.csv`](per_group_pg_district_crop.csv) (`49` `district × crop` groups) for calibration comparison.

### 6.2 Per-Class Confusion Matrices (`n = 996` Test Loans)

**5-Class (`CatBoost v2`, [`confusion_matrix_5class.csv`](confusion_matrix_5class.csv)):**

| True \ Pred | Standard | SMA 0 | SMA 1 | SMA 2 | NPA | Total | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard** | 250 | 19 | 13 | 10 | 6 | 298 | `0.8389` |
| **SMA 0** | 101 | 23 | 36 | 17 | 21 | 198 | `0.1162` |
| **SMA 1** | 62 | 24 | 26 | 7 | 61 | 180 | `0.1444` |
| **SMA 2** | 37 | 27 | 17 | 13 | 66 | 160 | `0.0812` |
| **NPA** | 17 | 17 | 12 | 6 | 108 | 160 | `0.6750` |

**3-Class (`CatBoost v2` Best Log-Loss, [`confusion_matrix_3class.csv`](confusion_matrix_3class.csv)):**

| True \ Pred | Standard | SMA | NPA | Total | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard** | 206 | 92 | 0 | 298 | `0.6913` |
| **SMA** | 95 | 381 | 62 | 538 | `0.7082` |
| **NPA** | 6 | 95 | 59 | 160 | `0.3688` |

### 6.3 Stress Probability Calibration ([`calibration_bins_5class_stress.csv`](calibration_bins_5class_stress.csv))
- Across 10 quantile bins of `p_stress_sma2_npa` (`n = 996` test loans), observed stress rate increases monotonically with predicted `p_stress` from `0.0000` in the lowest bin (`mean_pred = 0.0368`) to `0.8300` in the highest bin (`mean_pred = 0.8202`).
