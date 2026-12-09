# `v7` Zero-Test-Leakage Crop-Loan Dataset (`asset_class_forecast/v7_dataset/`)

> **Notice:** `SYNTHETIC — not PNB data.` Seed `2026`. Identical in portfolio structure, Top-4 crop shares (`2015–2017`), and crop-weather sensitivity rules to `v6`, while eliminating all `2018–2019` test-year leakage from training anomaly baselines.

---

## 1. Why `v7` Exists (`v6` vs. `v7` Upgrade)
In `v5` and `v6`, weather and yield anomaly z-scores used `5`-year **LOYO** (`weather_anomalies_v1.csv`), so `2018–2019` observations entered the normal mean/SD of `2015–2017` training rows.  
`v7` keeps `100%` of `2015–2017` training rows populated (avoiding pure forward-chaining's `2015–2016` `NaN` dropout) while strictly enforcing **zero test-year leakage**:
- **Train (`2015, 2016, 2017`):** `LOYO` strictly within `{2015, 2016, 2017}` (`2015 ← {2016, 2017}`, `2016 ← {2015, 2017}`, `2017 ← {2015, 2016}`).
- **Test (`2018, 2019`):** Strictly prior-year expanding normals (`2018 ← {2015, 2016, 2017}`, `2019 ← {2015, 2016, 2017, 2018}`).
- **Zero Silent Imputation:** Rows without a usable spread remain `NaN`; see §1a for the fallback order. Before #94, rows with exactly zero own SD were left `NaN` (`zero_baseline_std`). They are now calculated with the pooled spread.

## 1a. Baseline spread floor (Issue #94)

LOYO inside `2015–2017` gives every training-year baseline only **2 reference years**, so a district's own sample SD can be almost zero. Kurnool maize 2015 had an SD of `0.71` kg/ha and a z-score of `−1,927`. Before this fix, training-year yield z-scores had a standard deviation of `154` (2015), `28` (2016) and `13` (2017), against about `2` in the test years. Weather anomalies had the same problem, with values up to `90`.

The spread used is now:

```
baseline_std = max(own_std, pooled_std)
pooled_var   = sum_d sum_y (v_dy - mean_d)^2 / sum_d (n_d - 1)      # same reference years as the target
```

- **Pool:** all districts growing the same crop for yield, and all districts for the same feature for weather. The pool uses exactly the target's reference years, so no extra year enters any baseline. The `verify_v7.py` mutation test checks this.
- **Yield** pools relative deviations, because yield levels differ several-fold between districts: `pooled_std = pooled CV × |own mean|`.
- **Weather** pools absolute deviations. I tested relative pooling for rainfall and rejected it. Dry districts' rainfall varies proportionally more, so a shared CV inflated their z-scores: in 2018–2019, mean z² was `2.32` for dry Anantapuramu and Kurnool against `0.51` for wet East Godavari and Visakhapatnam. Absolute pooling kept both near 1 (`1.40` and `0.93`).
- **Per-climate-zone pooling was also tested and rejected.** It pools all 12 weather features within the zone (2–6 districts) and falls back to all districts when a zone is thin. Small pools underestimate spread, so the 2018–2019 mean z² rose from `1.18` to `1.79` (ideal ≈ 1). Rainfall z² for dry and wet districts became `2.17` and `2.60`, against `1.51` and `1.04` for all-district absolute pooling.
- **Fallback for thin pools.** If a crop's pool has fewer than `3` degrees of freedom (`MIN_POOLED_DF`), yield falls back to a pool of all crops over the same reference years (`pooled_floor_all_crops`). Deviations are still taken per district-crop series. A row is `insufficient_pooled_history` (`NaN`) only if that pool is also too thin; none are today. 8 rare-crop rows use the fallback (linseed, safflower, wheat, rapeseed and mustard). These crops are not in the modelling dataset.
- **Audit columns:** `own_baseline_std`, `pooled_baseline_std`, `pooled_df` and `baseline_std_source` (`own`, `pooled_floor`, `pooled_floor_all_crops`, or `none` whenever no z-score was computed) are written for every row.

| Calculated z-scores | Before | After |
|---|---|---|
| Yield: calculated rows | 817 | 821 |
| Yield: largest \|z\| | 1,927 | 9.2 |
| Yield: rows with \|z\| > 5 / > 10 | 93 / 55 | 7 / 0 |
| Yield: SD by year 2015–2019 | 154, 28, 13, 2.8, 1.9 | 1.45, 1.25, 1.28, 1.23, 0.96 |
| Weather: largest \|z\| | 90 | 33 |
| Weather: rows with \|z\| > 5 / > 10 | 66 / 26 | 9 / 2 |
| Weather: SD by year 2015–2019 | 10.5, 10.1, 4.5, 1.6, 2.3 | 1.5, 3.8, 1.2, 0.8, 1.3 |

The remaining large weather values are real departures from a 2-year history. For example, a district recorded 24 north-east-monsoon hot days in 2016, against 0 and 1 in its two reference years.

**Effect on the dataset.** The synthetic labels and insurance draws use these z-scores, so `2,995` training and `246` test accounts changed asset class. Class totals and all loan fields are unchanged, and no insurance flag changed. `signal_variance_share` moved from `0.9797` to `0.9655`.

---

## 2. Files in This Folder

### Scripts
| File | Role |
|---|---|
| `build_v7_anomalies.py` | Recomputes train-only `LOYO` + prior-year test weather (`780` rows) & yield (`1,235` rows) z-scores from `crop_long_v1.csv` |
| `generate_v7.py` | Generates `v7` synthetic crop-loan dataset (`signal_variance_share = 0.9655`, `noise_sd = 0.25`) |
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
| `synthetic_training_report_v7.csv` | `27` rows | Run metadata, SHA-256 checksums, crop counts, and class breakdown |
| `v7_weather_anomalies.csv` | `780` rows | Audit-ready district × year × `12` weather anomaly lookup with `training_years` provenance |
| `v7_yield_anomalies.csv` | `1,235` rows | Audit-ready district × year × `19` crop yield anomaly lookup with `training_years` provenance |

---

## 3. Verified Results (`verify_v7.py`) & Reproduction
- **Mutation Test (`PASS`):** Corrupting all `2018–2019` raw weather and yield values in memory left `2015–2017` `v7` z-scores bit-for-bit identical. It recomputes with the same `compute_v7_anomalies` used to build the data, including the pooled-spread floor.
- **Baseline `HistGradientBoostingClassifier` (`Train 2015–17` → `Test 2018–19`):**
  - Raw `27` features: `Acc = 0.4217`, `Macro-F1 = 0.3782`
  - `+ derived expired/pending flags` (`29` features): `Acc = 0.4297`, `Macro-F1 = 0.3838` (vs. `Majority Acc = 0.2992`, `Shuffled Macro-F1 = 0.1025`)
  - Before #94 these were `0.3504 / 0.3220` and `0.3554 / 0.3329`. Clean yield z-scores make the generator's rule easier to recover. This is not evidence of real-world skill.

```powershell
python asset_class_forecast/v7_dataset/generate_v7.py
python asset_class_forecast/v7_dataset/verify_v7.py
```
