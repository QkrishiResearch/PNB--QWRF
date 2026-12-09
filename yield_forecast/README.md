# Issue #50 â€” ML Yield-Anomaly Response Estimation Pipeline

**Project:** PNB QWeatherRiskF (FinQrop Agricultural Risk Platform)
**Branch:** `issue-50-yield-forecast`
**Target PR Branch:** `dev`
**Module:** `yield_forecast`
**Operational Taxonomy:** End-of-season retrospective weatherâ€“yield response estimation (diagnostic hindcast)

---

> [!IMPORTANT]
> **Scientific & Operational Limitation Notice:**
> **The current five-year dataset and two held-out test years do not establish generalizable predictive superiority over climatology. The experiment is an exploratory retrospective weatherâ€“yield response estimation, not a validated operational early-warning model.**
> Furthermore, observed weather/yield empirical associations are correlational and **do not constitute proof of causation**.

---

## 1. Executive Summary & Problem Formulation

This module addresses GitHub Issue #50: evaluating whether weather-derived indicators improve the prediction of agricultural yield anomalies over a historical climatology baseline across the 13 districts of Andhra Pradesh.

### Operational Taxonomy & Information Horizon
- **Retrospective Response Estimation:** The weather anomaly indicators used (`wanom__annual_cal__*`, `wanom__kharif__*`, `wanom__ne__*`, `wanom__rabi_next__*`) span full calendar years, monsoon seasons, and post-monsoon periods.
- For Kharif crops harvested in Septemberâ€“November, `annual_cal` includes December weather, and `rabi_next` extends to April of the subsequent calendar year.
- At an advance operational pre-sowing origin (Mayâ€“June) or mid-season origin (August), these weather observations do not yet exist.
- Therefore, this pipeline models the **retrospective statistical response of crop yields to season-long weather anomalies (diagnostic hindcast)**, not an advance pre-harvest early-warning forecast.

---

## 2. Directory Structure

```text
yield_forecast/
â”œâ”€â”€ README.md                                    # This guide and technical reference
â”œâ”€â”€ requirements.txt                             # Module-specific dependencies
â”œâ”€â”€ train_forecast.py                            # Forward-chaining evaluation pipeline (scaled-target by default)
â”œâ”€â”€ folds.py                                     # Year-agnostic fold generation and validation
â”œâ”€â”€ experiment_scaled_shrinkage.py               # Exploratory: target scaling and shrinkage blend
â”œâ”€â”€ experiment_lodo.py                           # Exploratory: forward-chaining leave-one-district-out
â”œâ”€â”€ experiment_calibrated_intervals.py           # Exploratory: calibrated 80% intervals (out-of-fold, per-crop)
â”œâ”€â”€ experiment_five_year_loyo.py                 # Exploratory: five-year nested leave-one-year-out (not forecasting)
â”œâ”€â”€ data/
â”‚   â””â”€â”€ data_audit_report.md                     # Upstream input audit (written against the earlier PR-local table)
â”œâ”€â”€ models/
â”‚   â””â”€â”€ model_config.json                        # Hyperparameters, random seeds, and taxonomy metadata
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ predictions_forward_chaining_v1.csv      # Out-of-fold predictions & intervals (1,280 rows)
â”‚   â”œâ”€â”€ fold_evaluation_metrics_v1.csv           # Fold-by-fold MAE, RMSE, and RÂ²
â”‚   â”œâ”€â”€ aggregate_model_comparison_v1.csv        # Consolidated model comparison with p-values
â”‚   â”œâ”€â”€ crop_level_evaluation_metrics_v1.csv     # Granular per-crop evaluation breakdown
â”‚   â”œâ”€â”€ prediction_interval_evaluation_v1.csv    # Empirical test coverage vs 80% nominal target
â”‚   â””â”€â”€ experiments/                             # raw_target_v1/ run, shrinkage and LODO outputs
â”œâ”€â”€ docs/
â”‚   â”œâ”€â”€ issue_50_final_report.md                 # Complete technical findings and audit decisions
â”‚   â””â”€â”€ RETRAINING_ON_LONGER_HISTORY.md          # How to rebuild and retrain on more years
â””â”€â”€ tests/
    â”œâ”€â”€ conftest.py                              # Synthetic data fixture for unit testing
    â””â”€â”€ test_yield_forecast.py                   # Automated test suite (53 test functions)
```

---

## 3. Dataset Construction & Exclusion Accounting

The pipeline reads the **single shared dataset from Issue #7**, `ml_ready_dataset/ml_ready_dataset_v1.csv`, built by `ml_ready_dataset/build_ml_ready_dataset.py` (see `ml_ready_dataset/README.md` for the column dictionary, join-coverage report, and leakage checks). This module no longer builds its own table.

### Record Accounting & Usable Sample Counts (derived from the inputs, not hard-coded):
- **Base rows:** the eligible crop-long rows: crops with `proceed_to_modelling == True` (Issue 2) and `use_in_modelling == True` (Issue 1). Committed run: 1,430 crop-long rows, 11 eligible crops, **715 rows kept**, 715 excluded.
- **Primary Key:** `['district_code', 'year', 'crop']` (0 duplicate keys).
- **Eligible crops:** `groundnut`, `maize`, `rice`, `sugarcane`, `pigeonpea`, `sesamum`, `finger_millet`, `chickpea`, `pearl_millet`, `sunflower`, `rabi_sorghum`.
- **Forward-Chaining Target Availability:** Forward anomaly calculation requires $\ge 2$ historical prior years.
  - Years 2015 & 2016: 0 valid forward anomalies (strictly `NaN`, never imputed as 0).
  - Years 2017, 2018, 2019: Exactly 128 usable records per year.
- **Usable Evaluation Records:** Exactly **384 records** ($128 \times 3 \text{ years}$).
- **Explanation of Discrepancy from $11 \times 13 = 143$:**
  Across Andhra Pradesh, 15 district-crop pairs are naturally uncultivated or have no official historical production reports in DES AP data (e.g., chickpea in coastal Srikakulam/Chittoor; finger millet in delta canal tracts Krishna/West Godavari; rabi sorghum in North Coastal districts). Thus, exactly 128 observations exist in each target year.

---

## 4. Validation Design: Why Only Two Folds

Given the 5-year timeline (2015â€“2019) and the minimum requirement of 2 prior years to establish forward-chaining normals:
- **2015â€“2016:** Pure baseline history ($T < 2$). Anomaly target is undefined (`NaN`).
- **2017:** First year with valid forward anomaly targets ($N=128$). Serves as the initial training set.
- **2018:** Second anomaly year ($N=128$).
- **2019:** Third anomaly year ($N=128$).

Under strict prospective forward chaining without lookahead:
- **Fold 1:** Train strictly on 2017 ($N=128$) $\to$ Test on 2018 ($N=128$).
- **Fold 2:** Train strictly on 2017 + 2018 ($N=256$) $\to$ Test on 2019 ($N=128$).
- Exactly **two forward-chaining test folds** are mathematically possible.
- Total out-of-fold test instances per model: **256 observations**.

### Validation modes: the pipeline is year-agnostic

The folds are no longer hand-written. `yield_forecast/folds.py` builds them from the years present in the dataset, and the pipeline stops with a clear message if a fold would leak, has no test rows, or has too few training rows. Set `validation.mode` in `models/model_config.json`:

| Mode | What it does |
|---|---|
| `expanding` | **the committed design.** Every usable year after the first is a test year, trained on all earlier years. For our data: train 2015-2017 to test 2018, then train 2015-2018 to test 2019 |
| `fixed_origin` | train on all years up to `train_end_year`, test each later year that has targets (for us `train_end_year` 2017 would train both folds on the 2017 rows alone, which weakens Fold 2) |
| `explicit` | hand-listed folds (a config with only a `folds` list still works) |

Forward-chaining targets exist only from the third data year, so **2015 and 2016 contribute no training rows**: Fold 1 trains on the 128 rows from 2017, and Fold 2 on 256 rows (2017 and 2018). The run prints, for every fold, which years actually supply training rows.

It was tested on a synthetic 12-year dataset with a planted weather signal (`tests/test_multi_year.py`). To retrain on a longer real history, follow `docs/RETRAINING_ON_LONGER_HISTORY.md`. That test shows the code works on more years, not what a real longer-history result will be.

---

## 5. Model Comparison & Statistical Evaluation

All five models are evaluated on the exact same 256 held-out out-of-fold instances:

Models are trained on the yield anomaly divided by each crop's training-fold standard deviation and their predictions are converted back to kg/ha (`target_scaling` in `models/model_config.json`; `--no-scale-target` restores the raw-target run, saved in `results/experiments/raw_target_v1/`).

### Forecast anchor (Issue #92)

**The forecast is anchored at the long-run normal** (`target_anchor.mode = "zero"` in `models/model_config.json`):
- **Climatology** predicts zero anomaly, so predicted yield equals the forward-chaining prior-years mean.
- **The models** are fitted on the anomaly minus its per-crop training-fold mean, so they predict only weather-driven deviations from the normal.

**Why the anchor changed.** The previous design (`training_mean`) made both the baseline and the models carry the training years' average departure forward.
- Fold 1 trains on 2017 alone. 2017 was a good year: 65% of district-crops were above their 5-year mean, and the median was +5%.
- Fold 1 tests on 2018, a bad year: 30% were above, and the median was −11%.
- Under the old anchor every model predicted above-normal yield for 82–99% of 2018 rows, and over-predicted 2018 by a median of 265–445 kg/ha.
- The #51 production forecast then showed yield below baseline for only 7% of rows, against 53% actually below. As a result, the production-shortfall part of R3 and R5 barely moved.

**What it changed:**

| | Old anchor (`training_mean`) | Zero anchor |
|---|---|---|
| XGBoost scaled MAE | 0.938 | **0.878** |
| Climatology (reference) scaled MAE | 1.033 | **0.907** |
| XGBoost median 2018 over-prediction | +265 kg/ha | +130 kg/ha |
| XGBoost 2018 rows predicted below normal | 2% | 100% |
| XGBoost direction accuracy (above or below normal) | about 45% | **67%** |
| XGBoost scaled MAE vs its climatology | −9.1% (p = 0.0007) | −3.3% (p = 0.013) |
| XGBoost 80% interval coverage | 76.2% | **79.3%** |

- **The remaining 2018 bias (+130 kg/ha) is the regime shift itself.** No model trained only on 2017 could foresee it.
- **The old results are kept** in `results/experiments/training_mean_anchor_v1/`. They include the prediction, metric and production files, and the calibrated-interval experiment as it was.
- **The zero anchor was adopted after inspecting the 2018–2019 test years**, like target scaling (finding 3 below), and could not be validated on training folds: Fold 1 has a single training year. Confirm it on new years.

### Results (zero anchor)

| Model | Samples | Aggregate MAE (kg/ha) | Aggregate RMSE (kg/ha) | Scaled MAE (x crop train SD) | $\Delta$ scaled MAE vs base | District-clustered Wilcoxon $p$ | Better than climatology? | 80% PI coverage (calibrated / in-sample) | Verdict (derived by code) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Climatology Baseline (zero anomaly)** | 256 | 1,037.83 | 2,921.22 | 0.907 | 0.000 | 1.0000 | Reference | 78.5% / 78.9% | Reference |
| **XGBoost** | 256 | 1,080.86 | 3,179.81 | 0.878 | −0.030 (−3.3%) | 0.0134 | YES | 79.3% / 78.1% | Significantly better |
| **CatBoost** | 256 | 1,103.23 | 3,220.57 | 0.885 | −0.022 (−2.4%) | 0.0803 | NO | 78.1% / 78.1% | Not distinguishable |
| **RandomForest** | 256 | 1,114.95 | 3,310.60 | 0.887 | −0.021 (−2.3%) | 0.1099 | NO | 78.1% / 79.3% | Not distinguishable |
| **Ridge Regression** | 256 | 1,170.75 | 3,590.88 | 0.924 | +0.017 (+1.8%) | 0.5879 | NO | 77.0% / 79.3% | Not distinguishable |

Results are reproducible only with the exact package versions pinned in `yield_forecast/requirements.txt` (Python 3.12).

### Honest Statistical Findings:
1. **Target scaling drives the result.** With the raw kg/ha target (saved in `results/experiments/raw_target_v1/`, under the old anchor), every model was significantly *worse* than climatology (scaled MAE 1.31–4.59 against 1.03). Sugarcane's anomaly SD (~10,300 kg/ha) is about ten times that of rabi sorghum (~970), so a pooled fit on the raw target mostly learns sugarcane. Scaling each crop's target by its training-fold SD reverses the ranking.
2. **The gain over a proper climatology is small.**
   - Against the zero-anomaly baseline, only XGBoost is significantly better on crop-scaled error (−3.3%), beating it on 62% of rows. CatBoost and RandomForest are about 2% better but not significant, and Ridge is worse.
   - **In raw kg/ha every model is worse than climatology** (XGBoost +4.1%), driven by sugarcane (−10.9% skill).
   - The earlier "−16% versus climatology" headline was measured against a baseline that carried 2017's good year into 2018.
3. **Chosen after seeing the test years.** Both target scaling and the zero anchor were adopted after inspecting the 2018–2019 results, and several variants were compared, so the p-values are optimistic.
   - **The leave-one-district-out check no longer supports a significant gain.** Under the zero anchor (`experiment_lodo.py`), the scaled tree models are +1.1% to +2.5% better than climatology in 8–11 of 13 districts, but none is significant (p ≥ 0.08). Under the old anchor this check showed +7–8% in 11–12 districts, significant. It also reuses the same two test years.
   - **The five-year check (below) agrees: about +2–3%, not significant.** It is now run under the same anchor, which barely changes it, because its leave-one-year-out baselines are already close to zero-mean.
   - **Shrinkage** (`experiment_scaled_shrinkage.py`): a 50/50 blend of the model with the zero-anomaly climatology is significantly better than climatology for the three tree models (+2.2% to +2.5%, p ≤ 0.0034). It is the most stable variant, but the gain is just as small.
   - **The old-anchor outputs of all three experiments** are kept in `results/experiments/training_mean_anchor_v1/`.
4. **Significance test.** Per-district mean differences in scaled absolute error are tested with a two-sided Wilcoxon signed-rank test across the 13 districts (rows within a district, year and crop are clustered). With 13 districts the smallest attainable $p$ is 0.000244. Only two test years exist, so $p$-values are indicative.
5. **Fold reversal.** In kg/ha, XGBoost, CatBoost and Ridge beat climatology in Fold 1 (2018), and every model is worse in Fold 2 (2019).
6. **Still not a usable predictor.** $R^2$ is negative for every model (best: XGBoost −0.215).
   - Direction accuracy (above or below normal) rose from about chance (42–49%) to **58–67%**. The year-level direction is right: 2018 was predicted below normal and 2019 above.
   - That rests on two test years, so it is one correct call per year, not a demonstrated skill.

### Per-crop results (crop-scaled error, skill vs climatology)

Skill is `100 x (1 - model scaled MAE / climatology scaled MAE)` per crop; positive means better than the zero-anomaly climatology (the long-run normal). A crop is flagged **low-sample** when its smallest fold has fewer than 10 test rows (project threshold in `model_config.json`, above Issue 5's `MIN_N` of 8); read flagged crops with caution. Per-crop numbers rest on 16 to 26 test rows, so they are descriptive, not significance-tested.

| Crop | Test rows | Districts | Min fold rows | Low-sample flag | CatBoost | RandomForest | Ridge | XGBoost | XGBoost beats climatology on |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| chickpea | 22 | 11 | 11 | no | +3.9% | +4.2% | -1.5% | **+4.3%** | 73% of rows |
| finger_millet | 20 | 10 | 10 | no | -1.7% | -3.1% | +0.9% | **-1.1%** | 40% of rows |
| groundnut | 26 | 13 | 13 | no | +5.1% | +4.4% | +9.2% | **+6.7%** | 54% of rows |
| maize | 26 | 13 | 13 | no | +18.3% | +15.8% | -1.8% | **+17.6%** | 77% of rows |
| pearl_millet | 22 | 11 | 11 | no | +5.7% | +5.7% | +9.2% | **+7.0%** | 64% of rows |
| pigeonpea | 26 | 13 | 13 | no | -0.6% | +1.5% | -13.3% | **+0.9%** | 73% of rows |
| rabi_sorghum | 16 | 8 | 8 | **yes** | -4.3% | -4.9% | -22.8% | **-1.8%** | 69% of rows |
| rice | 26 | 13 | 13 | no | +2.5% | +4.4% | +7.6% | **+4.5%** | 62% of rows |
| sesamum | 24 | 12 | 12 | no | +1.2% | -1.2% | -6.5% | **-1.6%** | 50% of rows |
| sugarcane | 26 | 13 | 13 | no | -13.7% | -15.1% | -18.7% | **-10.9%** | 35% of rows |
| sunflower | 22 | 11 | 11 | no | +7.8% | +9.3% | +1.9% | **+8.7%** | 86% of rows |

XGBoost improves on the zero-anomaly climatology in 7 of 11 crops (zero anchor). The gain is concentrated in maize (+17.6%), sunflower and pearl millet. Sugarcane is clearly worse (−10.9%), and finger millet, sesamum and rabi sorghum are slightly worse, so the pooled average hides real heterogeneity. Under the old anchor, sugarcane was one of the best crops (+17.2%).

**Why selection is pooled, not per crop.** Issue #7's forward-chaining version of Issue 5's per-crop selection (`fc_*`) yields at least one predictor for only 48 of the 256 test rows (19%), and none for 16 rows (`rabi_sorghum`, which Issue 5's row filter drops). A per-crop-predictor model could therefore act on under a fifth of the evaluation, so the pipeline selects features pooled across crops inside each forward-chaining fold.

### Five-year check (exploratory; retrospective response estimation, **not forecasting**)

Only 2015-2019 are available, and forward chaining scores just two of those years. `experiment_five_year_loyo.py` re-estimates the weather-yield response on **all five years** with nested leave-one-year-out validation: for each held-out year, every anomaly (target and weather) is recomputed from raw values with a baseline that excludes both the row's own year and the held-out year, so training anomalies never contain the held-out year. Because the baselines use later years, this track **cannot support a forecasting claim**; it estimates how strongly weather relates to yield.

Run under the zero anchor (Issue #92). The results are essentially identical to the old anchor's, because the leave-one-year-out baselines already make training anomalies close to zero-mean. They are now directly comparable with the forward-chaining results above.

Recomputation check: the held-out-year anomalies match the source leave-one-year-out files (`yield_anomalies_v1.csv`, `weather_anomalies_v1.csv`) to about 1e-13 on 642 yield and 4901 weather values compared, with none missing.

| Model | Raw-target skill | Scaled-target skill | Scaled: years better than climatology | Scaled: district Wilcoxon p | Verdict (scaled) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| XGBoost | -9.0% | **+2.6%** | 3 of 5 | 0.127 | Not distinguishable from Climatology; scaled MAE lower |
| CatBoost | -5.6% | **+2.8%** | 3 of 5 | 0.146 | Not distinguishable from Climatology; scaled MAE lower |
| RandomForest | -14.1% | **+2.6%** | 3 of 5 | 0.146 | Not distinguishable from Climatology; scaled MAE lower |
| Ridge | -118.6% | **+2.4%** | 4 of 5 | 0.168 | Not distinguishable from Climatology; scaled MAE lower |

XGBoost's scaled-target skill by held-out year: 2015: -0.3%, 2016: -0.2%, 2017: +5.4%, 2018: +4.0%, 2019: +3.1%.

**What this changes.** (1) Target scaling is still essential: with the raw target no model beats climatology. (2) The gain over climatology across five years is **about +2 to +3%**. It is **not statistically distinguishable from zero** (p 0.13 to 0.17), and the tree models are better in only 3 of 5 held-out years (2017 to 2019), marginally worse in 2015 and 2016 (Ridge: 4 of 5). This now agrees with the zero-anchored forward-chaining result (+3.3%). The old forward-chaining figure of +9% came mainly from the easier training-mean baseline. The honest summary: weather adds a small, unconfirmed improvement over the long-run normal.

### Calibrated prediction intervals (exploratory; `experiment_calibrated_intervals.py`)

The legacy 80% intervals use in-sample training residuals and one width in kg/ha for every crop. Figures below are under the zero anchor (Issue #92). Residuals are measured against the anchored target, which the models were fitted on. Under the old anchor the legacy coverage was 72–74%. The experiment compares four ways of building them on the same folds, features and models (nothing re-tuned). The best, `oof_scaled`, is a split-conformal interval built from **out-of-fold residuals** (leave-one-district-out inside the training rows only, feature selection repeated inside each inner fold), **normalised by each crop's training standard deviation** so every crop gets its own width. The test year is never used to calibrate (a test confirms the bounds do not change when the test targets change).

| Model | Coverage now -> calibrated | Worst crop's coverage now -> calibrated | Crops within 10 pts of 80% | Interval score (lower is better) | Coverage 2018 / 2019 (calibrated) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Climatology | 78.9% -> **78.5%** | 12% -> **59%** | 1 of 11 -> **6 of 11** | 6.88 -> **4.39** | 70% / 87% |
| XGBoost | 78.1% -> **79.3%** | 4% -> **59%** | 1 of 11 -> **9 of 11** | 6.43 -> **4.28** | 73% / 85% |
| RandomForest | 79.3% -> **78.1%** | 12% -> **59%** | 1 of 11 -> **8 of 11** | 6.71 -> **4.29** | 71% / 85% |
| CatBoost | 78.1% -> **78.1%** | 8% -> **59%** | 2 of 11 -> **9 of 11** | 6.43 -> **4.29** | 73% / 84% |
| Ridge | 79.3% -> **77.0%** | 19% -> **59%** | 2 of 11 -> **8 of 11** | 6.99 -> **4.51** | 70% / 84% |

**What it shows**
- **Per-crop calibration is the real fix.** The legacy rule looks acceptable overall but is badly wrong by crop. Its worst crop is covered only 4–19% of the time (sugarcane's intervals are far too narrow), while small crops are covered almost always (far too wide). The calibrated version brings the worst crop to 59% and puts 6–9 of 11 crops within 10 points of 80%.
- **Sharper.** Intervals are about half as wide in crop-std units (2.8–2.9 against 5.0–5.6). The interval score, which penalises both width and misses, improves by 33–36% for every model.
- **Overall coverage is close to 80% (77–79%) but still short of it**, and this is a limit, not a bug. The calibration data come from one training year (2017), so they cannot see a **year-level shift**. Errors on the 2018 test year were about 1.24–1.31× the calibration error (coverage 70–73%), while 2019 was about 0.89–0.95× (coverage 84–87%). More training years allow leave-one-year-out calibration inside the training window, which would capture that shift.
- Two test years and 13 districts, so this is indicative. It is now the pipeline's default interval (the `pi_*_80` columns, labelled `oof_conformal_per_crop_exploratory`); the old in-sample interval is kept in the `*_in_sample` columns.

---

## 6. Prediction Intervals & Honest Calibration Status

- **Default method (`oof_conformal_per_crop`):** prediction $\pm\, q \times \sigma_{\text{crop}}$, where $\sigma_{\text{crop}}$ is the crop's training-fold standard deviation and $q$ is the split-conformal quantile of **out-of-fold** residuals divided by $\sigma_{\text{crop}}$. The out-of-fold residuals come from leave-one-district-out cross-validation **inside the training rows only**, with feature selection repeated inside each inner fold. The test year is never used to calibrate (tested).
- **Status label:** **`oof_conformal_per_crop_exploratory`**. "Calibrated" describes the method, not the outcome: coverage is **measured on the test years and reported, and it falls short of 80%**.
- **Measured coverage vs the 80% target (pooled, 256 test rows; zero anchor):** Climatology 78.5%, XGBoost 79.3%, RandomForest 78.1%, CatBoost 78.1%, Ridge 77.0%. By year: 2018 70–73% and 2019 84–87%.
- **Per crop:** the worst crop's coverage is 59% (the legacy in-sample interval: 4–19%). Per-crop coverage is in `crop_level_evaluation_metrics_v1.csv` (`pi_coverage_80`).
- **Legacy interval kept for comparison:** the old in-sample rule (prediction $\pm$ the 80th percentile of absolute in-sample training residuals, one width in kg/ha for every crop) is in the `*_in_sample` columns. Its pooled coverage is 78–79% under the zero anchor (72–74% under the old anchor). It is still far too narrow for sugarcane and far too wide for small crops. Interval score (lower is better, crop-std units), legacy to default: Climatology 6.88 → 4.39, XGBoost 6.43 → 4.28, RandomForest 6.71 → 4.29, CatBoost 6.43 → 4.29, Ridge 6.99 → 4.51 (33–36% better).
- **Residuals are measured against the anchored target** (the anomaly minus the per-crop training mean the models were not asked to predict), both in-sample and out-of-fold. Measuring them against the raw anomaly was tested and was worse: calibrated coverage 74–77% against 77–79%, 2018 coverage 63–70% against 70–73%, and a higher interval score.
- **Why coverage is still short:** the calibration data come from a single training year (2017), so they cannot reveal a **year-level shift**. The 2018 test errors were about 1.24–1.31× the calibration error, while 2019 was slightly below it (0.89–0.95×).
- **Switching back:** set `prediction_intervals.method` to `in_sample_residual_quantile` in `models/model_config.json`.
- **Recommendation:** with a longer history, calibrate with leave-one-year-out inside the training window so the year-level shift is visible (see `docs/RETRAINING_ON_LONGER_HISTORY.md`).

---

## 7. Status of Issue #50 Mitigations

| Mitigation Strategy | Status | Location / Implementation Details | Evaluation Finding |
| :--- | :---: | :--- | :--- |
| **1. Extend History (Issue #44)** | **DEFERRED** | Researched in Issue #44 documentation; not yet merged into canonical `crop_long_v1.csv`. | Pending upstream merge of multi-decadal historical series. |
| **2. Climate-Zone Crop Pooling** | **PARTIAL** | Implemented as categorical context feature (`climate_zone` OHE) in `train_forecast.py#L194-L197`. | Conditioning on zone is active; explicit hierarchical multi-task shrinkage deferred due to $N=128$. |
| **3. Shrinkage Toward Trend** | **DEFERRED / BLOCKED** | Climatology acts as shrinkage to crop mean. Explicit trend fitting is blocked by short series ($T=3$). | Estimating a polynomial or linear trend on 2â€“3 anomaly years introduces severe estimation variance. |

---

## 8. Quickstart & Reproduction Commands

All commands run using Python in the project's virtual environment:

### Step 1: Install Dependencies
```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Step 2: Build the Issue #7 ML-Ready Dataset
```bash
python ml_ready_dataset/build_ml_ready_dataset.py
```
*Expected Output: `ml_ready_dataset/ml_ready_dataset_v1.csv` (715 rows Ã— 313 columns), plus coverage, validation and reproducibility reports in `ml_ready_dataset/`. All 36 checks must pass.*

### Step 3: Run Training & Forward-Chaining Pipeline
```powershell
python yield_forecast/train_forecast.py                      # scaled-target (default)
python yield_forecast/train_forecast.py --no-scale-target \
  --results-dir yield_forecast/results/experiments/raw_target_v1   # raw-target comparison
```
*Expected Output: 5 result CSVs per run. Requires Python 3.12 and `pip install -r yield_forecast/requirements.txt`.*

### Step 4: Run Automated Test Suite
```powershell
python -m pytest yield_forecast/tests -v
```
*Expected Output: 53 passed.*

---

## 9. Issue #51 â€” Production Forecast with Area-and-Yield Uncertainty

### Objective

Issue #51 integrates the Issue #49 area forecasts and Issue #50 yield predictions to estimate agricultural production for each district, crop, year, and model.

The production point estimate is:

```text
predicted_yield_kg_per_ha =
    baseline_mean_kg_per_ha + predicted_yield_anomaly_kg_per_ha

predicted_production_1000_tons =
    predicted_area_1000_ha * predicted_yield_kg_per_ha / 1000
```

Area is measured in thousand hectares, yield in kg/ha, and production in thousand tons.

### Input Files

| Artifact | Source | Purpose |
|---|---|---|
| `area_forecast/area_forecast_v1.csv` | Issue #49 | Area point forecasts and available area prediction intervals |
| `yield_forecast/results/predictions_forward_chaining_v1.csv` | Issue #50 | Yield anomaly predictions and prediction intervals |
| `ml_ready_dataset/ml_ready_dataset_v1.csv` | Issue #7 | Historical observations and pre-forecast area values |

The Issue #49 `pred_*` area columns are already expressed as area levels. Do not add lagged area to them again.

### Three Uncertainty Scopes

The implementation distinguishes three scopes:

| Scope | Models | Rows | Treatment |
|---|---|---:|---|
| `area_and_yield` | Ridge, RandomForest, XGBoost | 768 | Samples both area and yield uncertainty |
| `area_point_yield_only` | Climatology | 256 | Holds the Climatology area point forecast fixed and samples yield |
| `yield_only` | CatBoost | 256 | Holds the pre-forecast area value fixed and samples yield |

Total: 1,280 observations.

Climatology has an area point forecast but no corresponding area prediction interval in the Issue #49 output. It is therefore not treated as an area-and-yield uncertainty model.

CatBoost has no integrated area forecast. Its production estimate uses the latest available pre-forecast-year area value for the district and crop. Same-year observed area is not used as the CatBoost area input.

### Production Scenario-Range Methodology

Production uncertainty is propagated deterministically from the supplied area and yield endpoint bounds. The resulting range is an exploratory scenario envelope, not a probabilistic prediction interval.

- No Monte Carlo sampling or assumed probability distribution is used.
- No area-yield independence or correlation assumption is imposed.
- For `area_and_yield`, all four endpoint combinations are evaluated:
  - area lower ? yield lower
  - area lower ? yield upper
  - area upper ? yield lower
  - area upper ? yield upper
- The minimum and maximum of these four production values define the scenario range.
- For `area_point_yield_only`, the Climatology area point forecast is held fixed and multiplied by both yield endpoints.
- For `yield_only`, the pre-forecast area is held fixed and multiplied by both yield endpoints.
- Production is calculated in thousand tons using `area_1000_ha * yield_kg_per_ha / 1000`.
- Missing or invalid endpoint combinations remain unavailable; they are not imputed.
- Negative scenario endpoints are flagged and preserved, not silently clipped.

The area and yield input bounds retain their original upstream methodology. Deterministic propagation does not make those input bounds probabilistically calibrated.

### Held-Out Scenario-Range Evaluation

Coverage is evaluated against observed production on held-out test observations. It is the fraction of eligible observations whose actual production falls between the calculated lower and upper scenario endpoints.

This is descriptive scenario-range coverage, not an 80% prediction-interval guarantee. Coverage is reported separately for `area_and_yield`, `area_point_yield_only`, and `yield_only`, with eligible, covered, and excluded observation counts.

The previous Monte Carlo coverage percentages are not applicable to this methodology. Regenerate the production output and metrics report to obtain coverage results for the new scenario ranges.

### Output Files

| File | Description |
|---|---|
| `production_forecast_v1.csv` | Production point forecasts, scenario-range endpoints, scope labels, and diagnostic flags |
| `production_forecast_metrics.json` | Overall metrics and descriptive scenario-range coverage counts by uncertainty scope |

### Reproduction and Test Commands

Use the Issue #51 reproduction commands above to regenerate the production forecast and its metrics after changing the pipeline. Run the Issue #51 test suite to validate the production calculations, scenario-range ordering, missing-value handling, and reproducibility.

### Limitations and Interpretation

- **Limited historical period:** The underlying dataset covers 2015?2019. Generalizable predictive superiority has not been established.
- **Exploratory input bounds:** Area and yield bounds retain their upstream calibration limitations. The production scenario envelope does not provide a probabilistic coverage guarantee.
- **Scenario-range interpretation:** Endpoint propagation evaluates combinations of supplied bounds; it does not model a joint probability distribution or estimate area-yield dependence.
- **Fixed-area scopes:** Climatology and CatBoost hold area fixed, so their scenario ranges represent yield-endpoint variation only.
- **Negative values:** Negative predicted yields and negative production scenario-range endpoints are flagged, not silently clipped.
- **Missing data:** Missing values remain missing and are not silently imputed to zero.
- **Retrospective evaluation:** Results are evaluated on held-out historical years; they do not establish prospective operational performance.
