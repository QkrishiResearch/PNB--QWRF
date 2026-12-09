# Shared Forecaster Validation Report (Issue #52)

**Leakage & Split Audits Passed:** `9 / 9`

> [!IMPORTANT]
> **Scientific & Operational Caveats:**
> - Empirical associations between weather indicators and agricultural outcomes are correlational and **do not establish causation**.
> - Do not claim a validated operational predictor unless out-of-time validation demonstrates statistically reliable superiority over naive baselines (`LastValue` / `Climatology`).
> - Missing values remain `NaN` across all pipelines (zero silent imputation).

## 1. Leakage & Split Audit Summary (`leakage_audit_report_v1.csv`)

| forecaster | check | items_checked | violations | passed | details |
| --- | --- | --- | --- | --- | --- |
| Issue_49_Area | forward_chaining_split_audit | 286 | 0 | True | All 286 rows satisfy train_years < year |
| Issue_50_Yield | forward_chaining_split_audit | 1280 | 0 | True | All 1280 rows satisfy train_years < test_year |
| Issue_51_Production | forward_chaining_split_audit | 1280 | 0 | True | All 1280 rows satisfy train_years < year |
| Issue_49_Area | actual_selected_features_and_horizon | 14 | 0 | True | Audited actual selected features across 14 fold-model rows; strictly wact__rabi_prev__* |
| Issue_50_Yield | actual_selected_features_and_horizon | 10 | 0 | True | Audited actual selected features across 10 fold-model rows; strictly wanom__*, zero loyo/loy features |
| Issue_49_Area | real_pipeline_perturbation_invariance | 143 | 0 | True | Real run_area_forecast() Fold-1 predictions (143 rows x 7 models), crop_scale, best_params, and weather selection invariant under 2018-target + 2019 perturbation |
| Issue_50_Yield | real_pipeline_perturbation_invariance | 640 | 0 | True | Real run_training_pipeline() Fold-1 (640 rows across 5 models), OOF conformal intervals, and weather selection invariant under 2018-target + 2019 perturbation |
| Issue_51_Production | real_pipeline_perturbation_and_integrity | 1280 | 0 | True | Real compute_production_forecast() 2018 rows (640) invariant to 2019 perturbation across ml_df/yield_df/area_df; unit identity & interval ordering valid across all 1280 rows |
| Issue_7_and_Forecasters | zero_silent_imputation | 286 | 0 | True | Verified early-history lags and 2015-2016 yield anomalies stay NaN across 286 rows (zero silent imputation) |

## 2. Standardized Forecaster Metrics (`validation_summary_v1.csv`)

| forecaster | target_unit | model | n_test_eval | mae | rmse | skill_vs_climatology_pct | skill_vs_persistence_pct | pi_coverage_pct | pi_nominal_pct | pi_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Issue_49_Area | 1000_ha | LastValue | 286 | 3.7708 | 10.5727 | 17.07 | 0.0 | — | — | not_applicable |
| Issue_49_Area | 1000_ha | Climatology | 286 | 4.5468 | 11.8898 | 0.0 | -20.58 | — | — | not_applicable |
| Issue_49_Area | 1000_ha | LinearTrend | 286 | 4.2343 | 10.6156 | 6.87 | -12.29 | — | — | not_applicable |
| Issue_49_Area | 1000_ha | XGBoost_L1_LogDelta | 286 | 3.8277 | 10.4949 | 15.82 | -1.51 | 83.22 | 80.0 | uncalibrated_in_sample_exploratory |
| Issue_49_Area | 1000_ha | HistGBR_L1_LogDelta | 286 | 3.8496 | 10.7193 | 15.33 | -2.09 | 84.27 | 80.0 | uncalibrated_in_sample_exploratory |
| Issue_49_Area | 1000_ha | RandomForest_L1_LogDelta | 286 | 3.8986 | 10.8495 | 14.26 | -3.39 | 81.47 | 80.0 | uncalibrated_in_sample_exploratory |
| Issue_49_Area | 1000_ha | Ridge_Delta | 286 | 6.5984 | 17.1522 | -45.12 | -74.99 | 76.22 | 80.0 | uncalibrated_in_sample_exploratory |
| Issue_50_Yield | kg_per_ha_anomaly | Climatology | 256 | 1037.832 | 2921.2246 | 0.0 | — | 75.78 | 80.0 | oof_conformal_per_crop_exploratory |
| Issue_50_Yield | kg_per_ha_anomaly | XGBoost | 256 | 1080.8612 | 3179.8112 | -4.15 | — | 77.34 | 80.0 | oof_conformal_per_crop_exploratory |
| Issue_50_Yield | kg_per_ha_anomaly | RandomForest | 256 | 1114.9456 | 3310.5966 | -7.43 | — | 74.22 | 80.0 | oof_conformal_per_crop_exploratory |
| Issue_50_Yield | kg_per_ha_anomaly | CatBoost | 256 | 1103.2278 | 3220.5709 | -6.3 | — | 76.56 | 80.0 | oof_conformal_per_crop_exploratory |
| Issue_50_Yield | kg_per_ha_anomaly | Ridge | 256 | 1170.7511 | 3590.8806 | -12.81 | — | 75.0 | 80.0 | oof_conformal_per_crop_exploratory |
| Issue_51_Production | 1000_tons | Climatology | 256 | 29.096 | 68.8751 | 0.0 | — | 51.56 | — | area_point_yield_only:fixed_climatology_area_yield_endpoint_scenario_range |
| Issue_51_Production | 1000_tons | XGBoost | 256 | 28.0554 | 67.3997 | 3.58 | — | 91.02 | — | area_and_yield:four_corner_endpoint_scenario_envelope |
| Issue_51_Production | 1000_tons | RandomForest | 256 | 28.3081 | 68.163 | 2.71 | — | 90.23 | — | area_and_yield:four_corner_endpoint_scenario_envelope |
| Issue_51_Production | 1000_tons | CatBoost | 256 | 28.0723 | 66.8255 | 3.52 | — | 51.95 | — | yield_only:fixed_preforecast_area_yield_endpoint_scenario_range |
| Issue_51_Production | 1000_tons | Ridge | 256 | 32.9763 | 72.6416 | -13.34 | — | 84.77 | — | area_and_yield:four_corner_endpoint_scenario_envelope |

## 3. Per-Crop Sample-Size Flags (`crop_sample_flags_v1.csv`)

| crop | total_obs | nonzero_area_obs | zero_area_obs | missing_area_obs | zero_area_pct | valid_yield_anomaly_obs | mean_area_1000_ha | min_fold_test_n_area | min_fold_test_n_yield | low_sample_area_flag | low_sample_yield_flag | zero_inflated_flag | minor_acreage_flag | suitability_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rice | 65 | 65 | 0 | 0 | 0.0 | 39 | 169.974 | 13 | 13 | False | False | False | False | SUFFICIENT |
| groundnut | 65 | 65 | 0 | 0 | 0.0 | 39 | 60.4818 | 13 | 13 | False | False | False | False | SUFFICIENT |
| chickpea | 65 | 55 | 10 | 0 | 15.38 | 33 | 35.7703 | 13 | 11 | False | False | False | False | SUFFICIENT |
| maize | 65 | 65 | 0 | 0 | 0.0 | 39 | 21.3297 | 13 | 13 | False | False | False | False | SUFFICIENT |
| pigeonpea | 65 | 65 | 0 | 0 | 0.0 | 39 | 20.656 | 13 | 13 | False | False | False | False | SUFFICIENT |
| rabi_sorghum | 65 | 47 | 18 | 0 | 27.69 | 25 | 8.9535 | 13 | 8 | False | True | True | False | LOW_SAMPLE;ZERO_INFLATED |
| sugarcane | 65 | 65 | 0 | 0 | 0.0 | 39 | 7.8586 | 13 | 13 | False | False | False | False | SUFFICIENT |
| sesamum | 65 | 63 | 2 | 0 | 3.08 | 36 | 3.7457 | 13 | 12 | False | False | False | True | MINOR_ACREAGE |
| pearl_millet | 65 | 55 | 10 | 0 | 15.38 | 33 | 2.6802 | 13 | 11 | False | False | False | True | MINOR_ACREAGE |
| finger_millet | 65 | 51 | 14 | 0 | 21.54 | 30 | 2.5143 | 13 | 10 | False | False | True | True | ZERO_INFLATED;MINOR_ACREAGE |
| sunflower | 65 | 58 | 7 | 0 | 10.77 | 32 | 1.2089 | 13 | 11 | False | False | False | True | MINOR_ACREAGE |
