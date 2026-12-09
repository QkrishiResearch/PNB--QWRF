# Scenario Engine: Issue #76 (C1–C4)

All outputs are experimental scenario designs built on synthetic and public data. Weights are design choices, not measured probabilities, and nothing here estimates crop damage or causal yield loss.

## C1 forecast sampler (`forecast_sampler.py`)

Draws seeded samples of area, yield and production from the Issue #51 forecasts (`yield_forecast/results/production_forecast_v1.csv`), 100 draws per forecast row, seed 76.

- **Default distribution, `normal_80`:** each 80% prediction interval is read as the 10th–90th percentiles of a normal distribution centred on the interval midpoint. About 20% of draws fall outside the interval, which keeps the downside tail a shortfall analysis needs.
- **`uniform_80`** draws only inside the interval (no tails). It is kept for comparison.
- For `area_and_yield` rows, area and yield are sampled independently. This is not a calibrated joint distribution, and the midpoint can differ from the point forecast when an interval is asymmetric.
- Negative draws are kept and flagged, never clipped or imputed.

## C2 weather scenarios (`weather_scenarios.py`)

Six scenarios: baseline, dry kharif, heavy rain or flood, heat stress, cyclone, and compound dry-plus-heat. Targets use pooled 2015–2019 district-year anomaly z-score quantiles: P10 for low rainfall, P90 for dry spell, extreme rainfall, temperature and hot days. Missing values are excluded from the quantiles, never imputed.

- **`severity_anomaly_z`** is a descriptive size: the largest absolute anomaly z-score in the scenario. It is **not** a multiplier on stress probability (`is_stress_probability_multiplier = False`). Used as `m_s` in `P = min(1, p × m_s)` it would zero out the baseline. Problem A (Q1) must define its own multiplier mapping from these targets.
- **`stressed_dimensions`** counts the anomaly dimensions a scenario moves. The compound case moves four, against two for heat stress alone, even though both have the same maximum `severity_anomaly_z`.
- **Cyclone severity is district wind in knots,** not a z-score, so the cyclone row's `severity_anomaly_z` is missing and its `severity_unit` points to `cyclone_severity_c2_v1.csv`.
- **Weights are equal design weights** (`weight_basis = equal_design_weight_not_probability`). Five of the six scenarios are stress cases, so a weighted average over them is stress-weighted, not an expected outcome. Replace them with frequency-based weights before reading any weighted result as "expected".

### Cyclone severity (`cyclone_severity_c2_v1.csv`)

- Districts with mapped Issue #46 events use the maximum observed wind.
- Districts with mapped events but no usable wind use the explicit 90-knot fallback parameter.
- Districts with **no** mapped event get no cyclone severity (`cyclone_exposed = False`). No storm is invented for them.
- The district map records track intersection or proximity, not verified landfall (`landfall_verified = False`).

## C3 insurance scenarios (`insurance_scenarios.py`)

- **Scenarios are insurance outcomes for a loss event:** paid as covered, paid 60 days late, or claim excluded or rejected. Equal design weights. No claim, payout or processing-time data exist in R2, so payout rates and amounts stay unspecified.
- **Coverage status is not a scenario.** It is a known fact about each account from R2 and enters Problem A per account group (κ_g). `build_coverage_group_table` counts accounts per group (active, expiring, pending, no active cover) and states how outcomes apply. Pending and uncovered groups receive no payout in any scenario.
- Only aggregate counts are exported, never account references.
- **Input.** By default, `main()` runs R2 (`risk_layer.exposure_aggregation.run_insurance_classification`) on the v7 test portfolio, `asset_class_forecast/v7_dataset/results/synthetic_training_v7_test.csv`. These are the same accounts R3 and R5 score. R2 runs into a temporary folder, so C3 reproduces from a clean checkout. Pass `--r2-classification <file>` to use an existing R2 output instead.
- R2 needs `QWRF_PSEUDONYM_KEY` for its `account_ref` column. The C3 files are aggregates, so they are identical whatever key is used.
- **Current coverage groups** (996 accounts): active 461, expiring 28, pending 61, no active cover 446 (295 uninsured and 151 expired). These match R3.

## C4 scenario set (`scenario_set_builder.py`)

The Cartesian product of the six weather and three insurance scenarios: 18 scenarios, weights are products of the component weights and sum to 1.

- The product assumes weather and insurance outcomes are independent (`independence_assumed = True`). In practice, delays and exclusions may rise after severe events.
- Columns both inputs share get `weather_` and `insurance_` prefixes instead of `_x`/`_y` suffixes.
- **Reduction:** exact duplicate-signature coalescing. Only rows with identical weather and insurance scenario IDs may be merged (weights summed). All 18 current combinations are distinct and kept.
- For weighted-sum QUBO objectives, scenarios change coefficients and add no qubits, so no scenario-count cap is applied. A cap would need its own justification if nonlinear worst-case or tail-risk terms are added.

## Outputs

- `forecast_samples_c1_v1.csv`
- `weather_scenarios_c2_v1.csv`
- `cyclone_severity_c2_v1.csv`
- `cyclone_exposure_c2_v1.csv`
- `insurance_scenarios_c3_v1.csv`
- `insurance_coverage_groups_c3_v1.csv`
- `scenario_set_v1.csv`

## Run (from the repository root)

```bash
python -m pytest scenario_engine/tests -v
python -m scenario_engine.forecast_sampler        # C1
python -m scenario_engine.scenario_set_builder    # C2 and C4
QWRF_PSEUDONYM_KEY='<secret, 16+ bytes>' python -m scenario_engine.insurance_scenarios   # C3
```
