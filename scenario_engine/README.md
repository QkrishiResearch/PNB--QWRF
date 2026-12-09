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

## C5 scenario re-scoring (`scenario_rescoring.py`, Issue #93)

Turns a C2 weather scenario into a scenario-adjusted stress probability `p_s` per account (roadmap §3.1), and `p_g_s` per district × crop for Problem A.

**Why not re-score M6 directly.** Re-scoring the #72 asset-class model on the C2 scenarios moves stress the wrong way. Holding everything else fixed, M6 lowers P(SMA 2 or NPA) as the kharif dry spell lengthens. Compared with the data generator's own weather rule, on the accounts that rule moves:

| Scenario | M6 re-scored directly: wrong direction | C5: wrong direction | C5: share of accounts up / down | C5: mean change in p |
|---|---|---|---|---|
| Dry kharif | 64% | **0%** | 57% / 0% | +0.8 pt |
| Heat stress | 38% | **0%** | 32% / 0% | +0.3 pt |
| Dry + heat | 76% | **0%** | 67% / 0% | +1.1 pt |
| Heavy rain / flood | 27% | 16% | 38% / 31% | +0.1 pt |

Flood moves both ways in the generator as well: more total rain lowers stress for rain-limited crops, and extreme rain raises it for others.

**Method:**
- **Directions** are read from the generator's crop-weather rules (`synthetic_training_config_v6.json`). Every crop gives a weather variable the same sign, and the code raises an error if two crops ever disagree:
  - less kharif rain or fewer rainy days → more stress;
  - more dry days, higher temperature, more hot days or more extreme rain → more stress;
  - a yield shortfall → more stress.
  
  These are assumptions built into the synthetic data, not proven agronomic effects.
- **A binary stress model** P(SMA 2 or NPA) is fitted on the v7 training years. It uses M6's features and M6's CV-selected XGBoost settings, plus monotonic constraints with those signs.
- **Scenario application:** a scenario pushes each dimension it names to at least its target, *in the target's direction*. Values already beyond the target are kept, and a missing value stays missing. That direction is not always more stressful: the flood scenario raises total kharif rain, which the generator treats as relief for rain-limited crops, so flood can lower `p` for some accounts, as it does in the generator.
- **`p_s = sigmoid(logit(p_M6) + logit(q(scenario)) − logit(q(observed)))`**, where `q` is the constrained model. The scenario's change is applied as a log-odds shift, so it is proportionate to each account's own M6 risk and stays inside (0, 1), even though the two models are calibrated differently. The baseline (and cyclone) scenarios reproduce M6's `p` exactly. Because R5's score is non-decreasing in `p`, no dry, heat or compound scenario can lower an account's R5 score.
- **Weather-to-yield link: none by default.** This matches the generator, where the yield anomaly is an independent input. `--yield-link-z` sets the yield anomaly to at most that value in stressed scenarios, as an explicit assumption.
  - With `−1.28` (a 10th-percentile shortfall), every stress scenario adds about **+22 points**, and dry, heat and flood become indistinguishable, because yield dominates the stress model.
  - Turning it on is a decision for the project owner and PNB.

**Limits:**
- **The effects are small.** The model can only learn weather from 13 districts × 3 training years, so scenario changes are about 1 point or less on average.
- **The constraints cost some fit:**

  | | Constrained | Unconstrained |
  |---|---|---|
  | Training CV log-loss | 0.653 | 0.621 |
  | Test AUC | 0.824 | 0.846 (M6's `p`: 0.850) |

  The data does not show the documented weather effects strongly at district-year level. The constrained model is used only for scenario *changes*; `p` itself stays M6's.
- **Version:** outputs depend on the xgboost version (recorded in the model JSON; generated with 3.4.1, the version #72's committed models came from).
- **Cyclone:** C2_CYCLONE has no anomaly dimensions (cyclone severity is in knots), so it leaves `p` unchanged here.

**Outputs:**
- `scenario_stress_by_account_c5_v1.csv`: non-identifying link columns, crop, district, `p_m6`, `p_s__<scenario>`, and `p_s__weighted` (the C2 design weights).
- `scenario_stress_by_group_c5_v1.csv`: district × crop `p_g`, and `p_g_s` per scenario and weighted.
- `scenario_stress_summary_c5_v1.csv`: per-scenario mean change and shares up and down. Against the generator, of the accounts it moves, three direction checks:
  - `direction_agreement_c5`: same direction, among accounts C5 also moves;
  - `unresponsive_c5`: share C5 leaves unchanged;
  - `wrong_direction_c5`: share moved the opposite way.
- `scenario_stress_m6_direct_check_c5_v1.csv`: the same checks for M6 re-scored directly, the evidence for the table above.
  - It needs the git-ignored `best_5class_model.joblib`, and is written only when that model reproduces the committed `p_stress_sma2_npa`. Otherwise it is left unchanged, never blanked.
- `scenario_stress_model_c5_v1.json`: constraints, CV and test metrics, yield-link setting, xgboost version.

**Safeguards:**
- `--yield-link-z` must be given its own `--outdir`; it cannot overwrite the default no-link outputs.
- The FE test matrix is checked against the portfolio row order (year, sanction amount, loan age, rate), because scenario changes are added by position.
- A portfolio crop without a generator rule stops the run with a clear error.

## Outputs

- `forecast_samples_c1_v1.csv`
- `weather_scenarios_c2_v1.csv`
- `cyclone_severity_c2_v1.csv`
- `cyclone_exposure_c2_v1.csv`
- `insurance_scenarios_c3_v1.csv`
- `insurance_coverage_groups_c3_v1.csv`
- `scenario_set_v1.csv`
- `scenario_stress_by_account_c5_v1.csv`, `scenario_stress_by_group_c5_v1.csv`, `scenario_stress_summary_c5_v1.csv`, `scenario_stress_m6_direct_check_c5_v1.csv`, `scenario_stress_model_c5_v1.json` (C5)

## Run (from the repository root)

```bash
python -m pytest scenario_engine/tests -v
python -m scenario_engine.forecast_sampler        # C1
python -m scenario_engine.scenario_set_builder    # C2 and C4
python -m scenario_engine.scenario_rescoring      # C5 (needs the #72 FE v1 matrices and M6 predictions)
QWRF_PSEUDONYM_KEY='<secret, 16+ bytes>' python -m scenario_engine.insurance_scenarios   # C3
```
