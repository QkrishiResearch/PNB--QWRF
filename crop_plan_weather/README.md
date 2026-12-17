# Crop-plan QAOA with weather scenarios (Problem B, weather variant, Issue #100)

> **ILLUSTRATIVE.** Yield risk under design weather scenarios only. Income, prices, costs and water are not modelled. For review by the branch manager and the agri loan officer: not advice to farmers, never a banking action, and no claim of quantum advantage.

This is a **separate variant** of `crop_plan/`. The original demonstration and its results are unchanged; this folder only imports its code (inputs, QUBO, QAOA, Quantum Art submission and scoring).

## What changes

The original plan minimises historical yield variability, which reflects weather only implicitly. This variant adds an explicit weather term built from the C2 weather scenarios (`scenario_engine/weather_scenarios_c2_v1.csv`):

```
E(x) = x'Σx             historical yield variability (as crop_plan)
     + λ · x'Mx          weather-scenario downside
     + μ · |x − h|²      closeness to the current crop mix
```

- **Same problem size:** 20 qubits (4 area blocks × 5 crops), the same one-hot penalty and the same circuits. The scenarios change only the coefficients, so they add no qubits.
- **`x'Mx`** is the weighted mean, over the scenarios, of the plan's **squared yield shortfall**. Squaring makes the severe scenarios count more, and gains in a good scenario do not offset losses.
- **`λ = weather_weight × trace(Σ) / trace(M)`.** `weather_weight = 1` (the default, fixed before any results) gives the two risk terms the same average size. `weather_weight = 0` reproduces `crop_plan` exactly (tested).

## How a weather scenario becomes a yield impact: historical analogues

For each scenario, the method finds the **10 past district-years whose kharif weather was closest to it** and averages the yields each crop actually had in them, relative to that crop's normal yield in the district.

- **Weather:** the five C2 dimensions (kharif rainfall, longest dry spell, 5-day extreme rain, maximum temperature and hot days, as anomaly z-scores) from `weather_feature_engineering/weather_stress_features_v1.csv`, one row per district-year: 65 district-years across 13 districts, 2015–2019.
- **Yield:** relative yield = yield ÷ the district-crop's 5-year mean, only for district-crops with a usable yield in every year (the `crop_plan` rule).
- **Downside** of crop *c* in scenario *s* = max(0, 1 − relative yield).
- **Why analogues and not a model:** a ridge regression of yield on the same five weather anomalies had **negative** leave-one-year-out skill for most crops. With so little data, observed outcomes are more honest than a fitted model.
- **No filling:** a crop seen in fewer than 5 of a scenario's analogues stops the run with an error. With 6 analogues, chickpea fails this check in the heavy-rain scenario, so the analogue sweep starts at 8.
- **Cyclone is excluded:** its severity is wind in knots, not an anomaly z-score, so it cannot be matched. The other five scenarios keep the C2 equal design weights, renormalised to 1/5 each.

### Scenario yields for Anantapuramu's crops (relative to normal, 10 analogues)

| Scenario | Groundnut | Chickpea | Pigeonpea | Cotton | Rice | Mean distance (z) |
|---|---|---|---|---|---|---|
| Baseline (normal weather) | 0.94 | 0.85 | 0.89 | 0.90 | 0.94 | 1.43 |
| **Dry kharif** | **0.83** | **0.73** | **0.67** | 0.89 | 0.97 | 1.55 |
| Heavy rain / flood | 1.17 | 1.22 | 0.99 | 1.12 | 0.99 | 2.03 |
| Heat stress | 1.03 | 1.03 | 1.04 | 0.94 | 0.97 | 1.68 |
| Compound dry + heat | 1.03 | 0.99 | 0.99 | 0.94 | 0.95 | **2.03** |

- **Dry kharif is the scenario that matters:** rainfed pulses and groundnut lose 17–33%, while rice (largely irrigated) barely moves.
- **Heavy rain helps the rainfed crops** in these years.
- **Compound dry + heat is not reliable:** no past district-year came close to it (mean distance 2.03 z), so its analogues are mostly ordinary years. Treat it as "no evidence", not as "no damage".
- **"Normal weather" analogues show 6–15% below-average yields.** This is noise from the small pool, not an effect.
- **Few independent events:** weather anomalies move together across districts in a year, so each scenario's analogues come from only 2–4 distinct years. Standard errors per cell are 0.02–0.16 (`std_error` column).

## Results (Anantapuramu, 20 qubits, Aer)

| Plan | Groundnut | Rice | Others | Dry-kharif shortfall | Worst scenario shortfall |
|---|---|---|---|---|---|
| Current mix | 71% | 4% | 25% | 18.2% | 18.2% |
| Historical-only optimum (`crop_plan`) | 75% | 25% | 0% | 13.4% | 13.4% |
| **Weather-aware optimum** | **75%** | **25%** | 0% | **13.4%** | **13.4%** |

- **The weather scenarios confirm the original plan rather than change it.** That plan already holds 25% rice, the crop least hurt by drought, and it cuts the dry-kharif shortfall from 18.2% to 13.4%.
- **Sensitivity:** the optimum stays the same from `weather_weight` 0 to 4 and for 8–16 analogues. Only at 8× does it move to 50% groundnut / 50% rice.
- **QAOA (XY mixer, p = 1):** the most likely plan is the optimum, P(optimum) = **22.4%** against 0.64% for a random valid plan; approximation ratio 0.93; every sample is a valid plan.
  - The weather term breaks the near-tie the original had between the optimum and "100% groundnut", so at p = 1 the optimum is now also the most frequent plan.
  - At p = 2 and p = 3, P(optimum) rises (24.6%, 26.4%) but "100% groundnut" becomes the most frequent plan.
- **The same limits as `crop_plan` apply:** the plan breaks the historical rice cap, and rice needs water the model does not see.

## How the plan does in each season (evaluation, not selection)

The plan is chosen **across all five scenarios together**, with their design weights. Crops are sown before the monsoon, so nobody knows which season is coming, and the design note (`final docs/PROBLEM_B_CROP_PLAN_DESIGN_NOTE.md`, Section 4) weights the plan across scenarios rather than building it for one. Each scenario is then used to **check** the plan, not to choose it.

`crop_plan_weather_season_performance_v1.csv` gives one row per plan and scenario. Each row has the plan's relative yield (gains and losses, 1.0 = normal), its shortfall below normal, the change against the current mix, and how strong the evidence is (mean analogue distance, number of distinct past years, largest standard error).

Shortfall below normal, Anantapuramu:

| Season | Current mix | Weather-aware optimum | Change | Distinct past years behind it |
|---|---|---|---|---|
| Normal (baseline) | 7.7% | 6.1% | −1.6 pts | 3 |
| **Dry kharif** | **18.2%** | **13.4%** | **−4.8 pts** | 2 |
| Heavy rain / flood | 0.2% | 0.3% | +0.1 pts | 4 |
| Heat stress | 0.5% | 0.8% | +0.3 pts | 3 |
| Compound dry + heat | 0.8% | 1.2% | +0.4 pts | 2 (no close analogue) |

- The plan's main gain is in a dry kharif. It gives up a fraction of a point in the other scenarios, because it holds less groundnut and chickpea, which do well in wet years.
- The baseline shortfall is analogue noise (see above), not an effect of normal weather.

**Forcing one scenario (diagnostic only).** `crop_plan_weather_forced_scenario_diagnostic_v1.csv` records the plan the optimiser would pick if all the weight sat on one scenario, with the same λ. It is labelled DIAGNOSTIC ONLY and is not a plan. In Anantapuramu every forced scenario gives the same plan as the weighted optimum (75% groundnut, 25% rice). With 4 area blocks of 25%, the plan is too coarse to react to one scenario here. A forced plan would still be built for weather that is not known at sowing, so it is not offered as an option.

## When only one crop is picked

With two or more crops, the QUBO balances them against each other. With one crop there is nothing to balance, so `single_crop.py` gives it land by a fixed rule on two observed numbers: its **worst year** in the district (relative yield, 1.0 = normal) and its **loss in bad weather** (mean shortfall over the four bad-weather scenarios, from the same analogues).

| Blocks of 25% | Rule |
|---|---|
| 4 (all the land) | worst year ≥ 80% of normal **and** bad-weather loss ≤ 10% |
| 2 | worst year ≥ 60% **and** bad-weather loss ≤ 15% |
| 1 | worst year ≥ 40% |
| 0 (don't grow) | otherwise, or fewer than 5 of the 10 analogues observe the crop (nothing is filled) |

Blocks not given are left unallotted for other crops. The thresholds are a stated design choice, not fitted, and still to be agreed with PNB. Anantapuramu: rice, finger millet and sugarcane get 4 blocks; maize 2; groundnut, chickpea, cotton, sunflower and pearl millet 1 (groundnut's worst year was 40% of normal); pigeonpea 0; castor, the sorghums and soyabean 0 (too few analogues). Across all 155 eligible district × crop pairs: 52 get 4 blocks, 37 get 2, 32 get 1 and 34 get none. The FinQrop dashboard's Crop plan page uses the same rule and gives the same result for all 155.

## Results on Quantum Art Montage-E (XY, p = 1, 776 shots)

| | Aer (exact) | Montage-E **ideal** (job 5b1d0d956db2) | Montage-E **emulator with noise model** (job e633fa2acd12) |
|---|---|---|---|
| Valid plans | 100% | 100% | **58.6%** |
| Shots giving the optimum (75% groundnut, 25% rice) | 22.4% | 24.9% | **13.0%** |
| Optimum among the valid shots | 22.4% | 24.9% | **22.2%** (random valid plan: 0.64%, so 35×) |
| Approximation ratio, valid shots (random valid plan: 0.685) | 0.93 | 0.929 | **0.922** |
| Most frequent plan is the optimum | yes | yes | **yes** |
| Best shot is the optimum | yes | yes | yes |

- **With the noise model, the optimum is still the most frequent plan,** and among the valid shots it appears about as often as in the noiseless run (22.2% against 24.9%). Hellinger fidelity of the valid-plan distribution, noisy against ideal: 0.93.
- **Noise breaks the one-crop-per-block rule in 41% of shots,** mostly in a single block (263 of 321 invalid shots). Invalid shots are easy to detect and are discarded.
- **Compared with the original `crop_plan` noisy Montage-E run** (optimum 14.4% of valid shots, not the most frequent plan): the weather term separates the optimum from "100% groundnut", so the noisy emulator picks it out more clearly. This is a property of this objective, not an improvement in the machine.
- **This shows the method and the Quantum Art path work. It is not a speed-up:** a laptop solves this instance exactly in milliseconds.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `crop_plan_weather_scenario_yields_v1.csv` | Scenario × crop relative yield, downside, analogue count, standard error, weight |
| `crop_plan_weather_analogues_v1.csv` | The analogue district-years of each scenario and their distance |
| `crop_plan_weather_candidates_v1.csv` | Current, historical-only, weather-aware and QAOA plans with their shortfall per scenario |
| `crop_plan_weather_qaoa_results_v1.csv` | QAOA quality per depth |
| `crop_plan_weather_sensitivity_v1.csv` | Optimum across `weather_weight` and the number of analogues |
| `crop_plan_weather_instance_v1.json` | Inputs, Σ, M, λ, scenarios used and excluded |
| `crop_plan_weather_season_performance_v1.csv` | Each plan's relative yield and shortfall in each scenario, the change against the current mix, and the strength of the evidence |
| `crop_plan_weather_forced_scenario_diagnostic_v1.csv` | DIAGNOSTIC ONLY: the plan if all weight sat on one scenario |
| `crop_plan_weather_single_crop_v1.csv` | One crop picked on its own, every eligible district × crop: worst year, loss in each bad season, blocks given (0, 1, 2 or 4) and the reason |
| `crop_plan_weather_validation_checks_v1.csv` | 20 checks (all pass): adds "optimised over every scenario", one season row per plan × scenario, season shortfall matching the candidates, and two single-crop checks |
| `quantum_art/` | Montage-E emulator runs: `crop_plan_weather_quantum_art_<backend>_<mixer>_p<p>[_ideal]_<job_id>_v1.csv` and raw counts (saved before scoring); `jobs/<job_id>.json` records each job's settings at submission, and `--qa-fetch` reads them. The two runs above were saved before job ids were added to the names. |

## Run (from the repository root, same environment as `crop_plan/requirements.txt`)

```bash
python -m pytest crop_plan_weather/tests -q
python -m crop_plan_weather.run_demo                       # Aer, about 2.5 minutes
python -m crop_plan_weather.run_demo --weather-weight 2    # stronger weather term

# Quantum Art (external service; token only from the environment, never committed)
export QART_API_KEY='<token from https://qaas.quantum-art.tech>'
python -m crop_plan_weather.run_demo --quantum-art Montage-E --qa-only --qa-ideal       # noiseless
python -m crop_plan_weather.run_demo --quantum-art Montage-E --qa-only                  # emulator with noise model, 776 shots
python -m crop_plan_weather.run_demo --quantum-art Montage-E --qa-fetch <JOB_ID>        # collect a queued job
```

## Limits

- The scenario weights are **design weights, not probabilities**, and 4 of the 5 used scenarios are stress cases, so the weather term is stress-weighted.
- The analogues pool all 13 districts. A crop's response elsewhere may differ from its response in Anantapuramu.
- Five years of data and 2–4 distinct years per scenario: the scenario yields are rough, observed associations, not causal effects or forecasts.
- Income, prices, water and the crop caps are not in the objective; the caps and the staple floor are only checked after the fact.
