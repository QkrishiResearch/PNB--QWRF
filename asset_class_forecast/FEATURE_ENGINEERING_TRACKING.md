# Issue #72 — Feature Engineering Tracking (`v1` vs. `v2` on `v6` Dataset)

> **Update:** this document describes the feature-engineering design as first run on the v6 dataset. The pipeline now runs both versions on **v7** (`run_all.py`), and `balance outstanding` with its derivatives (`log_balance`, `utilisation`) is excluded by rule instead of being left to redundancy pruning. Feature counts and tables below are from the v6 run; see `feature_engineering_v*/tables/` and the benchmark report for current results.

Both feature engineering iterations operate strictly on **`v6`** (`2015–2017` train = `10,004` rows; `2018–2019` test = `996` rows), fitting all scalers, encoders, redundancy drops, and selection probes on **`TRAIN` years only**. `v1` is preserved untouched in `issue_72/feature_engineering_v1/`.

---

## 1. Side-by-Side Comparison (`feature_engineering_v1` vs. `feature_engineering_v2`)

| Aspect | `feature_engineering_v1` (Original Baseline) | `feature_engineering_v2` (Planned Update) | Reason for Update |
|---|---|---|---|
| **Location** | `issue_72/feature_engineering_v1/` | `issue_72/feature_engineering_v2/` | Preserves `v1` untouched for direct benchmarking |
| **Excluded Columns** | `24` columns (constants, IDs, `days_past_due`, `overdue amount`, `npa_flag`, `snapshot_year`, `district_code`/`name`, raw dates) | Identical `24` columns | Zero target/ID/district-year memorisation leakage |
| **Tree Features (`X_tree`)** | `15` features | **`18` features** (`+ins_expired`, `+ins_pending`, `+dry_spell_kharif`) | Captures expired/pending policy risk & drought spell length |
| **Linear Matrix (`X_linear`)** | `28` columns (raw `sanction amount` z-scored) | **`31` columns** (`log_sanction` z-scored + new flags) | Reduces right-skew (`0.73`) & aligns with log-scale credit term |
| **Insurance Features** | `insured`, `ins_active`, `ins_days_to_expiry` | `insured`, `ins_active`, **`ins_expired`**, **`ins_pending`**, `ins_days_to_expiry` | Separates all `4` policy states (`Active`, `Expired`, `Pending`, `Not Insured`) cleanly |
| **Weather Composites (`wx_comp`)** | `heat_idx_kharif`, `wet_extreme_kharif`, `ne_heat_idx`, `crop_win_rain_z`, `crop_win_tmax_z` | Same `5` + **`dry_spell_kharif`** (`wx_kharif__longest_dry_z`); **`chickpea`** `crop_win_rain_z` aligned to `wx_kharif__rain_sum_z` | Restores consecutive dry-day drought signal & matches `v6` chickpea pre-sowing moisture rule |
| **Redundancy Drops (`\|ρ\| >= 0.90`)** | `balance outstanding`, `rain_deficit_kharif` | `balance outstanding`, `rain_deficit_kharif` | Prevents collinearity (`ρ = 0.92` and `ρ = -0.91`) |
| **Selection Probe** | Throttled `HGB(max_iter=40, max_depth=2, l2=10, min_samples_leaf=200)` | Un-throttled `HGB(max_iter=100, max_depth=4, l2=2.0, min_samples_leaf=40)` + `LogisticRegression` audit | Eliminates probe underfitting & tests linear/tree assumptions honestly |

---

## 2. Verified `TRAIN` LOYO Comparison (`2015–2017`, Same Un-Throttled Probes)

Recorded in `issue_72/feature_engineering_v2/tables/v1_vs_v2_loyo_comparison.csv`:

| Version | Features | `HGB` Accuracy | `HGB` Macro-F1 | `HGB` Log-Loss | `LogReg` Accuracy | `LogReg` Log-Loss |
|---|---:|---:|---:|---:|---:|---:|
| **`feature_engineering_v1`** | `15` | `0.3374` | `0.2592` | `1.9107` | `0.2810` | `4.9598` |
| **`feature_engineering_v2`** | `18` | **`0.3623`** | `0.2557` | **`1.8903`** | `0.2772` | `6.9759` |

### Key Takeaways from `v2` Ablations (`tables/block_ablation_final_set.csv`)
- **`v2` improves tree accuracy (`0.3374 → 0.3623`, `+2.49 pp`) and log-loss (`1.9107 → 1.8903`)** under identical `2015–2017` LOYO folds.
- **Strongest blocks:** `yield_anomaly_zscore` (`+0.1986` log-loss impact when dropped) and **`ins_eng` (`+0.0318` log-loss impact, up from `+0.0207` in `v1`)** confirming the added value of explicit `ins_expired` / `ins_pending` flags.
- **Geography (`circle`):** Dropping `circle` worsens `HGB` log-loss by `+0.0176`, so `circle` is retained alongside `climate_zone`.
- **Linear probe note:** Unregularized `LogisticRegression(C=1.0)` overfits the `26` district-year points per LOYO fold (`log-loss 4.96–6.98`); during Issue #72 model benchmarking we should tune strong `L2` regularization (`C = 0.01–0.1`) for linear/ordinal baselines.

---

## 3. Deliverables Generated in `issue_72/feature_engineering_v2/`
- Script: `fe_v6_v2.py`
- Matrices: `transformed_train_linear.csv` (`31` features), `transformed_test_linear.csv`, `transformed_train_tree.csv` (`18` features), `transformed_test_tree.csv`
- Pipeline & Specs: `feature_pipeline_v2.joblib`, `feature_catalogue.csv`, `transformation_spec.csv`
- Audit Tables (`tables/`): `v1_vs_v2_loyo_comparison.csv`, `selection_steps_loyo.csv`, `block_ablation_final_set.csv`, `permutation_importance_final_loyo.csv`, `redundancy_pairs_abs_ge_0.7.csv`, `redundancy_drop_effect.csv`
