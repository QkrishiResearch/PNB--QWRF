"""Active end-to-end temporal, horizon, and perturbation leakage audits for #49, #50, #51 (Issue #52)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
from typing import Any, Callable

import numpy as np
import pandas as pd

from forecast_validation.metrics import check_interval_integrity
from forecast_validation.splitter import LeakageError, audit_prediction_splits

FORBIDDEN_LEAKY_PREFIXES = ("loy_", "loyo_")


def _perturb_future_and_targets(
    df: pd.DataFrame,
    test_year: int,
    target_cols: tuple[str, ...] = (
        "area_1000_ha",
        "production_1000_tons",
        "yield_kg_per_ha",
        "yield_anomaly_kg_per_ha",
    ),
    perturbation_value: float = 99999.0,
) -> pd.DataFrame:
    """Corrupt all numeric columns for year > test_year AND target outcomes at year == test_year."""
    df_p = df.copy()
    future_mask = df_p["year"] > test_year
    test_mask = df_p["year"] == test_year

    num_cols = [
        c for c in df_p.columns
        if (pd.api.types.is_float_dtype(df_p[c]) or pd.api.types.is_integer_dtype(df_p[c]))
        and not pd.api.types.is_bool_dtype(df_p[c])
        and c not in {"year", "district_code"}
    ]
    for col in num_cols:
        val = int(perturbation_value) if pd.api.types.is_integer_dtype(df_p[col]) else perturbation_value
        df_p.loc[future_mask, col] = val

    for col in target_cols:
        if col in df_p.columns:
            val = int(perturbation_value) if pd.api.types.is_integer_dtype(df_p[col]) else perturbation_value
            df_p.loc[test_mask, col] = val

    return df_p


def verify_no_forbidden_features(
    features: list[str],
    forbidden_prefixes: tuple[str, ...] = FORBIDDEN_LEAKY_PREFIXES,
    context: str = "feature_set",
) -> None:
    """Raise LeakageError if any feature uses forbidden full-period / LOO prefixes."""
    bad = [f for f in features if any(f.startswith(pfx) for pfx in forbidden_prefixes)]
    if bad:
        raise LeakageError(
            f"{context}: detected forbidden leaky features {bad}",
            violations=len(bad),
            items_checked=len(features),
        )


def verify_horizon_prefixes(
    features: list[str],
    allowed_prefixes: tuple[str, ...],
    context: str = "horizon_check",
) -> None:
    """Raise LeakageError if any selected weather feature violates the operational horizon."""
    bad = [f for f in features if not any(f.startswith(pfx) for pfx in allowed_prefixes)]
    if bad:
        raise LeakageError(
            f"{context}: weather features {bad} violate allowed prefixes {allowed_prefixes}",
            violations=len(bad),
            items_checked=len(features),
        )


def assert_feature_selection_train_only(
    selector_fn: Callable[[pd.DataFrame], list[str]],
    df_full: pd.DataFrame,
    test_year: int,
    context: str = "feature_selection",
) -> list[str]:
    """Verify selector_fn produces identical features when test targets and future rows are corrupted."""
    selected_clean = selector_fn(df_full)
    df_perturbed = _perturb_future_and_targets(df_full, test_year=test_year)
    selected_perturbed = selector_fn(df_perturbed)
    if selected_clean != selected_perturbed:
        raise LeakageError(
            f"{context}: feature selection leaked test/future data (year >= {test_year})! "
            f"clean={selected_clean} vs perturbed={selected_perturbed}"
        )
    return selected_clean


def assert_scaler_train_only(
    scaler_fn: Callable[[pd.DataFrame], np.ndarray],
    df_full: pd.DataFrame,
    test_year: int,
    context: str = "scaler",
    atol: float = 1e-12,
) -> np.ndarray:
    """Verify fitted scaler outputs do not change when test targets and future rows are corrupted."""
    params_clean = np.asarray(scaler_fn(df_full), dtype=float)
    df_perturbed = _perturb_future_and_targets(df_full, test_year=test_year)
    params_perturbed = np.asarray(scaler_fn(df_perturbed), dtype=float)
    if params_clean.shape != params_perturbed.shape or not np.allclose(
        params_clean, params_perturbed, atol=atol, equal_nan=True
    ):
        raise LeakageError(
            f"{context}: scaler parameters changed when year >= {test_year} was perturbed!"
        )
    return params_clean


def assert_normal_estimation_train_only(
    normal_fn: Callable[[pd.DataFrame], dict[Any, float]],
    df_full: pd.DataFrame,
    test_year: int,
    context: str = "historical_normals",
    atol: float = 1e-12,
) -> dict[Any, float]:
    """Verify climatology / baseline normals do not change when test targets and future rows are corrupted."""
    clean = normal_fn(df_full)
    df_perturbed = _perturb_future_and_targets(df_full, test_year=test_year)
    perturbed = normal_fn(df_perturbed)
    if set(clean.keys()) != set(perturbed.keys()):
        raise LeakageError(f"{context}: normal keys changed under future perturbation!")
    for key in clean:
        v1, v2 = clean[key], perturbed[key]
        if (np.isnan(v1) != np.isnan(v2)) or (not np.isnan(v1) and abs(v1 - v2) > atol):
            raise LeakageError(
                f"{context}: historical normal for {key} changed ({v1} -> {v2}) under year >= {test_year} perturbation!"
            )
    return clean


def _record_audit_check(
    forecaster: str,
    check_name: str,
    fn: Callable[[], tuple[int, str]],
) -> dict[str, Any]:
    """Run an audit check dynamically without hardcoding pass/fail status."""
    try:
        items_checked, details = fn()
        return {
            "forecaster": forecaster,
            "check": check_name,
            "items_checked": int(items_checked),
            "violations": 0,
            "passed": True,
            "details": details,
        }
    except (LeakageError, ValueError, AssertionError) as exc:
        n_viol = int(getattr(exc, "violations", 1))
        n_items = int(getattr(exc, "items_checked", 0))
        return {
            "forecaster": forecaster,
            "check": check_name,
            "items_checked": n_items,
            "violations": n_viol,
            "passed": False,
            "details": str(exc),
        }


def audit_all_forecaster_leakage(repo_root: Path) -> pd.DataFrame:
    """Run real end-to-end split, horizon, perturbation, and integrity audits across #49, #50, #51."""
    from area_forecast.build_area_forecast import (
        PURE_LAG_COLS,
        RICH_LAG_COLS,
        engineer_causal_lag_features,
        run_area_forecast,
    )
    from yield_forecast.issue_51_production_forecast import compute_production_forecast
    from yield_forecast.train_forecast import CatBoostRegressor, run_training_pipeline

    ml_path = repo_root / "ml_ready_dataset" / "ml_ready_dataset_v1.csv"
    ml_df = pd.read_csv(ml_path)
    cal_path = repo_root / "crop_calendar" / "crop_calendar_v1.csv"

    area_df = pd.read_csv(repo_root / "area_forecast" / "area_forecast_v1.csv")
    area_folds_df = pd.read_csv(repo_root / "area_forecast" / "area_forecast_fold_metrics_v1.csv")
    area_cfg_path = repo_root / "area_forecast" / "model_config.json"
    with open(area_cfg_path, "r", encoding="utf-8") as f:
        area_cfg = json.load(f)

    yield_df = pd.read_csv(repo_root / "yield_forecast" / "results" / "predictions_forward_chaining_v1.csv")
    yield_folds_df = pd.read_csv(repo_root / "yield_forecast" / "results" / "fold_evaluation_metrics_v1.csv")
    yield_cfg_path = repo_root / "yield_forecast" / "models" / "model_config.json"
    with open(yield_cfg_path, "r", encoding="utf-8") as f:
        yield_cfg = json.load(f)

    prod_path = repo_root / "yield_forecast" / "results" / "production_forecast_v1.csv"
    records: list[dict[str, Any]] = []

    # --- 1. Prediction Split Audits (recorded dynamically) ---
    area_fold_map = {
        int(row["fold"]): [int(y) for y in row["train_years"]]
        for row in area_cfg["validation"]["folds"]
    }
    records.append(_record_audit_check(
        "Issue_49_Area", "forward_chaining_split_audit",
        lambda: (
            audit_prediction_splits(area_df, "Issue_49_Area", year_col="year", train_years_col=None, fold_train_map=area_fold_map)["rows_checked"],
            f"All {len(area_df)} rows satisfy train_years < year",
        ),
    ))
    records.append(_record_audit_check(
        "Issue_50_Yield", "forward_chaining_split_audit",
        lambda: (
            audit_prediction_splits(yield_df, "Issue_50_Yield", year_col="test_year", train_years_col="train_years")["rows_checked"],
            f"All {len(yield_df)} rows satisfy train_years < test_year",
        ),
    ))
    if prod_path.exists():
        prod_df = pd.read_csv(prod_path)
        records.append(_record_audit_check(
            "Issue_51_Production", "forward_chaining_split_audit",
            lambda: (
                audit_prediction_splits(prod_df, "Issue_51_Production", year_col="year", train_years_col="train_years")["rows_checked"],
                f"All {len(prod_df)} rows satisfy train_years < year",
            ),
        ))

    # --- 2. Actual Selected Features & Operational Horizon Audits ---
    def _check_area_features() -> tuple[int, str]:
        verify_no_forbidden_features(list(PURE_LAG_COLS) + list(RICH_LAG_COLS), context="Issue_49_LagCols")
        checked = 0
        for _, row in area_folds_df.iterrows():
            sel = [s for s in str(row["selected_weather_features"]).split(";") if s and s != "nan"]
            verify_no_forbidden_features(sel, context="Issue_49_SelectedWeather")
            verify_horizon_prefixes(sel, ("wact__rabi_prev__",), context="Issue_49_PreSowing")
            checked += 1
        return checked, f"Audited actual selected features across {checked} fold-model rows; strictly wact__rabi_prev__*"

    records.append(_record_audit_check("Issue_49_Area", "actual_selected_features_and_horizon", _check_area_features))

    def _check_yield_features() -> tuple[int, str]:
        checked = 0
        for _, row in yield_folds_df.iterrows():
            sel = [s for s in str(row["selected_features"]).split(";") if s and s != "nan"]
            verify_no_forbidden_features(
                sel,
                forbidden_prefixes=FORBIDDEN_LEAKY_PREFIXES + ("area_", "production_", "yield_"),
                context="Issue_50_SelectedWeather",
            )
            verify_horizon_prefixes(sel, ("wanom__",), context="Issue_50_AnomalyHorizon")
            checked += 1
        return checked, f"Audited actual selected features across {checked} fold-model rows; strictly wanom__*, zero loyo/loy features"

    records.append(_record_audit_check("Issue_50_Yield", "actual_selected_features_and_horizon", _check_yield_features))

    # --- 3. Real End-to-End Pipeline Perturbation Audits (Zero Shadow Copies!) ---
    ml_pert = _perturb_future_and_targets(ml_df, test_year=2018)

    def _check_real_area_e2e() -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pert_csv = tmp / "ml_pert.csv"
            ml_pert.to_csv(pert_csv, index=False)

            f1_cfg = dict(area_cfg)
            f1_cfg["validation"] = {
                "method": "forward_chaining",
                "mode": "explicit",
                "folds": [area_cfg["validation"]["folds"][0]],
            }
            cfg_p = tmp / "area_cfg_f1.json"
            cfg_p.write_text(json.dumps(f1_cfg), encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                f_clean, _, fm_clean, _, _ = run_area_forecast(ml_path, cal_path, cfg_p, tmp / "clean")
                f_pert, _, fm_pert, _, _ = run_area_forecast(pert_csv, cal_path, cfg_p, tmp / "pert")

            pred_cols = [c for c in f_clean.columns if c.startswith("pred_") or c == "crop_scale"]
            pd.testing.assert_frame_equal(f_clean[pred_cols], f_pert[pred_cols], atol=1e-10)
            pd.testing.assert_series_equal(
                fm_clean["selected_weather_features"], fm_pert["selected_weather_features"]
            )
            pd.testing.assert_series_equal(fm_clean["best_params"], fm_pert["best_params"])
            return len(f_clean), f"Real run_area_forecast() Fold-1 predictions ({len(f_clean)} rows x 7 models), crop_scale, best_params, and weather selection invariant under 2018-target + 2019 perturbation"

    records.append(_record_audit_check("Issue_49_Area", "real_pipeline_perturbation_invariance", _check_real_area_e2e))

    def _check_real_yield_e2e() -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pert_csv = tmp / "ml_pert.csv"
            ml_pert.to_csv(pert_csv, index=False)

            f1_cfg = dict(yield_cfg)
            f1_cfg["validation"] = {
                "mode": "explicit",
                "folds": [{"fold": 1, "train_years": [2015, 2016, 2017], "test_year": 2018}],
            }
            cfg_p = tmp / "yield_cfg_f1.json"
            cfg_p.write_text(json.dumps(f1_cfg), encoding="utf-8")

            if CatBoostRegressor is None:
                raise ImportError("catboost is required for reproducible Issue #52 validation audits")
            with contextlib.redirect_stdout(io.StringIO()):
                out_clean = run_training_pipeline(str(ml_path), str(cfg_p), str(tmp / "clean"))
                out_pert = run_training_pipeline(str(pert_csv), str(cfg_p), str(tmp / "pert"))

            pc = out_clean["predictions"].sort_values(["district_code", "crop", "model"]).reset_index(drop=True)
            pp = out_pert["predictions"].sort_values(["district_code", "crop", "model"]).reset_index(drop=True)
            check_cols = ["predicted_yield_anomaly", "pi_lower_80", "pi_upper_80", "pi_lower_80_in_sample", "pi_upper_80_in_sample"]
            pd.testing.assert_frame_equal(pc[check_cols], pp[check_cols], atol=1e-10)
            pd.testing.assert_series_equal(
                out_clean["fold_metrics"]["selected_features"],
                out_pert["fold_metrics"]["selected_features"],
            )
            models_run = int(pc["model"].nunique())
            return len(pc), f"Real run_training_pipeline() Fold-1 ({len(pc)} rows across {models_run} models), OOF conformal intervals, and weather selection invariant under 2018-target + 2019 perturbation"

    records.append(_record_audit_check("Issue_50_Yield", "real_pipeline_perturbation_invariance", _check_real_yield_e2e))

    if prod_path.exists():
        prod_df = pd.read_csv(prod_path)

        def _check_real_prod_e2e_and_integrity() -> tuple[int, str]:
            # Check production unit identity & scenario range integrity across committed output
            valid_ay = prod_df.dropna(subset=["predicted_area_1000_ha", "predicted_yield_kg_per_ha"])
            calc = valid_ay["predicted_area_1000_ha"] * valid_ay["predicted_yield_kg_per_ha"] / 1000.0
            unit_diffs = (valid_ay["predicted_production_1000_tons"] - calc).abs()
            bad_unit = int((unit_diffs > 1e-6).sum())
            if bad_unit > 0:
                raise LeakageError(
                    f"Issue_51 unit identity violated: {bad_unit} rows, max_diff={float(unit_diffs.max())}",
                    violations=bad_unit,
                    items_checked=len(valid_ay),
                )

            integ = check_interval_integrity(
                prod_df["predicted_production_1000_tons"].values,
                prod_df["production_scenario_range_low_1000_tons"].values,
                prod_df["production_scenario_range_high_1000_tons"].values,
            )
            if not integ["intervals_valid"]:
                bad_int = max(1, integ["n_inverted"] + integ["n_point_outside"])
                raise LeakageError(
                    f"Issue_51 scenario range integrity failed: {integ}",
                    violations=bad_int,
                    items_checked=len(prod_df),
                )

            # Run real compute_production_forecast with 2019 corrupted across ml_df, yield_df, and area_df
            ml_2019_pert = _perturb_future_and_targets(ml_df, test_year=2019)
            yield_2019_pert = yield_df.copy()
            y19_mask = yield_2019_pert["test_year"] == 2019
            for col in ["predicted_yield_anomaly", "pi_lower_80", "pi_upper_80", "actual_yield_anomaly"]:
                if col in yield_2019_pert.columns:
                    yield_2019_pert.loc[y19_mask, col] = 99999.0

            area_2019_pert = area_df.copy()
            a19_mask = area_2019_pert["year"] == 2019
            for col in area_2019_pert.columns:
                if col.startswith("pred_") or col.endswith("_pi_low") or col.endswith("_pi_high"):
                    area_2019_pert.loc[a19_mask, col] = 99999.0

            anom_path = repo_root / "yield_feature_engineering" / "yield_anomalies_forward_chaining_v1.csv"
            anom_df = pd.read_csv(anom_path) if anom_path.exists() else None
            with contextlib.redirect_stdout(io.StringIO()):
                p_clean, _ = compute_production_forecast(yield_df.copy(), ml_df, anom_df, area_df=area_df.copy())
                p_pert, _ = compute_production_forecast(yield_2019_pert, ml_2019_pert, anom_df, area_df=area_2019_pert)

            c18 = p_clean[p_clean["year"] == 2018].sort_values(["district_code", "crop", "model"]).reset_index(drop=True)
            p18 = p_pert[p_pert["year"] == 2018].sort_values(["district_code", "crop", "model"]).reset_index(drop=True)
            check_cols = [
                "baseline_mean_kg_per_ha", "predicted_yield_kg_per_ha",
                "predicted_area_1000_ha", "predicted_production_1000_tons",
                "production_scenario_range_low_1000_tons", "production_scenario_range_high_1000_tons",
            ]
            pd.testing.assert_frame_equal(c18[check_cols], p18[check_cols], atol=1e-10)
            return len(prod_df), f"Real compute_production_forecast() 2018 rows ({len(c18)}) invariant to 2019 perturbation across ml_df/yield_df/area_df; unit identity & interval ordering valid across all {len(prod_df)} rows"

        records.append(_record_audit_check("Issue_51_Production", "real_pipeline_perturbation_and_integrity", _check_real_prod_e2e_and_integrity))

    # --- 4. Zero Silent Imputation Check ---
    def _check_no_silent_imputation() -> tuple[int, str]:
        eng = engineer_causal_lag_features(ml_df)
        n_checked = int(ml_df["year"].isin([2015, 2016]).sum())
        bad_lag1 = int(eng[eng["year"] == 2015]["lag_area_1"].notna().sum())
        if bad_lag1 > 0:
            raise LeakageError("2015 lag_area_1 is not all NaN (silent imputation detected)", violations=bad_lag1, items_checked=n_checked)
        bad_lag2 = int(eng[eng["year"] == 2016]["lag_area_2"].notna().sum())
        if bad_lag2 > 0:
            raise LeakageError("2016 lag_area_2 is not all NaN (silent imputation detected)", violations=bad_lag2, items_checked=n_checked)
        bad_anom = int(ml_df[ml_df["year"].isin([2015, 2016])]["yield_anomaly_kg_per_ha"].notna().sum())
        if bad_anom > 0:
            raise LeakageError("2015-2016 yield_anomaly_kg_per_ha is not all NaN", violations=bad_anom, items_checked=n_checked)
        return n_checked, f"Verified early-history lags and 2015-2016 yield anomalies stay NaN across {n_checked} rows (zero silent imputation)"

    records.append(_record_audit_check("Issue_7_and_Forecasters", "zero_silent_imputation", _check_no_silent_imputation))

    return pd.DataFrame(records)
