"""
Automated test suite for Issue #52: Shared Time-Aware Validation Harness.

Uses unittest.TestCase so it executes cleanly under both pytest (CI / run_tests.py)
and python -m unittest (.venv without pytest installed).

Covers:
  1. Forward-chaining splitter modes & invalid/leaking split rejection
  2. Deliberate leakage detection in splits, feature selection, scalers, normals, and horizons
  3. Upstream forecaster audits (#49, #50, #51) passing zero-leakage checks
  4. Standardized metric accuracy, interval integrity checks, and zero silent imputation
  5. Per-crop sample-size flags derived dynamically from Issue #7
  6. One-command report reproducibility in a temporary directory
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from area_forecast.build_area_forecast import (
    PURE_LAG_COLS,
    engineer_causal_lag_features,
    fit_crop_scales as fit_area_crop_scales,
    select_features_in_fold as select_area_features,
)
from forecast_validation.leakage_checks import (
    _record_audit_check,
    assert_feature_selection_train_only,
    assert_normal_estimation_train_only,
    assert_scaler_train_only,
    audit_all_forecaster_leakage,
    verify_horizon_prefixes,
    verify_no_forbidden_features,
)
from yield_forecast.train_forecast import fit_crop_scales
from forecast_validation.metrics import (
    check_interval_integrity,
    compute_interval_coverage,
    compute_mae,
    compute_rmse,
    compute_skill_pct,
    evaluate_all_forecasters,
)
from forecast_validation.sample_flags import compute_crop_sample_flags
from forecast_validation.splitter import (
    LeakageError,
    audit_prediction_splits,
    generate_folds,
    validate_folds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_READY_PATH = REPO_ROOT / "ml_ready_dataset" / "ml_ready_dataset_v1.csv"


class TestForecastValidation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ml_df = pd.read_csv(ML_READY_PATH)

    def test_forward_chaining_splitter_modes(self):
        all_years = sorted(self.ml_df["year"].unique().tolist())
        years_with_targets = [2017, 2018, 2019]

        exp_folds = generate_folds(
            {"mode": "expanding", "min_train_years_with_targets": 1},
            years_with_targets,
            all_years,
        )
        self.assertEqual(len(exp_folds), 2)
        self.assertEqual(exp_folds[0]["train_years"], [2015, 2016, 2017])
        self.assertEqual(exp_folds[0]["test_year"], 2018)
        self.assertEqual(exp_folds[1]["train_years"], [2015, 2016, 2017, 2018])
        self.assertEqual(exp_folds[1]["test_year"], 2019)

        fix_folds = generate_folds(
            {"mode": "fixed_origin", "train_end_year": 2017},
            years_with_targets,
            all_years,
        )
        self.assertEqual(len(fix_folds), 2)
        self.assertEqual(fix_folds[0]["train_years"], [2015, 2016, 2017])
        self.assertEqual(fix_folds[1]["train_years"], [2015, 2016, 2017])

        df_eval = self.ml_df[self.ml_df["yield_anomaly_kg_per_ha"].notna()]
        summary = validate_folds(fix_folds, df_eval, year_col="year")
        self.assertEqual([s["test_year"] for s in summary], [2018, 2019])

    def test_deliberate_leakage_detected_in_splitter_and_predictions(self):
        df_eval = self.ml_df[self.ml_df["yield_anomaly_kg_per_ha"].notna()]

        leaking_fold = [{"fold": 1, "train_years": [2016, 2017, 2018], "test_year": 2018}]
        with self.assertRaises(LeakageError):
            validate_folds(leaking_fold, df_eval, year_col="year")

        dup_folds = [
            {"fold": 1, "train_years": [2016, 2017], "test_year": 2018},
            {"fold": 2, "train_years": [2016, 2017], "test_year": 2018},
        ]
        with self.assertRaises(LeakageError):
            validate_folds(dup_folds, df_eval, year_col="year")

        bad_preds = pd.DataFrame({"year": [2018, 2019], "train_years": ["2016;2018", "2016;2017"]})
        with self.assertRaises(LeakageError):
            audit_prediction_splits(bad_preds, "DeliberateLeakPreds", year_col="year", train_years_col="train_years")

    def test_deliberate_leakage_detected_in_feature_selection(self):
        w_cols = [c for c in self.ml_df.columns if c.startswith("wact__rabi_prev__")]

        def leaky_selector(df_in: pd.DataFrame) -> list[str]:
            # DELIBERATE BUG: includes year == 2018 when selecting features for test_year=2018
            eng = engineer_causal_lag_features(df_in)
            tr_leaky = eng[eng["year"].isin([2016, 2017, 2018])]
            avail = [c for c in w_cols if tr_leaky[c].notna().all()]
            return select_area_features(tr_leaky, avail, "area_log_delta", max_features=4, max_collinearity=0.80)

        with self.assertRaises(LeakageError):
            assert_feature_selection_train_only(leaky_selector, self.ml_df, test_year=2018, context="DeliberateLeakySelector")

    def test_deliberate_leakage_detected_in_scaler_and_normals(self):
        def leaky_scaler(df_in: pd.DataFrame) -> np.ndarray:
            # DELIBERATE BUG: fits StandardScaler & crop scales across all years including test_year=2018
            eng = engineer_causal_lag_features(df_in)
            tr_leaky = eng[eng["year"] >= 2016]
            sc = StandardScaler().fit(tr_leaky[PURE_LAG_COLS])
            scales, _ = fit_area_crop_scales(tr_leaky, "area_delta")
            return np.concatenate([sc.mean_, sc.scale_, [scales[k] for k in sorted(scales)]])

        with self.assertRaises(LeakageError):
            assert_scaler_train_only(leaky_scaler, self.ml_df, test_year=2018, context="DeliberateLeakyScaler")

        def leaky_normals(df_in: pd.DataFrame) -> dict[str, float]:
            # DELIBERATE BUG: computes crop std across all years including 2018 & 2019
            valid = df_in[df_in["yield_anomaly_kg_per_ha"].notna()]
            scales, _ = fit_crop_scales(valid, "yield_anomaly_kg_per_ha")
            return scales

        with self.assertRaises(LeakageError):
            assert_normal_estimation_train_only(leaky_normals, self.ml_df, test_year=2018, context="DeliberateLeakyNormals")

    def test_deliberate_forbidden_features_and_horizon_detected(self):
        with self.assertRaises(LeakageError):
            verify_no_forbidden_features(["wact__rabi_prev__rainy_days", "loy_precip_mean"], context="LeakyPrefixTest")

        with self.assertRaises(LeakageError):
            verify_horizon_prefixes(
                ["wact__rabi_prev__rainy_days", "wanom__annual_cal__rainy_days"],
                allowed_prefixes=("wact__rabi_prev__",),
                context="PreSowingHorizonLeak",
            )

    def test_merged_forecasters_pass_all_leakage_audits(self):
        audit_df = audit_all_forecaster_leakage(REPO_ROOT)
        self.assertFalse(audit_df.empty)
        self.assertTrue(bool(audit_df["passed"].all()), f"Failed checks:\n{audit_df[~audit_df['passed']]}")
        self.assertTrue(bool((audit_df["violations"] == 0).all()))
        audited_forecasters = set(audit_df["forecaster"].unique())
        self.assertTrue(
            {"Issue_49_Area", "Issue_50_Yield", "Issue_51_Production", "Issue_7_and_Forecasters"}.issubset(audited_forecasters)
        )

    def test_audit_records_failure_row_on_deliberate_leakage(self):
        def failing_audit():
            raise LeakageError("Simulated pipeline leak under future perturbation")

        row = _record_audit_check("Simulated_Forecaster", "simulated_leak_check", failing_audit)
        self.assertFalse(row["passed"])
        self.assertEqual(row["violations"], 1)
        self.assertIn("Simulated pipeline leak", row["details"])

        # Multi-row leakage propagates exact violations & items_checked counts
        multi_bad = pd.DataFrame({
            "year": [2018, 2018, 2019],
            "train_years": ["2017;2018", "2018", "2016;2017"],
        })
        multi_row = _record_audit_check(
            "Simulated_Multi",
            "multi_row_leak",
            lambda: (audit_prediction_splits(multi_bad, "Simulated_Multi")["rows_checked"], "ok"),
        )
        self.assertFalse(multi_row["passed"])
        self.assertEqual(multi_row["violations"], 2)
        self.assertEqual(multi_row["items_checked"], 3)

    def test_shared_splitter_is_actually_imported_by_forecasters(self):
        import area_forecast.build_area_forecast as af_mod
        import yield_forecast.folds as yf_folds
        import yield_forecast.issue_51_production_forecast as p51_mod

        self.assertIs(af_mod.generate_folds, generate_folds)
        self.assertIs(af_mod.validate_folds, validate_folds)
        self.assertIs(yf_folds.generate_folds, generate_folds)
        self.assertIs(yf_folds.validate_folds, validate_folds)
        self.assertIs(p51_mod.audit_prediction_splits, audit_prediction_splits)

    def test_metrics_and_interval_integrity_checks(self):
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 30.0])
        self.assertAlmostEqual(compute_mae(y_true, y_pred), 4.0 / 3.0)
        self.assertAlmostEqual(compute_rmse(y_true, y_pred), float(np.sqrt(8.0 / 3.0)))
        self.assertAlmostEqual(compute_skill_pct(1.0, 2.0), 50.0)

        # Valid intervals + NaN preservation (never silently treated as covered or 0)
        lo = np.array([8.0, 15.0, np.nan])
        hi = np.array([15.0, 22.0, np.nan])
        integ = check_interval_integrity(y_pred, lo, hi)
        self.assertTrue(integ["intervals_valid"])
        self.assertEqual(integ["n_valid"], 2)
        self.assertAlmostEqual(compute_interval_coverage(y_true, lo, hi), 1.0)

        # Inverted interval detection
        bad_integ = check_interval_integrity(np.array([10.0, 25.0]), np.array([12.0, 10.0]), np.array([8.0, 20.0]))
        self.assertFalse(bad_integ["intervals_valid"])
        self.assertEqual(bad_integ["n_inverted"], 1)
        self.assertEqual(bad_integ["n_point_outside"], 2)

        # All-NaN intervals must fail integrity check, and MAE/RMSE must be NaN-safe
        all_nan = check_interval_integrity(np.array([10.0, 20.0]), np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))
        self.assertFalse(all_nan["intervals_valid"])
        self.assertEqual(all_nan["n_valid"], 0)
        self.assertAlmostEqual(compute_mae(np.array([10.0, np.nan, 30.0]), np.array([12.0, 5.0, 30.0])), 1.0)
        self.assertAlmostEqual(compute_rmse(np.array([10.0, np.nan, 30.0]), np.array([12.0, 5.0, 30.0])), float(np.sqrt(2.0)))

        summary_df = evaluate_all_forecasters(REPO_ROOT)
        expected_forecasters = {"Issue_49_Area", "Issue_50_Yield", "Issue_51_Production"}
        self.assertTrue(expected_forecasters.issubset(set(summary_df["forecaster"].unique())))

    def test_per_crop_sample_flags_cover_all_crops(self):
        area_df = pd.read_csv(REPO_ROOT / "area_forecast" / "area_forecast_v1.csv")
        yield_df = pd.read_csv(REPO_ROOT / "yield_forecast" / "results" / "predictions_forward_chaining_v1.csv")
        flags_df = compute_crop_sample_flags(self.ml_df, area_df=area_df, yield_df=yield_df)
        self.assertEqual(set(flags_df["crop"].unique()), set(self.ml_df["crop"].unique()))
        self.assertTrue(bool(flags_df["suitability_flag"].notna().all()))
        self.assertTrue(bool((
            flags_df["total_obs"]
            == flags_df["nonzero_area_obs"] + flags_df["zero_area_obs"] + flags_df["missing_area_obs"]
        ).all()))

        # Crop missing from one expected fold year must report min_fold_test_n=0 and LOW_SAMPLE
        area_missing_crop = area_df[~((area_df["crop"] == "rice") & (area_df["year"] == 2019))].copy()
        flags_missing = compute_crop_sample_flags(self.ml_df, area_df=area_missing_crop, yield_df=yield_df)
        rice_row = flags_missing[flags_missing["crop"] == "rice"].iloc[0]
        self.assertEqual(int(rice_row["min_fold_test_n_area"]), 0)
        self.assertTrue(bool(rice_row["low_sample_area_flag"]))

    def test_unknown_model_and_explicit_fold_keys(self):
        import json
        from yield_forecast.train_forecast import build_models

        with open(REPO_ROOT / "yield_forecast" / "models" / "model_config.json", "r", encoding="utf-8") as f:
            y_cfg = json.load(f)
        with self.assertRaises(ValueError):
            build_models(y_cfg, active_models=["Ridge", "XGBost"])

        folds = generate_folds(
            {"mode": "explicit", "folds": [{"fold": 1, "train_years": [2015, 2016], "test_year": 2017, "note": "keep_me"}]},
            [2017],
            [2015, 2016, 2017],
        )
        self.assertEqual(folds[0]["note"], "keep_me")

    def test_one_command_reproducibility_in_tmp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cmd = [
                sys.executable,
                str(REPO_ROOT / "forecast_validation" / "validate_forecasters.py"),
                "--repo-root", str(REPO_ROOT),
                "--outdir", str(tmp_path),
            ]
            res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Runner failed:\n{res.stderr}")

            results_dir = REPO_ROOT / "forecast_validation" / "results"
            for fname in [
                "validation_summary_v1.csv",
                "crop_sample_flags_v1.csv",
                "leakage_audit_report_v1.csv",
            ]:
                committed = pd.read_csv(results_dir / fname)
                repro = pd.read_csv(tmp_path / fname)
                pd.testing.assert_frame_equal(committed, repro)
            self.assertTrue((tmp_path / "validation_report_v1.md").exists())


if __name__ == "__main__":
    unittest.main()
