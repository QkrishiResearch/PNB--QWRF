"""
Issue #72 formal verification tests (aligned with Issue #52 validation standards).

Runs cleanly under both `python -m unittest` and `pytest`.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

TRAIN1_DIR = Path(__file__).resolve().parents[1]
ISSUE_DIR = TRAIN1_DIR.parent
RESULTS_DIR = TRAIN1_DIR / "results"
V7_RESULTS = ISSUE_DIR / "v7_dataset" / "results"
_REPORT = pd.read_csv(V7_RESULTS / "synthetic_training_report_v7.csv")
_ROWS = {r.key: int(r.value) for r in _REPORT[_REPORT.section == "rows_by_split"].itertuples()}
N_TRAIN, N_TEST = _ROWS["train"], _ROWS["test"]

FORBIDDEN_COLS = {
    "branch ID",
    "branch name",
    "customer ID",
    "customer name",
    "borrowers address",
    "pincode",
    "account number",
    "account open date",
    "days_past_due",
    "overdue amount",
    "npa_flag",
    "balance outstanding",
    "log_balance",
    "utilisation",
    "reporting_date",
    "yield_anomaly_status",
}


class TestIssue72Deliverables(unittest.TestCase):
    def test_out_of_time_split_no_overlap(self):
        tr = pd.read_csv(V7_RESULTS / "synthetic_training_v7_train.csv", usecols=["snapshot_year", "account number"])
        te = pd.read_csv(V7_RESULTS / "synthetic_training_v7_test.csv", usecols=["snapshot_year", "account number"])
        self.assertEqual(len(tr), N_TRAIN)
        self.assertEqual(len(te), N_TEST)
        self.assertLess(int(tr["snapshot_year"].max()), int(te["snapshot_year"].min()))
        self.assertEqual(set(tr["snapshot_year"].unique()), {2015, 2016, 2017})
        self.assertEqual(set(te["snapshot_year"].unique()), {2018, 2019})
        self.assertTrue(set(tr["account number"]).isdisjoint(set(te["account number"])))

    def test_no_identifiers_or_leakage_columns_in_fe(self):
        for fe_ver in ("feature_engineering_v1", "feature_engineering_v2"):
            for fname in (
                "transformed_train_tree.csv",
                "transformed_test_tree.csv",
                "transformed_train_linear.csv",
                "transformed_test_linear.csv",
            ):
                raw = pd.read_csv(ISSUE_DIR / fe_ver / fname, nrows=0).columns
                # Linear matrices prefix columns (cont__/cat__); check both forms.
                cols = set(raw) | {c.split("__", 1)[1] for c in raw if c.startswith(("cont__", "cat__"))}
                leaked = cols & FORBIDDEN_COLS
                self.assertFalse(leaked, f"{fe_ver}/{fname} contains forbidden columns: {leaked}")

    def test_probabilities_sum_to_one_and_stress_definition(self):
        p5 = pd.read_csv(RESULTS_DIR / "best_model_test_predictions_5class.csv")
        self.assertEqual(len(p5), N_TEST)
        prob_cols_5 = ["prob_Standard", "prob_SMA 0", "prob_SMA 1", "prob_SMA 2", "prob_NPA"]
        vals5 = p5[prob_cols_5].to_numpy(dtype=float)
        self.assertTrue((vals5 >= 0.0).all())
        self.assertTrue(np.allclose(vals5.sum(axis=1), 1.0, atol=1e-6))
        expected_stress = p5["prob_SMA 2"] + p5["prob_NPA"]
        self.assertTrue(np.allclose(p5["p_stress_sma2_npa"], expected_stress, atol=1e-9))

        p3 = pd.read_csv(RESULTS_DIR / "best_model_test_predictions_3class.csv")
        self.assertEqual(len(p3), N_TEST)
        prob_cols_3 = ["prob_Standard", "prob_SMA", "prob_NPA"]
        vals3 = p3[prob_cols_3].to_numpy(dtype=float)
        self.assertTrue((vals3 >= 0.0).all())
        self.assertTrue(np.allclose(vals3.sum(axis=1), 1.0, atol=1e-6))

    def test_predictions_carry_unique_non_identifying_link_columns(self):
        """#74 joins predictions to the portfolio on these columns instead of row order."""
        link_cols = ["snapshot_year", "branch ID", "sanction amount", "rate of interest", "loan_age_days"]
        test_df = pd.read_csv(ISSUE_DIR / "v7_dataset" / "results" / "synthetic_training_v7_test.csv")
        for tag in ("5class", "3class"):
            preds = pd.read_csv(RESULTS_DIR / f"best_model_test_predictions_{tag}.csv")
            self.assertTrue(set(link_cols) <= set(preds.columns), tag)
            self.assertFalse(preds[link_cols].duplicated().any(), tag)
            pd.testing.assert_frame_equal(preds[link_cols], test_df[link_cols], check_dtype=False)
            self.assertFalse({"customer ID", "customer name", "borrowers address", "account number"} & set(preds.columns))

    def test_link_columns_checked_against_selected_matrix(self):
        """prediction_link_columns verifies the FE version and matrix type actually used."""
        import sys
        sys.path.insert(0, str(TRAIN1_DIR))
        from train_benchmark import PREDICTION_LINK_COLUMNS, prediction_link_columns

        test_df = pd.read_csv(V7_RESULTS / "synthetic_training_v7_test.csv")
        y_true = test_df["asset class"].astype(str).tolist()
        committed = pd.read_csv(RESULTS_DIR / "best_model_test_predictions_5class.csv")[PREDICTION_LINK_COLUMNS]
        for fe in ("feature_engineering_v1", "feature_engineering_v2"):
            for is_tree in (True, False):
                link = prediction_link_columns(len(test_df), fe, is_tree, y_true=y_true)
                pd.testing.assert_frame_equal(link, committed, check_dtype=False)
        with self.assertRaises(ValueError):
            prediction_link_columns(len(test_df), "feature_engineering_v2", False, y_true=y_true[1:] + y_true[:1])
        with self.assertRaises(ValueError):
            prediction_link_columns(len(test_df) - 1, "feature_engineering_v1", True)

    def test_models_beat_majority_and_shuffled_baselines(self):
        b5 = pd.read_csv(RESULTS_DIR / "benchmark_5class_v1_vs_v2.csv")
        v2_5 = b5[b5["fe_version"] == "feature_engineering_v2"].set_index("model")
        for base in ("MajorityPrior", "ShuffledControl_HGB"):
            self.assertGreater(v2_5.loc["CatBoost", "accuracy"], v2_5.loc[base, "accuracy"])
            self.assertGreater(v2_5.loc["CatBoost", "macro_f1"], v2_5.loc[base, "macro_f1"])
            self.assertLess(v2_5.loc["CatBoost", "log_loss"], v2_5.loc[base, "log_loss"])
            self.assertGreater(v2_5.loc["CatBoost", "stress_roc_auc"], v2_5.loc[base, "stress_roc_auc"])

        b3 = pd.read_csv(RESULTS_DIR / "benchmark_3class_v1_vs_v2.csv")
        v2_3 = b3[b3["fe_version"] == "feature_engineering_v2"].set_index("model")
        for base in ("MajorityPrior", "ShuffledControl_HGB"):
            self.assertGreater(v2_3.loc["HistGBR", "accuracy"], v2_3.loc[base, "accuracy"])
            self.assertGreater(v2_3.loc["HistGBR", "macro_f1"], v2_3.loc[base, "macro_f1"])
            self.assertLess(v2_3.loc["CatBoost", "log_loss"], v2_3.loc[base, "log_loss"])
            self.assertGreater(v2_3.loc["HistGBR", "npa_roc_auc"], v2_3.loc[base, "npa_roc_auc"])

    def test_pg_tables_and_confusion_matrices_consistent(self):
        for fname in ("per_group_pg_table.csv", "per_group_pg_district_crop.csv"):
            pg = pd.read_csv(RESULTS_DIR / fname)
            self.assertEqual(int(pg["n_loans"].sum()), N_TEST)
            self.assertTrue(((pg["p_g_model"] >= 0.0) & (pg["p_g_model"] <= 1.0)).all())
            self.assertTrue(((pg["p_g_weighted"] >= 0.0) & (pg["p_g_weighted"] <= 1.0)).all())
            self.assertTrue(
                np.allclose(pg["p_g_diff_model_minus_obs"], pg["p_g_model"] - pg["raw_stress_rate_observed"], atol=1e-5)
            )

        cm5 = pd.read_csv(RESULTS_DIR / "confusion_matrix_5class.csv")
        cm3 = pd.read_csv(RESULTS_DIR / "confusion_matrix_3class.csv")
        cal = pd.read_csv(RESULTS_DIR / "calibration_bins_5class_stress.csv")
        self.assertEqual(int(cm5["row_total"].sum()), N_TEST)
        self.assertEqual(int(cm3["row_total"].sum()), N_TEST)
        self.assertEqual(int(cal["n_loans"].sum()), N_TEST)

    def test_crops_restricted_to_11_eligible_crops(self):
        repo_root = ISSUE_DIR.parent
        elig_path = repo_root / "CropModelEligibility" / "crop_model_eligibility_v1.csv"
        elig = pd.read_csv(elig_path)
        eligible_crops = set(elig.loc[elig["proceed_to_modelling"].astype(bool), "crop"].astype(str))
        self.assertEqual(len(eligible_crops), 11)

        for ds_dir, prefix in [("v6_dataset", "v6"), ("v7_dataset", "v7")]:
            for split in ("train", "test"):
                crops = set(
                    pd.read_csv(ISSUE_DIR / ds_dir / "results" / f"synthetic_training_{prefix}_{split}.csv", usecols=["crop"])[
                        "crop"
                    ].astype(str)
                )
                extra = crops - eligible_crops
                self.assertFalse(extra, f"{ds_dir}/{split} contains non-eligible crops: {extra}")


if __name__ == "__main__":
    unittest.main()
