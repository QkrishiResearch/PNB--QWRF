"""
Generate Issue #72 post-processing deliverables from existing test predictions
without modifying or re-running any trained models or benchmark CSVs.

Outputs in issue_72/train1/results/:
  1. per_group_pg_table.csv           (Option A model p_g + observed stress rate by year/district/crop)
  2. per_group_pg_district_crop.csv   (Option A model p_g rolled up by district x crop across 2018-2019)
  3. confusion_matrix_5class.csv      (5-class per-class confusion matrix + recall)
  4. confusion_matrix_3class.csv      (3-class per-class confusion matrix + recall)
  5. calibration_bins_5class_stress.csv (10-bin reliability check for p_stress = P(SMA 2) + P(NPA))
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

THIS_DIR = Path(__file__).resolve().parent
ISSUE_DIR = THIS_DIR.parent
RESULTS_DIR = THIS_DIR / "results"
TEST_DATA_PATH = ISSUE_DIR / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"

ORDER_5 = ["Standard", "SMA 0", "SMA 1", "SMA 2", "NPA"]
ORDER_3 = ["Standard", "SMA", "NPA"]


def build_confusion_df(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df = pd.DataFrame(cm, index=labels, columns=[f"pred_{c}" for c in labels])
    df.index.name = "true_class"
    df["row_total"] = df.sum(axis=1)
    diag = np.diag(cm)
    df["recall"] = np.where(df["row_total"] > 0, diag / df["row_total"], 0.0).round(4)
    return df.reset_index()


def build_pg_table(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        weights = grp["sanction amount"].to_numpy(dtype=float)
        p_vals = grp["p_stress_sma2_npa"].to_numpy(dtype=float)
        obs_vals = grp["y_stress_observed"].to_numpy(dtype=float)
        w_sum = weights.sum()
        row = dict(zip(group_cols, keys))
        row["n_loans"] = int(len(grp))
        row["total_sanction_amount"] = float(w_sum)
        row["p_g_model"] = round(float(p_vals.mean()), 6)
        row["p_g_weighted"] = round(float(np.average(p_vals, weights=weights)) if w_sum > 0 else float(p_vals.mean()), 6)
        row["raw_stress_rate_observed"] = round(float(obs_vals.mean()), 6)
        row["p_g_diff_model_minus_obs"] = round(row["p_g_model"] - row["raw_stress_rate_observed"], 6)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def build_calibration_bins(p_stress: pd.Series, y_stress: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    bins = pd.qcut(p_stress, q=n_bins, duplicates="drop")
    tmp = pd.DataFrame({"bin": bins, "p_stress": p_stress, "y_stress": y_stress})
    cal = (
        tmp.groupby("bin", observed=False)
        .agg(
            n_loans=("p_stress", "size"),
            min_pred_p=("p_stress", "min"),
            max_pred_p=("p_stress", "max"),
            mean_pred_p_stress=("p_stress", "mean"),
            observed_stress_rate=("y_stress", "mean"),
        )
        .reset_index()
    )
    cal["abs_cal_error"] = (cal["mean_pred_p_stress"] - cal["observed_stress_rate"]).abs()
    cal["bin"] = cal["bin"].astype(str)
    for col in ["min_pred_p", "max_pred_p", "mean_pred_p_stress", "observed_stress_rate", "abs_cal_error"]:
        cal[col] = cal[col].round(6)
    return cal


def main() -> None:
    test_df = pd.read_csv(TEST_DATA_PATH)
    pred_5 = pd.read_csv(RESULTS_DIR / "best_model_test_predictions_5class.csv")
    pred_3 = pd.read_csv(RESULTS_DIR / "best_model_test_predictions_3class.csv")

    assert len(test_df) == len(pred_5) == len(pred_3), "Row count mismatch between test data and predictions"
    assert (test_df["asset class"].astype(str) == pred_5["y_true"].astype(str)).all(), "5-class y_true alignment mismatch"

    # Step 1: Per-group p_g tables (Option A: p_stress_sma2_npa = P(SMA 2) + P(NPA))
    merged = test_df[["snapshot_year", "district_code", "district_name", "climate_zone", "crop", "sanction amount", "asset class"]].copy()
    merged["p_stress_sma2_npa"] = pred_5["p_stress_sma2_npa"].to_numpy()
    merged["y_stress_observed"] = merged["asset class"].isin(["SMA 2", "NPA"]).astype(int)

    pg_yearly = build_pg_table(merged, ["snapshot_year", "district_code", "district_name", "climate_zone", "crop"])
    pg_yearly.to_csv(RESULTS_DIR / "per_group_pg_table.csv", index=False)

    pg_dc = build_pg_table(merged, ["district_code", "district_name", "climate_zone", "crop"])
    pg_dc.to_csv(RESULTS_DIR / "per_group_pg_district_crop.csv", index=False)

    # Step 2: Confusion matrices & calibration bins
    cm_5 = build_confusion_df(pred_5["y_true"], pred_5["y_pred"], ORDER_5)
    cm_5.to_csv(RESULTS_DIR / "confusion_matrix_5class.csv", index=False)

    cm_3 = build_confusion_df(pred_3["y_true"], pred_3["y_pred"], ORDER_3)
    cm_3.to_csv(RESULTS_DIR / "confusion_matrix_3class.csv", index=False)

    cal_df = build_calibration_bins(merged["p_stress_sma2_npa"], merged["y_stress_observed"], n_bins=10)
    cal_df.to_csv(RESULTS_DIR / "calibration_bins_5class_stress.csv", index=False)

    print("=== Per-Group p_g Summary (Option A) ===")
    print(f"Yearly groups (year x district x crop): {len(pg_yearly)} rows | total loans={pg_yearly['n_loans'].sum()}")
    print(f"District x Crop groups:                 {len(pg_dc)} rows | total loans={pg_dc['n_loans'].sum()}")
    print("\n=== 5-Class Confusion Matrix ===")
    print(cm_5.to_string(index=False))
    print("\n=== 3-Class Confusion Matrix ===")
    print(cm_3.to_string(index=False))
    print("\n=== 5-Class Stress Calibration Bins (p_stress = P(SMA 2)+P(NPA)) ===")
    print(cal_df.to_string(index=False))


if __name__ == "__main__":
    main()
