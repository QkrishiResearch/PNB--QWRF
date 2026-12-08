"""
Step 3 (R4): Descriptive District and Branch Risk Summaries & Reconciliation for Issue #74.

Climate zones appear strictly as a grouping/descriptor column, never as risk labels.
Exposure reconciles to Issue #73 R1 in total and district by district.
EaR sums never treat a missing value (no M3 forecast) as zero: a group's EaR total is
NaN unless every account in it has a value, and `ear_covered_*` columns show coverage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _nan_aware_sum(values: pd.Series) -> float:
    """Sum that is NaN if any value is missing (missing is not zero)."""
    return round(float(values.sum(min_count=len(values))), 2)


def _aggregate_group(ear_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if ear_df[group_cols].isna().any().any():
        raise ValueError(f"Missing values in R4 grouping columns {group_cols}; accounts would be dropped.")
    rows: list[dict[str, Any]] = []
    for keys, grp in ear_df.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        bal = float(grp["balance_outstanding"].sum())
        net_pt = _nan_aware_sum(grp["net_ear_point"])
        row = dict(zip(group_cols, keys))
        row["account_count"] = int(len(grp))
        covered = grp["net_ear_point"].notna()
        row["ear_covered_account_count"] = int(covered.sum())
        row["ear_covered_balance"] = round(float(grp.loc[covered, "balance_outstanding"].sum()), 2)
        row["net_ear_point_covered"] = round(float(grp.loc[covered, "net_ear_point"].sum()), 2)
        row["total_balance_outstanding"] = round(bal, 2)
        row["insured_active_count"] = int((grp["insurance_status"] == "insured_active").sum())
        row["expiring_30d_count"] = int((grp["insurance_status"] == "expiring_within_30_days").sum())
        row["expired_count"] = int((grp["insurance_status"] == "expired").sum())
        row["pending_count"] = int((grp["insurance_status"] == "pending").sum())
        row["uninsured_count"] = int((grp["insurance_status"] == "uninsured").sum())
        row["mean_p_stress_m6"] = round(float(grp["p_stress_m6"].mean()), 6)
        row["credit_ear"] = round(float(grp["credit_ear"].sum()), 2)
        row["gross_ear_point"] = _nan_aware_sum(grp["gross_ear_point"])
        row["net_credit_ear"] = round(float(grp["net_credit_ear"].sum()), 2)
        row["net_ear_low"] = _nan_aware_sum(grp["net_ear_low"])
        row["net_ear_point"] = net_pt
        row["net_ear_high"] = _nan_aware_sum(grp["net_ear_high"])
        row["net_ear_point_pct_of_exposure"] = round(100.0 * net_pt / bal, 2) if bal > 0 and np.isfinite(net_pt) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("total_balance_outstanding", ascending=False).reset_index(drop=True)


def compute_r4_summaries(
    ear_df: pd.DataFrame,
    r1_district_totals: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate R4 district and branch summaries plus full reconciliation against R1."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    district_df = _aggregate_group(ear_df, ["district_code", "district_name", "climate_zone"])
    branch_df = _aggregate_group(ear_df, ["branch ID", "district_code", "district_name", "climate_zone"])

    r1_exp = int(round(float(r1_district_totals["total_exposure"].sum())))
    r3_exp = int(round(float(ear_df["balance_outstanding"].sum())))
    r4_dist_exp = int(round(float(district_df["total_balance_outstanding"].sum())))
    r4_branch_exp = int(round(float(branch_df["total_balance_outstanding"].sum())))

    # District by district against R1 (R1 maps districts from pincode via the geography master).
    r1_by_dist = r1_district_totals.rename(columns={"district": "district_code", "total_exposure": "r1_exposure"})
    r1_by_dist = r1_by_dist.astype({"district_code": int}).groupby("district_code", as_index=False)["r1_exposure"].sum()
    r4_by_dist = district_df.groupby("district_code", as_index=False)["total_balance_outstanding"].sum()
    by_dist = r1_by_dist.merge(r4_by_dist.astype({"district_code": int}), on="district_code", how="outer")
    by_dist = by_dist.fillna({"r1_exposure": 0.0, "total_balance_outstanding": 0.0})  # absent on one side = 0 exposure there
    dist_diff = (by_dist["r1_exposure"].round() - by_dist["total_balance_outstanding"].round()).abs()
    n_dist_mismatch = int((dist_diff > 0).sum())

    r3_cnt = int(len(ear_df))
    r4_dist_cnt = int(district_df["account_count"].sum())
    r4_branch_cnt = int(branch_df["account_count"].sum())

    # Compare net EaR only over covered accounts/groups; coverage itself is checked separately.
    r3_net_pt = round(float(ear_df["net_ear_point"].sum()), 2)
    r4_dist_net_pt = round(float(district_df["net_ear_point_covered"].sum()), 2)
    r4_branch_net_pt = round(float(branch_df["net_ear_point_covered"].sum()), 2)
    r3_covered = int(ear_df["net_ear_point"].notna().sum())
    r4_dist_covered = int(district_df["ear_covered_account_count"].sum())

    recon_rows = [
        {
            "check": "r1_vs_r3_exposure_inr",
            "expected": r1_exp,
            "actual": r3_exp,
            "diff": abs(r1_exp - r3_exp),
            "status": "pass" if r1_exp == r3_exp else "fail",
        },
        {
            "check": "r1_vs_r4_district_exposure_inr",
            "expected": r1_exp,
            "actual": r4_dist_exp,
            "diff": abs(r1_exp - r4_dist_exp),
            "status": "pass" if r1_exp == r4_dist_exp else "fail",
        },
        {
            "check": "r1_vs_r4_branch_exposure_inr",
            "expected": r1_exp,
            "actual": r4_branch_exp,
            "diff": abs(r1_exp - r4_branch_exp),
            "status": "pass" if r1_exp == r4_branch_exp else "fail",
        },
        {
            "check": "r1_vs_r4_exposure_by_district_mismatches",
            "expected": 0,
            "actual": n_dist_mismatch,
            "diff": n_dist_mismatch,
            "status": "pass" if n_dist_mismatch == 0 else "fail",
        },
        {
            "check": "r3_vs_r4_district_ear_covered_account_count",
            "expected": r3_covered,
            "actual": r4_dist_covered,
            "diff": abs(r3_covered - r4_dist_covered),
            "status": "pass" if r3_covered == r4_dist_covered else "fail",
        },
        {
            "check": "r3_vs_r4_district_account_count",
            "expected": r3_cnt,
            "actual": r4_dist_cnt,
            "diff": abs(r3_cnt - r4_dist_cnt),
            "status": "pass" if r3_cnt == r4_dist_cnt else "fail",
        },
        {
            "check": "r3_vs_r4_branch_account_count",
            "expected": r3_cnt,
            "actual": r4_branch_cnt,
            "diff": abs(r3_cnt - r4_branch_cnt),
            "status": "pass" if r3_cnt == r4_branch_cnt else "fail",
        },
        {
            "check": "r3_vs_r4_district_net_ear_point_inr",
            "expected": r3_net_pt,
            "actual": r4_dist_net_pt,
            "diff": round(abs(r3_net_pt - r4_dist_net_pt), 2),
            "status": "pass" if abs(r3_net_pt - r4_dist_net_pt) <= 1.0 else "fail",
        },
        {
            "check": "r3_vs_r4_branch_net_ear_point_inr",
            "expected": r3_net_pt,
            "actual": r4_branch_net_pt,
            "diff": round(abs(r3_net_pt - r4_branch_net_pt), 2),
            "status": "pass" if abs(r3_net_pt - r4_branch_net_pt) <= 1.0 else "fail",
        },
    ]
    recon_df = pd.DataFrame(recon_rows)
    if (recon_df["status"] != "pass").any():
        raise ValueError(f"R4 reconciliation failed:\n{recon_df[recon_df['status'] != 'pass']}")

    district_df.to_csv(out_dir / "district_risk_summary_v1.csv", index=False)
    branch_df.to_csv(out_dir / "branch_risk_summary_v1.csv", index=False)
    recon_df.to_csv(out_dir / "ear_reconciliation_v1.csv", index=False)

    return district_df, branch_df, recon_df
