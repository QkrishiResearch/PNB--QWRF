"""
Step 3 (R4): Descriptive District and Branch Risk Summaries & Reconciliation for Issue #74.

Climate zones appear strictly as a grouping/descriptor column, never as risk labels.
All exposure totals reconcile 100% to Issue #73 R1 exposure tables.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _aggregate_group(ear_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, grp in ear_df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        bal = float(grp["balance_outstanding"].sum())
        net_pt = float(grp["net_ear_point"].sum())
        row = dict(zip(group_cols, keys))
        row["account_count"] = int(len(grp))
        row["total_balance_outstanding"] = round(bal, 2)
        row["insured_active_count"] = int((grp["insurance_status"] == "insured_active").sum())
        row["expiring_30d_count"] = int((grp["insurance_status"] == "expiring_within_30_days").sum())
        row["expired_count"] = int((grp["insurance_status"] == "expired").sum())
        row["pending_count"] = int((grp["insurance_status"] == "pending").sum())
        row["uninsured_count"] = int((grp["insurance_status"] == "uninsured").sum())
        row["mean_p_stress_m6"] = round(float(grp["p_stress_m6"].mean()), 6)
        row["credit_ear"] = round(float(grp["credit_ear"].sum()), 2)
        row["gross_ear_point"] = round(float(grp["gross_ear_point"].sum()), 2)
        row["net_credit_ear"] = round(float(grp["net_credit_ear"].sum()), 2)
        row["net_ear_low"] = round(float(grp["net_ear_low"].sum()), 2)
        row["net_ear_point"] = round(net_pt, 2)
        row["net_ear_high"] = round(float(grp["net_ear_high"].sum()), 2)
        row["net_ear_point_pct_of_exposure"] = round(100.0 * net_pt / bal, 2) if bal > 0 else np.nan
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

    r1_exp = int(r1_district_totals["total_exposure"].sum())
    r3_exp = int(round(ear_df["balance_outstanding"].sum()))
    r4_dist_exp = int(round(district_df["total_balance_outstanding"].sum()))
    r4_branch_exp = int(round(branch_df["total_balance_outstanding"].sum()))

    r3_cnt = int(len(ear_df))
    r4_dist_cnt = int(district_df["account_count"].sum())
    r4_branch_cnt = int(branch_df["account_count"].sum())

    r3_net_pt = round(float(ear_df["net_ear_point"].sum()), 2)
    r4_dist_net_pt = round(float(district_df["net_ear_point"].sum()), 2)
    r4_branch_net_pt = round(float(branch_df["net_ear_point"].sum()), 2)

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
