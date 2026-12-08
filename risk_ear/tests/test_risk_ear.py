"""
Unit tests for Issue #74 (R3 Exposure at Risk & R4 District/Branch Summaries).

Runs cleanly under both `pytest` and `python -m unittest`.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

RISK_EAR_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RISK_EAR_DIR.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from risk_ear.inputs_loader import DEFAULT_PORTFOLIO_PATH  # noqa: E402
from risk_ear.exposure_at_risk import (  # noqa: E402
    RESULTS_DIR,
    _shortfall_share,
    compute_residual_factors,
    load_ear_config,
)


class TestRiskEar(unittest.TestCase):
    def test_insurance_never_removes_credit_risk(self):
        cfg = load_ear_config()
        rho, res_map = compute_residual_factors(cfg)
        self.assertLess(rho, 1.0)
        for status, factor in res_map.items():
            self.assertGreater(factor, 0.0, f"{status} residual factor must stay > 0")
        self.assertEqual(res_map["uninsured"], 1.0)
        self.assertEqual(res_map["expired"], 1.0)
        self.assertEqual(res_map["pending"], 1.0)

        zero_frictions = copy.deepcopy(cfg)
        for k in zero_frictions["insurance_frictions"]:
            if k != "provenance":
                zero_frictions["insurance_frictions"][k] = 0.0
        with self.assertRaises(ValueError):
            compute_residual_factors(zero_frictions)

    def test_no_silent_imputation_in_shortfall(self):
        base = pd.Series([100.0, np.nan, 0.0, 50.0])
        fcst = pd.Series([80.0, 40.0, 10.0, np.nan])
        sf = _shortfall_share(base, fcst)
        self.assertAlmostEqual(sf.iloc[0], 0.2)
        self.assertTrue(pd.isna(sf.iloc[1]))
        self.assertTrue(pd.isna(sf.iloc[2]))
        self.assertTrue(pd.isna(sf.iloc[3]))

    def test_outputs_reconcile_and_contain_zero_pii(self):
        ear = pd.read_csv(RESULTS_DIR / "exposure_at_risk_v1.csv")
        dist = pd.read_csv(RESULTS_DIR / "district_risk_summary_v1.csv")
        branch = pd.read_csv(RESULTS_DIR / "branch_risk_summary_v1.csv")
        recon = pd.read_csv(RESULTS_DIR / "ear_reconciliation_v1.csv")

        portfolio = pd.read_csv(DEFAULT_PORTFOLIO_PATH)
        self.assertEqual(len(ear), len(portfolio))  # R1 excludes no v7 test account; derived, not hard-coded
        self.assertTrue(bool(ear["m3_forecast_available"].all()))
        self.assertTrue((recon["status"] == "pass").all())
        self.assertEqual(int(round(ear["balance_outstanding"].sum())), int(round(dist["total_balance_outstanding"].sum())))
        self.assertEqual(int(round(ear["balance_outstanding"].sum())), int(round(branch["total_balance_outstanding"].sum())))

        # Zero PII columns in all outputs
        pii = {"customer ID", "customer name", "borrowers address", "account number"}
        for df in (ear, dist, branch):
            self.assertFalse(set(df.columns) & pii)

        # Climate zone strictly used as grouping descriptor, never a risk tier label
        self.assertTrue(dist["climate_zone"].astype(str).str.startswith("Climate Zone").all())
        self.assertTrue((ear["net_ear_low"] <= ear["net_ear_point"] + 1e-6).all())
        self.assertTrue((ear["net_ear_point"] <= ear["net_ear_high"] + 1e-6).all())


if __name__ == "__main__":
    unittest.main()
