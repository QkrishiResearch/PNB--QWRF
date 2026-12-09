"""
Step 1 (Read-Only Inputs) for Issue #74 (R3 / R4) in risk_ear/.

Loads and validates all upstream inputs without modifying any upstream file:
  - R1 & R2 (#73): risk_layer.exposure_aggregation (aggregate_exposure, run_insurance_classification)
  - Portfolio:     asset_class_forecast/v7_dataset/results/synthetic_training_v7_test.csv (#72 v7, leak-free)
  - M6 (#72):      asset_class_forecast/train1/results/best_model_test_predictions_5class.csv
  - M3 (#51):      yield_forecast/results/production_forecast_v1.csv
  - Geo (#42/#6):  geography_master/geography_master_v1.csv

M6 predictions are joined to the portfolio on the non-identifying link columns that
#72 writes next to every prediction (`M6_LINK_COLUMNS`: snapshot year, branch ID,
sanction amount, rate of interest, loan age), not by row order. The join must be
one-to-one and complete, and each joined row's `y_true` must equal the portfolio's
`asset class`; see `attach_m6_predictions`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

RISK_EAR_DIR = Path(__file__).resolve().parent
PARENT_ROOT = RISK_EAR_DIR.parent
GITHUB_REPO = PARENT_ROOT  # repository root (risk_ear/ sits directly under it)

if str(GITHUB_REPO) not in sys.path:
    sys.path.insert(0, str(GITHUB_REPO))

from risk_layer.exposure_aggregation import (  # noqa: E402
    _pseudonymise_account,
    aggregate_exposure,
    run_insurance_classification,
)

DEFAULT_PORTFOLIO_PATH = GITHUB_REPO / "asset_class_forecast" / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"
DEFAULT_GEOGRAPHY_PATH = GITHUB_REPO / "geography_master" / "geography_master_v1.csv"
DEFAULT_M6_PREDS_PATH = GITHUB_REPO / "asset_class_forecast" / "train1" / "results" / "best_model_test_predictions_5class.csv"
DEFAULT_M3_PROD_PATH = GITHUB_REPO / "yield_forecast" / "results" / "production_forecast_v1.csv"


M6_PROB_COLUMNS = ("prob_Standard", "prob_SMA 0", "prob_SMA 1", "prob_SMA 2", "prob_NPA")
M6_LINK_COLUMNS = ["snapshot_year", "branch ID", "sanction amount", "rate of interest", "loan_age_days"]


def attach_m6_predictions(portfolio: pd.DataFrame, m6_preds: pd.DataFrame) -> pd.DataFrame:
    """Attach pseudonymised account_ref and M6 p_stress to the portfolio, fail-closed.

    Predictions are joined on M6_LINK_COLUMNS (key join, row order is irrelevant).
    Raises unless: the key is unique on both sides, every portfolio row finds exactly
    one prediction and every prediction is used, the joined `y_true` equals the
    portfolio `asset class`, and the probabilities are valid.
    """
    missing_link = [c for c in M6_LINK_COLUMNS if c not in m6_preds.columns]
    if missing_link:
        raise ValueError(
            f"M6 predictions lack link columns {missing_link}; regenerate them with "
            "asset_class_forecast/train1/train_benchmark.py (positional linking is not accepted)."
        )
    missing_cols = [c for c in (*M6_PROB_COLUMNS, "p_stress_sma2_npa", "y_true") if c not in m6_preds.columns]
    if missing_cols:
        raise ValueError(f"M6 predictions missing columns: {missing_cols}")
    if len(portfolio) != len(m6_preds):
        raise ValueError(f"Portfolio ({len(portfolio)}) and M6 predictions ({len(m6_preds)}) row count mismatch.")

    accounts = portfolio["account number"]
    if accounts.isna().any() or accounts.astype(str).str.strip().eq("").any():
        raise ValueError("Portfolio has missing account numbers; cannot pseudonymise accounts.")
    if not accounts.astype(str).str.strip().is_unique:
        raise ValueError("Portfolio account numbers are not unique.")
    for name, frame in (("portfolio", portfolio), ("M6 predictions", m6_preds)):
        if frame[M6_LINK_COLUMNS].isna().any().any():
            raise ValueError(f"{name} has missing values in link columns {M6_LINK_COLUMNS}.")
        if frame[M6_LINK_COLUMNS].duplicated().any():
            raise ValueError(f"{name} link key {M6_LINK_COLUMNS} is not unique; cannot join M6 predictions.")

    probs = m6_preds[list(M6_PROB_COLUMNS)].to_numpy(dtype=float)
    p_stress = m6_preds["p_stress_sma2_npa"].to_numpy(dtype=float)
    if np.isnan(probs).any() or np.isnan(p_stress).any():
        raise ValueError("M6 predictions contain missing probabilities.")
    if (np.abs(probs.sum(axis=1) - 1.0) > 1e-6).any():
        raise ValueError("M6 class probabilities do not sum to 1.")
    # 1e-6, as for the probability sum: float32 learners (e.g. XGBoost) round at ~1e-7.
    if (np.abs(p_stress - (m6_preds["prob_SMA 2"].to_numpy(float) + m6_preds["prob_NPA"].to_numpy(float))) > 1e-6).any():
        raise ValueError("M6 p_stress_sma2_npa is not P(SMA 2) + P(NPA).")

    preds = m6_preds[[*M6_LINK_COLUMNS, "y_true", "p_stress_sma2_npa"]]
    out = portfolio.merge(preds, on=M6_LINK_COLUMNS, how="left", validate="one_to_one")
    unmatched = int(out["p_stress_sma2_npa"].isna().sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} of {len(portfolio)} portfolio rows have no M6 prediction on {M6_LINK_COLUMNS}; "
            "the prediction file was produced from a different portfolio version."
        )
    mismatch = int((out["asset class"].astype(str) != out["y_true"].astype(str)).sum())
    if mismatch:
        raise ValueError(
            f"{mismatch} joined rows have M6 y_true different from the portfolio asset class; "
            "the prediction file was produced from a different portfolio version."
        )

    out["account_ref"] = out["account number"].astype(str).str.strip().map(_pseudonymise_account)
    out = out.rename(columns={"p_stress_sma2_npa": "p_stress_m6"}).drop(columns=["y_true"])
    return out


def baseline_production_1000_tons(m3: pd.DataFrame) -> pd.Series:
    """Baseline (normal-yield) production on the *forecast* area, in 1000 tons.

    predicted_area_1000_ha * baseline_mean_kg_per_ha / 1000. The forecast area is used,
    not `area_1000_ha`, which is the realised target-year area and would leak outcome
    data into a forward-looking shortfall. The shortfall is then purely a yield
    shortfall against the historical baseline yield on the same forecast area.
    Non-positive or missing forecast areas give NaN (no imputation).
    """
    area = m3["predicted_area_1000_ha"].astype(float)
    base = area * m3["baseline_mean_kg_per_ha"].astype(float) / 1000.0
    return base.where(area > 0)


@dataclass(frozen=True)
class UpstreamInputBundle:
    portfolio_df: pd.DataFrame
    geography_df: pd.DataFrame
    m6_preds_df: pd.DataFrame
    m3_prod_df: pd.DataFrame
    r1_summary: dict[str, Any]
    r2_summary: dict[str, Any]
    r1_district_sector_branch: pd.DataFrame
    r1_district_totals: pd.DataFrame
    r1_exclusions: pd.DataFrame
    r2_insurance: pd.DataFrame
    r2_validation: pd.DataFrame
    staging_dir: Path


def load_upstream_inputs(
    portfolio_path: Path = DEFAULT_PORTFOLIO_PATH,
    geography_path: Path = DEFAULT_GEOGRAPHY_PATH,
    m6_preds_path: Path = DEFAULT_M6_PREDS_PATH,
    m3_prod_path: Path = DEFAULT_M3_PROD_PATH,
    staging_dir: Path | None = None,
    m3_model: str = "XGBoost",
    insurance_window_days: int = 30,
) -> UpstreamInputBundle:
    """Load all read-only upstream datasets and execute R1 + R2 into staging_dir."""
    for label, p in [
        ("portfolio_path", portfolio_path),
        ("geography_path", geography_path),
        ("m6_preds_path", m6_preds_path),
        ("m3_prod_path", m3_prod_path),
    ]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing required upstream input ({label}): {p}")

    out_stage = Path(staging_dir) if staging_dir is not None else (RISK_EAR_DIR / "staging_r1_r2")
    out_stage.mkdir(parents=True, exist_ok=True)

    # 1. Execute R1 and R2 from #73 (requires QWRF_PSEUDONYM_KEY >= 16 bytes)
    r1_summary = aggregate_exposure(portfolio_path, geography_path, out_stage)
    r2_summary = run_insurance_classification(
        portfolio_path=portfolio_path,
        output_dir=out_stage,
        window=insurance_window_days,
        portfolio_insurance_source="synthetic",
    )

    # 2. Load raw portfolio + attach pseudonymised account_ref + M6 p_stress (no PII retained downstream)
    raw_port = pd.read_csv(portfolio_path)
    m6_preds = pd.read_csv(m6_preds_path)
    raw_port = attach_m6_predictions(raw_port, m6_preds)

    # Drop raw PII columns before returning bundle
    pii_cols = [c for c in ("customer ID", "customer name", "borrowers address", "account number") if c in raw_port.columns]
    portfolio_safe = raw_port.drop(columns=pii_cols)

    # 3. Load Geography Master (#42/#6) & M3 Production Forecast (#51)
    geography_df = pd.read_csv(geography_path)
    m3_all = pd.read_csv(m3_prod_path)
    m3_prod_df = m3_all[m3_all["model"] == m3_model].copy()
    if m3_prod_df.empty:
        raise ValueError(f"No rows found for m3_model={m3_model!r} in {m3_prod_path}")

    m3_prod_df["baseline_production_1000_tons"] = baseline_production_1000_tons(m3_prod_df)

    return UpstreamInputBundle(
        portfolio_df=portfolio_safe,
        geography_df=geography_df,
        m6_preds_df=m6_preds,
        m3_prod_df=m3_prod_df.reset_index(drop=True),
        r1_summary=r1_summary,
        r2_summary=r2_summary,
        r1_district_sector_branch=pd.read_csv(out_stage / "exposure_by_district_sector_branch_v1.csv"),
        r1_district_totals=pd.read_csv(out_stage / "exposure_district_totals_v1.csv"),
        r1_exclusions=pd.read_csv(out_stage / "exclusion_report_v1.csv"),
        r2_insurance=pd.read_csv(out_stage / "insurance_classification_v1.csv"),
        r2_validation=pd.read_csv(out_stage / "insurance_validation_report_v1.csv"),
        staging_dir=out_stage,
    )


def main() -> None:
    bundle = load_upstream_inputs()
    port = bundle.portfolio_df
    excluded_refs = set(bundle.r1_exclusions["account_ref"].astype(str))
    valid_accounts = port[~port["account_ref"].isin(excluded_refs)].copy()

    # Check join coverage against M3 (#51) on (district_code, crop, year)
    m3_keys = bundle.m3_prod_df[
        ["district_code", "crop", "year", "predicted_production_1000_tons", "baseline_production_1000_tons"]
    ].drop_duplicates()
    joined = valid_accounts.merge(
        m3_keys,
        left_on=["district_code", "crop", "snapshot_year"],
        right_on=["district_code", "crop", "year"],
        how="left",
    )

    print("=== risk_ear Step 1: Read-Only Inputs Summary ===")
    print(f"Portfolio rows loaded (PII stripped): {len(port)}")
    print(f"R1 valid rows: {bundle.r1_summary['valid_rows']} | recon={bundle.r1_summary['reconciliation_status']} | diff={bundle.r1_summary['discrepancy_rupees']}")
    print(f"R1 aggregated exposure total (INR):   {int(bundle.r1_district_totals['total_exposure'].sum()):,}")
    print(f"R2 classified rows: {len(bundle.r2_insurance)} | recon={bundle.r2_summary.get('reconciliation_status')}")
    print("R2 status counts:", bundle.r2_insurance["insurance_status"].value_counts().to_dict())
    print(f"M6 stress probs aligned: {len(bundle.m6_preds_df)} rows (mean p_stress={port['p_stress_m6'].mean():.4f})")
    print(f"M3 (#51 XGBoost) rows:  {len(bundle.m3_prod_df)} | valid accounts matched to M3: {int(joined['predicted_production_1000_tons'].notna().sum())}/{len(valid_accounts)}")


if __name__ == "__main__":
    main()
