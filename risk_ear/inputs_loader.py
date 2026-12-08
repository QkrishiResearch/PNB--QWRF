"""
Step 1 (Read-Only Inputs) for Issue #74 (R3 / R4) in risk_ear/.

Loads and validates all upstream inputs without modifying any upstream file:
  - R1 & R2 (#73): risk_layer.exposure_aggregation (aggregate_exposure, run_insurance_classification)
  - M6 (#72):      github_repo/asset_class_forecast/train1/results/best_model_test_predictions_5class.csv
  - M3 (#51):      github_repo/yield_forecast/results/production_forecast_v1.csv
  - Geo (#42/#6):  github_repo/geography_master/geography_master_v1.csv
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import pandas as pd

RISK_EAR_DIR = Path(__file__).resolve().parent
PARENT_ROOT = RISK_EAR_DIR.parent
GITHUB_REPO = (PARENT_ROOT / "github_repo") if (PARENT_ROOT / "github_repo").exists() else PARENT_ROOT

if str(GITHUB_REPO) not in sys.path:
    sys.path.insert(0, str(GITHUB_REPO))

from risk_layer.exposure_aggregation import (  # noqa: E402
    _pseudonymise_account,
    aggregate_exposure,
    run_insurance_classification,
)

DEFAULT_PORTFOLIO_PATH = GITHUB_REPO / "asset_class_forecast" / "v6_dataset" / "results" / "synthetic_training_v6_test.csv"
DEFAULT_GEOGRAPHY_PATH = GITHUB_REPO / "geography_master" / "geography_master_v1.csv"
DEFAULT_M6_PREDS_PATH = GITHUB_REPO / "asset_class_forecast" / "train1" / "results" / "best_model_test_predictions_5class.csv"
DEFAULT_M3_PROD_PATH = GITHUB_REPO / "yield_forecast" / "results" / "production_forecast_v1.csv"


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
    if len(raw_port) != len(m6_preds):
        raise ValueError(f"Portfolio ({len(raw_port)}) and M6 predictions ({len(m6_preds)}) row count mismatch.")
    if not (raw_port["asset class"].astype(str) == m6_preds["y_true"].astype(str)).all():
        raise ValueError("Portfolio asset class does not align 1-to-1 with M6 y_true.")

    raw_port["account_ref"] = raw_port["account number"].astype(str).str.strip().map(_pseudonymise_account)
    raw_port["p_stress_m6"] = m6_preds["p_stress_sma2_npa"].to_numpy(dtype=float)

    # Drop raw PII columns before returning bundle
    pii_cols = [c for c in ("customer ID", "customer name", "borrowers address", "account number") if c in raw_port.columns]
    portfolio_safe = raw_port.drop(columns=pii_cols)

    # 3. Load Geography Master (#42/#6) & M3 Production Forecast (#51)
    geography_df = pd.read_csv(geography_path)
    m3_all = pd.read_csv(m3_prod_path)
    m3_prod_df = m3_all[m3_all["model"] == m3_model].copy()
    if m3_prod_df.empty:
        raise ValueError(f"No rows found for m3_model={m3_model!r} in {m3_prod_path}")

    # Baseline production in 1000 tons = historical area_1000_ha * baseline_mean_kg_per_ha / 1000
    m3_prod_df["baseline_production_1000_tons"] = (
        m3_prod_df["area_1000_ha"] * m3_prod_df["baseline_mean_kg_per_ha"] / 1000.0
    )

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
