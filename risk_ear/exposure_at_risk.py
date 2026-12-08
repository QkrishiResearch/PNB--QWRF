"""
Step 2 (R3): Exposure at Risk (EaR) engine for Issue #74.

Combines:
  - R1 (#73): balance outstanding (exposure in INR)
  - R2 (#73): insurance status (never removes credit risk; frictions parameterized)
  - M6 (#72): loan stress probability p = P(SMA 2) + P(NPA)
  - M3 (#51): production forecast shortfall (point, low-risk, high-risk scenario bounds)
  - Geo (#6): climate_zone strictly as a grouping column, never a risk label
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RISK_EAR_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = RISK_EAR_DIR / "ear_config_v1.json"
RESULTS_DIR = RISK_EAR_DIR / "results"

if str(RISK_EAR_DIR.parent) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(RISK_EAR_DIR.parent))

from risk_ear.inputs_loader import UpstreamInputBundle, load_upstream_inputs  # noqa: E402


def load_ear_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate synthetic EaR configuration parameters."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    weights = cfg["shortfall_blend_weights"]
    w_stress = float(weights["w_stress"])
    w_short = float(weights["w_shortfall"])
    if w_stress < 0.0 or w_short < 0.0 or abs((w_stress + w_short) - 1.0) > 1e-9:
        raise ValueError(f"w_stress ({w_stress}) and w_shortfall ({w_short}) must be >= 0 and sum to 1.0.")

    frictions = cfg["insurance_frictions"]
    for name in ("exclusion_rate", "deductible_share", "basis_risk_factor", "payout_delay_penalty"):
        val = float(frictions[name])
        if not (0.0 <= val < 1.0):
            raise ValueError(f"Insurance friction {name}={val} must be in [0.0, 1.0).")
    window = int(cfg["insurance_30day_window_days"])
    if window != 30:
        raise ValueError(
            f"insurance_30day_window_days={window}: R2 (#73) labels this status 'expiring_within_30_days' "
            "and the status scales are keyed on that label, so only 30 is supported."
        )
    if all(float(frictions[k]) == 0.0 for k in ("exclusion_rate", "deductible_share", "basis_risk_factor", "payout_delay_penalty")):
        raise ValueError("At least one insurance friction must be > 0.0; insurance cannot remove credit risk.")

    return cfg


def compute_residual_factors(cfg: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Compute payout reliability rho_active < 1 and never-zero residual_factor per insurance status."""
    f = cfg["insurance_frictions"]
    rho_active = (
        (1.0 - float(f["exclusion_rate"]))
        * (1.0 - float(f["deductible_share"]))
        * (1.0 - float(f["basis_risk_factor"]))
        * (1.0 - float(f["payout_delay_penalty"]))
    )
    if not (0.0 <= rho_active < 1.0):
        raise ValueError(f"rho_active={rho_active} must satisfy 0 <= rho_active < 1.")

    scales = cfg["status_offset_scales"]
    residual_map: dict[str, float] = {}
    for status in ("insured_active", "expiring_within_30_days", "pending", "expired", "uninsured"):
        scale = float(scales[status])
        if not (0.0 <= scale <= 1.0):
            raise ValueError(f"status_offset_scale[{status}]={scale} must be in [0.0, 1.0].")
        res = round(1.0 - rho_active * scale, 6)
        if res <= 0.0:
            raise ValueError(f"Residual risk factor for {status} must be > 0.0 (got {res}).")
        residual_map[status] = res

    return round(rho_active, 6), residual_map


def _shortfall_share(baseline: pd.Series, forecast: pd.Series) -> pd.Series:
    """Production shortfall as a share of baseline, in [0, 1]; NaN when not computable.

    Clipped at 1 because #51 scenario lower bounds can be negative production
    (`production_scenario_range_low_flag_negative`), and a crop cannot lose more
    than all of its production.
    """
    valid = baseline.notna() & forecast.notna() & (baseline > 0)
    out = pd.Series(np.nan, index=baseline.index, dtype=float)
    share = (baseline.loc[valid] - forecast.loc[valid]) / baseline.loc[valid]
    out.loc[valid] = np.clip(share, 0.0, 1.0)
    return out


def compute_exposure_at_risk(
    bundle: UpstreamInputBundle,
    cfg: dict[str, Any],
    output_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run R3 Exposure at Risk calculation and verify 100% reconciliation to R1 exposure."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, residual_map = compute_residual_factors(cfg)
    w_stress = float(cfg["shortfall_blend_weights"]["w_stress"])
    w_short = float(cfg["shortfall_blend_weights"]["w_shortfall"])

    # 1. Valid R1 accounts (exclude any R1-flagged accounts)
    excluded_refs = set(bundle.r1_exclusions["account_ref"].astype(str))
    accounts = bundle.portfolio_df[~bundle.portfolio_df["account_ref"].isin(excluded_refs)].copy()
    accounts["balance_outstanding"] = accounts["balance outstanding"].astype(float)

    # 2. Join R2 insurance_status (1-to-1 on account_ref)
    r2_sub = bundle.r2_insurance[["account_ref", "insurance_status"]].copy()
    accounts = accounts.merge(r2_sub, on="account_ref", how="left", validate="one_to_one")
    if accounts["insurance_status"].isna().any():
        raise ValueError("Missing insurance_status after R2 join.")

    # 3. Join climate_zone strictly as grouping/descriptor column (never a risk label)
    geo = bundle.geography_df.dropna(subset=["district_code"]).copy()
    geo["district_code"] = geo["district_code"].astype(int)
    dist_cz = geo[["district_code", "climate_zone"]].drop_duplicates()
    conflicting = dist_cz["district_code"][dist_cz["district_code"].duplicated()].unique().tolist()
    if conflicting:
        raise ValueError(f"Geography master gives more than one climate_zone for district_code(s) {conflicting}.")
    if "climate_zone" in accounts.columns:
        accounts = accounts.drop(columns=["climate_zone"])
    accounts = accounts.merge(dist_cz, on="district_code", how="left", validate="many_to_one")
    for col in ("district_code", "district_name", "climate_zone", "branch ID"):
        n_missing = int(accounts[col].isna().sum())
        if n_missing:
            raise ValueError(
                f"{n_missing} accounts have no {col} (e.g. district missing from the geography master); "
                "R4 cannot group them."
            )

    # 4. Left-join M3 (#51) forecast + bounds on (district_code, crop, snapshot_year == year)
    m3_cols = [
        "district_code",
        "crop",
        "year",
        "baseline_production_1000_tons",
        "predicted_production_1000_tons",
        "production_scenario_range_low_1000_tons",
        "production_scenario_range_high_1000_tons",
    ]
    m3_sub = bundle.m3_prod_df[m3_cols].drop_duplicates()
    dup_keys = m3_sub[m3_sub.duplicated(subset=["district_code", "crop", "year"], keep=False)]
    if not dup_keys.empty:
        raise ValueError(
            "M3 forecast has conflicting rows for the same (district_code, crop, year): "
            f"{dup_keys[['district_code', 'crop', 'year']].drop_duplicates().values.tolist()}"
        )
    accounts = accounts.merge(
        m3_sub,
        left_on=["district_code", "crop", "snapshot_year"],
        right_on=["district_code", "crop", "year"],
        how="left",
        validate="many_to_one",
    )

    # 5. Shortfall shares (no silent imputation: missing M3 stays NaN)
    base_prod = accounts["baseline_production_1000_tons"]
    accounts["shortfall_low_risk"] = _shortfall_share(base_prod, accounts["production_scenario_range_high_1000_tons"])
    accounts["shortfall_point"] = _shortfall_share(base_prod, accounts["predicted_production_1000_tons"])
    accounts["shortfall_high_risk"] = _shortfall_share(base_prod, accounts["production_scenario_range_low_1000_tons"])
    accounts["m3_forecast_available"] = accounts["shortfall_point"].notna()
    accounts["m3_scenario_range_available"] = (
        accounts["shortfall_low_risk"].notna() & accounts["shortfall_high_risk"].notna()
    )

    # 6. Gross EaR (credit-only E*p + #51 shortfall-adjusted point/low/high)
    bal = accounts["balance_outstanding"]
    p_m6 = accounts["p_stress_m6"]
    accounts["credit_ear"] = bal * p_m6
    for tag, s_col in [("low", "shortfall_low_risk"), ("point", "shortfall_point"), ("high", "shortfall_high_risk")]:
        rate = np.minimum(1.0, w_stress * p_m6 + w_short * accounts[s_col])
        accounts[f"gross_ear_{tag}"] = np.where(accounts[s_col].notna(), bal * rate, np.nan)

    # 7. Insurance residual factor (never zero) & Net EaR
    unknown_statuses = set(accounts["insurance_status"]) - set(residual_map)
    if unknown_statuses:
        raise ValueError(f"Unrecognized insurance_status values: {unknown_statuses}")
    accounts["insurance_residual_factor"] = accounts["insurance_status"].map(residual_map).astype(float)
    accounts["net_credit_ear"] = accounts["credit_ear"] * accounts["insurance_residual_factor"]
    for tag in ("low", "point", "high"):
        accounts[f"net_ear_{tag}"] = accounts[f"gross_ear_{tag}"] * accounts["insurance_residual_factor"]

    # 8. Ordering & R1 Reconciliation Assertions
    for lo, hi in (("net_ear_low", "net_ear_point"), ("net_ear_point", "net_ear_high")):
        both = accounts[lo].notna() & accounts[hi].notna()
        if not (accounts.loc[both, lo] <= accounts.loc[both, hi] + 1e-6).all():
            raise ValueError(f"Scenario EaR ordering violated (expected {lo} <= {hi}).")

    r1_total = int(round(float(bundle.r1_district_totals["total_exposure"].sum())))
    r3_total = int(round(float(accounts["balance_outstanding"].sum())))
    if r3_total != r1_total:
        raise ValueError(f"R3 exposure ({r3_total}) does not reconcile to R1 total ({r1_total}).")

    out_cols = [
        "account_ref",
        "snapshot_year",
        "district_code",
        "district_name",
        "climate_zone",
        "branch ID",
        "agri sector",
        "crop",
        "balance_outstanding",
        "insurance_status",
        "p_stress_m6",
        "m3_forecast_available",
        "m3_scenario_range_available",
        "shortfall_low_risk",
        "shortfall_point",
        "shortfall_high_risk",
        "credit_ear",
        "gross_ear_low",
        "gross_ear_point",
        "gross_ear_high",
        "insurance_residual_factor",
        "net_credit_ear",
        "net_ear_low",
        "net_ear_point",
        "net_ear_high",
    ]
    ear_df = accounts[out_cols].copy()
    for c in [
        "shortfall_low_risk", "shortfall_point", "shortfall_high_risk",
        "credit_ear", "gross_ear_low", "gross_ear_point", "gross_ear_high",
        "net_credit_ear", "net_ear_low", "net_ear_point", "net_ear_high",
    ]:
        ear_df[c] = ear_df[c].round(2 if "ear" in c else 6)

    ear_df.to_csv(out_dir / "exposure_at_risk_v1.csv", index=False)

    def _total(col: str) -> float:
        # NaN (no M3 forecast) is never summed as zero: the total is NaN unless every account has a value.
        return round(float(ear_df[col].sum(min_count=len(ear_df))), 2)

    summary = {
        "n_accounts": int(len(ear_df)),
        "m3_matched": int(ear_df["m3_forecast_available"].sum()),
        "m3_scenario_range_matched": int(ear_df["m3_scenario_range_available"].sum()),
        "r1_total_exposure_inr": r1_total,
        "r3_total_exposure_inr": r3_total,
        "reconciliation_diff_inr": abs(r3_total - r1_total),
        "credit_ear_total_inr": round(float(ear_df["credit_ear"].sum()), 2),
        "net_credit_ear_total_inr": round(float(ear_df["net_credit_ear"].sum()), 2),
        "gross_ear_point_total_inr": _total("gross_ear_point"),
        "net_ear_low_total_inr": _total("net_ear_low"),
        "net_ear_point_total_inr": _total("net_ear_point"),
        "net_ear_high_total_inr": _total("net_ear_high"),
    }
    return ear_df, summary


def main() -> None:
    cfg = load_ear_config()
    bundle = load_upstream_inputs(
        m3_model=str(cfg["m3_model"]),
        insurance_window_days=int(cfg["insurance_30day_window_days"]),
    )
    _, summary = compute_exposure_at_risk(bundle, cfg)
    print("=== risk_ear Step 2 (R3): Exposure at Risk Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:,}" if isinstance(v, (int, float)) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
