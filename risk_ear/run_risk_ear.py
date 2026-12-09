"""
One-command runner for Issue #74 (R3 Exposure at Risk + R4 District/Branch Summaries).

Usage (from the repository root):
    export QWRF_PSEUDONYM_KEY='<at-least-16-byte-secret>'   # PowerShell: $env:QWRF_PSEUDONYM_KEY = "..."
    python3 risk_ear/run_risk_ear.py
"""
from __future__ import annotations

from pathlib import Path
import sys

RISK_EAR_DIR = Path(__file__).resolve().parent
if str(RISK_EAR_DIR.parent) not in sys.path:
    sys.path.insert(0, str(RISK_EAR_DIR.parent))

from risk_ear.exposure_at_risk import RESULTS_DIR, compute_exposure_at_risk, load_ear_config  # noqa: E402
from risk_ear.inputs_loader import load_upstream_inputs  # noqa: E402
from risk_ear.risk_summaries import compute_r4_summaries  # noqa: E402


def main() -> int:
    cfg = load_ear_config()
    bundle = load_upstream_inputs(
        m3_model=str(cfg["m3_model"]),
        insurance_window_days=int(cfg["insurance_30day_window_days"]),
    )
    ear_df, r3_summary = compute_exposure_at_risk(bundle, cfg, output_dir=RESULTS_DIR)
    dist_df, branch_df, recon_df = compute_r4_summaries(ear_df, bundle.r1_district_totals, output_dir=RESULTS_DIR)

    print("=== Issue #74 (R3 & R4) Complete ===")
    print(f"R3 accounts: {r3_summary['n_accounts']} | M3 matched: {r3_summary['m3_matched']}")
    print(f"Total exposure (INR): {r3_summary['r3_total_exposure_inr']:,}")
    print(f"Net EaR range (INR):  {r3_summary['net_ear_low_total_inr']:,.2f} .. {r3_summary['net_ear_point_total_inr']:,.2f} .. {r3_summary['net_ear_high_total_inr']:,.2f}")
    print(f"R4 summaries: {len(dist_df)} districts, {len(branch_df)} branches")
    print(f"Reconciliation checks passed: {int((recon_df['status'] == 'pass').sum())}/{len(recon_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
