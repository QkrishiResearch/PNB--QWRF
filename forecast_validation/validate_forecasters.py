#!/usr/bin/env python3
"""
validate_forecasters.py - Issue #52: One-Command Shared Forecaster Validation Runner

Validates all merged forecasting pipelines (#49 Area, #50 Yield, #51 Production)
against Issue #7 (ml_ready_dataset_v1.csv):
  1. Forward-chaining temporal split & horizon/perturbation leakage audits
  2. Standardized regression & interval metrics (MAE, RMSE, Skill vs Climatology, PI coverage)
  3. Per-crop sample-size and zero-inflation flags
  4. Reproducible CSV + Markdown report output
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from forecast_validation.leakage_checks import audit_all_forecaster_leakage
from forecast_validation.metrics import evaluate_all_forecasters
from forecast_validation.sample_flags import build_crop_flags_from_repo

DEFAULT_OUTDIR = REPO_ROOT / "forecast_validation" / "results"


def _df_to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for row in df.itertuples(index=False):
        vals = ["—" if pd.isna(v) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def build_markdown_report(
    summary_df: pd.DataFrame,
    flags_df: pd.DataFrame,
    leakage_df: pd.DataFrame,
) -> str:
    """Render reproducible Markdown summary report from observed validation outputs."""
    n_passed = int(leakage_df["passed"].sum())
    n_total_checks = len(leakage_df)

    lines = [
        "# Shared Forecaster Validation Report (Issue #52)",
        "",
        f"**Leakage & Split Audits Passed:** `{n_passed} / {n_total_checks}`",
        "",
        "> [!IMPORTANT]",
        "> **Scientific & Operational Caveats:**",
        "> - Empirical associations between weather indicators and agricultural outcomes are correlational and **do not establish causation**.",
        "> - Do not claim a validated operational predictor unless out-of-time validation demonstrates statistically reliable superiority over naive baselines (`LastValue` / `Climatology`).",
        "> - Missing values remain `NaN` across all pipelines (zero silent imputation).",
        "",
        "## 1. Leakage & Split Audit Summary (`leakage_audit_report_v1.csv`)",
        "",
        _df_to_md_table(leakage_df),
        "",
        "## 2. Standardized Forecaster Metrics (`validation_summary_v1.csv`)",
        "",
        _df_to_md_table(summary_df),
        "",
        "## 3. Per-Crop Sample-Size Flags (`crop_sample_flags_v1.csv`)",
        "",
        _df_to_md_table(flags_df),
        "",
    ]
    return "\n".join(lines)


def run_validation(
    repo_root: Path = REPO_ROOT,
    outdir: Path = DEFAULT_OUTDIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Execute full shared validation suite and write reproducible output files."""
    outdir.mkdir(parents=True, exist_ok=True)

    leakage_df = audit_all_forecaster_leakage(repo_root)
    summary_df = evaluate_all_forecasters(repo_root)
    flags_df = build_crop_flags_from_repo(repo_root)
    report_md = build_markdown_report(summary_df, flags_df, leakage_df)

    summary_df.to_csv(outdir / "validation_summary_v1.csv", index=False)
    flags_df.to_csv(outdir / "crop_sample_flags_v1.csv", index=False)
    leakage_df.to_csv(outdir / "leakage_audit_report_v1.csv", index=False)
    (outdir / "validation_report_v1.md").write_text(report_md, encoding="utf-8")

    return summary_df, flags_df, leakage_df, report_md


def main() -> int:
    parser = argparse.ArgumentParser(description="Issue #52: Shared Time-Aware Forecaster Validation Harness")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    summary_df, flags_df, leakage_df, _ = run_validation(
        repo_root=args.repo_root,
        outdir=args.outdir,
    )

    print(f"Leakage checks passed: {int(leakage_df['passed'].sum())}/{len(leakage_df)}")
    print("\n=== STANDARDIZED FORECASTER METRICS (#49, #50, #51) ===")
    print(summary_df.to_string(index=False))
    print("\n=== PER-CROP SAMPLE-SIZE FLAGS (Issue #7) ===")
    print(flags_df[["crop", "total_obs", "nonzero_area_obs", "zero_area_obs",
                    "min_fold_test_n_area", "min_fold_test_n_yield", "suitability_flag"]].to_string(index=False))
    return 0 if bool(leakage_df["passed"].all()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
