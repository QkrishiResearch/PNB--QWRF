"""Standardized per-crop sample-size flags derived dynamically from Issue #7 (Issue #52)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def compute_crop_sample_flags(
    ml_df: pd.DataFrame,
    area_df: pd.DataFrame | None = None,
    yield_df: pd.DataFrame | None = None,
    min_fold_test_threshold: int = 10,
    zero_inflated_frac_threshold: float = 0.20,
    minor_acreage_threshold: float = 5.0,
) -> pd.DataFrame:
    """Compute standardized per-crop sample coverage, zero-inflation, and low-sample flags."""
    if ml_df.empty:
        raise ValueError("ml_ready_dataset dataframe is empty.")

    expected_area_years = sorted(area_df["year"].unique()) if area_df is not None and not area_df.empty else []
    expected_yield_years = sorted(yield_df["test_year"].unique()) if yield_df is not None and not yield_df.empty else []

    rows = []
    for crop, grp in ml_df.groupby("crop"):
        total_obs = int(len(grp))
        nonzero_area_obs = int((grp["area_1000_ha"] > 0).sum())
        zero_area_obs = int((grp["area_1000_ha"] == 0).sum())
        missing_area_obs = int(grp["area_1000_ha"].isna().sum())
        zero_area_pct = round(100.0 * zero_area_obs / total_obs, 2) if total_obs > 0 else 0.0
        mean_area = float(grp["area_1000_ha"].mean())
        valid_anom_obs = int(grp["yield_anomaly_kg_per_ha"].notna().sum())

        if expected_area_years:
            a_crop = area_df[area_df["crop"] == crop]
            a_counts = a_crop.groupby("year").size().to_dict()
            min_fold_area = min(int(a_counts.get(y, 0)) for y in expected_area_years)
        else:
            min_fold_area = 0

        if expected_yield_years:
            y_crop = yield_df[(yield_df["crop"] == crop) & (yield_df["model"] == "Climatology")]
            y_counts = y_crop.groupby("test_year").size().to_dict()
            min_fold_yield = min(int(y_counts.get(y, 0)) for y in expected_yield_years)
        else:
            min_fold_yield = 0

        low_sample_area = bool(min_fold_area < min_fold_test_threshold)
        low_sample_yield = bool(min_fold_yield < min_fold_test_threshold)
        zero_inflated = bool((zero_area_obs / total_obs) > zero_inflated_frac_threshold) if total_obs > 0 else False
        minor_acreage = bool(mean_area < minor_acreage_threshold)

        flags = []
        if low_sample_yield or low_sample_area:
            flags.append("LOW_SAMPLE")
        if zero_inflated:
            flags.append("ZERO_INFLATED")
        if minor_acreage:
            flags.append("MINOR_ACREAGE")
        suitability = "SUFFICIENT" if not flags else ";".join(flags)

        rows.append({
            "crop": str(crop),
            "total_obs": total_obs,
            "nonzero_area_obs": nonzero_area_obs,
            "zero_area_obs": zero_area_obs,
            "missing_area_obs": missing_area_obs,
            "zero_area_pct": zero_area_pct,
            "valid_yield_anomaly_obs": valid_anom_obs,
            "mean_area_1000_ha": round(mean_area, 4),
            "min_fold_test_n_area": min_fold_area,
            "min_fold_test_n_yield": min_fold_yield,
            "low_sample_area_flag": low_sample_area,
            "low_sample_yield_flag": low_sample_yield,
            "zero_inflated_flag": zero_inflated,
            "minor_acreage_flag": minor_acreage,
            "suitability_flag": suitability,
        })

    return pd.DataFrame(rows).sort_values("mean_area_1000_ha", ascending=False).reset_index(drop=True)


def build_crop_flags_from_repo(repo_root: Path) -> pd.DataFrame:
    ml_df = pd.read_csv(repo_root / "ml_ready_dataset" / "ml_ready_dataset_v1.csv")
    area_path = repo_root / "area_forecast" / "area_forecast_v1.csv"
    yield_path = repo_root / "yield_forecast" / "results" / "predictions_forward_chaining_v1.csv"
    area_df = pd.read_csv(area_path) if area_path.exists() else None
    yield_df = pd.read_csv(yield_path) if yield_path.exists() else None
    return compute_crop_sample_flags(ml_df, area_df=area_df, yield_df=yield_df)
