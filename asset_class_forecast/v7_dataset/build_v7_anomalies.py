"""
Build zero-test-leakage weather and yield anomaly z-scores for Issue #72 (v7).

Protocol:
  - Train years (2015, 2016, 2017): LOYO strictly within {2015, 2016, 2017}
      2015 <- {2016, 2017}
      2016 <- {2015, 2017}
      2017 <- {2015, 2016}
    Zero 2018 or 2019 information enters any training-year baseline.
  - Test years (2018, 2019): strictly expanding prior-year baselines (< T)
      2018 <- {2015, 2016, 2017}
      2019 <- {2015, 2016, 2017, 2018}
    Zero 2019 information enters 2018 baselines.

Zero silent imputation: missing or zero-spread observations stay NaN.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ASSET_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
GITHUB_REPO = (REPO_ROOT / "github_repo") if (REPO_ROOT / "github_repo").exists() else REPO_ROOT
CROP_LONG_PATH = GITHUB_REPO / "CropLongFormatv1" / "crop_long_v1.csv"
V6_CONFIG_PATH = ASSET_DIR / "v6_dataset" / "synthetic_training_config_v6.json"
OUT_DIR = Path(__file__).resolve().parent / "results"

TRAIN_YEARS = (2015, 2016, 2017)
TEST_YEARS = (2018, 2019)


def reference_years_for_target(target_year: int) -> tuple[list[int], str]:
    """Return strictly leak-free reference years and baseline protocol label."""
    if target_year in TRAIN_YEARS:
        return [y for y in TRAIN_YEARS if y != target_year], "train_only_loyo"
    if target_year in TEST_YEARS:
        return sorted([y for y in (*TRAIN_YEARS, *TEST_YEARS) if y < target_year]), "forward_chaining"
    raise ValueError(f"Unsupported target year: {target_year}")


def compute_group_anomalies(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    eligible_col: str | None = None,
    min_obs: int = 2,
) -> pd.DataFrame:
    """Compute baseline mean, sample std (ddof=1), and z-scores without test leakage."""
    rows: list[dict] = []
    for keys, grp in df.groupby(group_cols, sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        key_dict = dict(zip(group_cols, key_tuple))
        grp_by_yr = grp.set_index("year")

        for target_year in sorted(grp_by_yr.index.unique()):
            ref_years, protocol = reference_years_for_target(int(target_year))
            row_val = grp_by_yr.loc[target_year, value_col]
            actual = float(row_val) if pd.notna(row_val) else np.nan
            is_elig = bool(grp_by_yr.loc[target_year, eligible_col]) if eligible_col else pd.notna(actual)

            # Reference pool: only eligible finite observations from allowed ref_years
            ref_slice = grp_by_yr.loc[grp_by_yr.index.isin(ref_years)]
            if eligible_col:
                ref_slice = ref_slice[ref_slice[eligible_col].astype(bool)]
            ref_vals = pd.to_numeric(ref_slice[value_col], errors="coerce").dropna().to_numpy(dtype=float)

            n_ref = int(len(ref_vals))
            mean_val = float(np.mean(ref_vals)) if n_ref >= 1 else np.nan
            std_val = float(np.std(ref_vals, ddof=1)) if n_ref >= min_obs else np.nan

            if not is_elig:
                status = "ineligible_observation"
                z_val = np.nan
            elif n_ref < min_obs:
                status = "insufficient_history"
                z_val = np.nan
            elif not np.isfinite(std_val) or std_val <= 0.0:
                status = "zero_baseline_std"
                z_val = np.nan
            elif not np.isfinite(actual):
                status = "missing_observation"
                z_val = np.nan
            else:
                status = "calculated"
                z_val = (actual - mean_val) / std_val

            rows.append({
                **key_dict,
                "year": int(target_year),
                "baseline_protocol": protocol,
                "training_years": ";".join(str(y) for y in ref_years),
                "training_observation_count": n_ref,
                "actual_value": actual,
                "baseline_mean": mean_val,
                "baseline_std": std_val,
                "anomaly_z": z_val,
                "anomaly_status": status,
            })
    return pd.DataFrame(rows)


def build_v7_anomalies(
    crop_long_path: Path = CROP_LONG_PATH,
    weather_cols: list[str] | None = None,
    out_dir: Path = OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate zero-test-leakage weather and yield anomaly CSVs for v7."""
    if weather_cols is None:
        cfg = json.loads(V6_CONFIG_PATH.read_text(encoding="utf-8"))
        weather_cols = list(cfg["weather_feature_columns"])

    cl = pd.read_csv(crop_long_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Deduplicate weather to 1 row per (district_code, year) after verifying crop-row invariance
    wx_dedup = cl[["district_code", "district_name", "year", *weather_cols]].drop_duplicates()
    assert len(wx_dedup) == 65, f"Expected 65 unique district-years for weather, got {len(wx_dedup)}"

    wx_frames: list[pd.DataFrame] = []
    for col in weather_cols:
        window, indicator = col.split("__", 1)
        part = compute_group_anomalies(wx_dedup, ["district_code", "district_name"], col)
        part["weather_feature"] = col
        part["window"] = window
        part["indicator"] = indicator
        wx_frames.append(part)
    wx_out = pd.concat(wx_frames, ignore_index=True)

    # 2. Yield anomalies (modelling_role == 'include' + Issue 4 baseline eligibility rules)
    inc = cl[cl["modelling_role"] == "include"].copy()
    inc["eligible_for_baseline"] = (
        inc["yield_kg_per_ha"].notna()
        & np.isfinite(inc["yield_kg_per_ha"])
        & (inc["yield_kg_per_ha"] > 0.0)
        & (~inc["flag_nan_filled_with_zero"].fillna(False).astype(bool))
        & (~inc["flag_positive_area_zero_production"].fillna(False).astype(bool))
    )
    yd_out = compute_group_anomalies(
        inc,
        ["district_code", "district_name", "crop"],
        "yield_kg_per_ha",
        eligible_col="eligible_for_baseline",
    ).rename(columns={"anomaly_z": "yield_anomaly_zscore"})

    # 3. Built-in leakage assertions before saving
    for frame in (wx_out, yd_out):
        tr_rows = frame[frame["year"].isin(TRAIN_YEARS)]
        assert not tr_rows["training_years"].str.contains("2018|2019", regex=True).any(), "Test year leaked into train!"
        y18 = frame[frame["year"] == 2018]
        assert not y18["training_years"].str.contains("2018|2019", regex=True).any(), "2018/2019 leaked into 2018!"
        y19 = frame[frame["year"] == 2019]
        assert not y19["training_years"].str.contains("2019", regex=True).any(), "2019 leaked into 2019!"

    wx_path = out_dir / "v7_weather_anomalies.csv"
    yd_path = out_dir / "v7_yield_anomalies.csv"
    wx_out.to_csv(wx_path, index=False)
    yd_out.to_csv(yd_path, index=False)
    print(f"[SAVED] {wx_path.name}: {len(wx_out)} rows | {yd_path.name}: {len(yd_out)} rows")
    return wx_out, yd_out


if __name__ == "__main__":
    build_v7_anomalies()
