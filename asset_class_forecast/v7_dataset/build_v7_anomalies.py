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

Baseline spread (Issue #94):
  With LOYO inside 2015-2017 every training-year baseline has only 2 reference
  years, so a district's own sample std can be near zero (e.g. 0.71 kg/ha) and
  z-scores explode (up to |z| = 1,927). The spread used is therefore

      baseline_std = max(own_std, pooled_std)

  where pooled_std is the pooled within-district spread of all districts in the same
  pool (same crop for yield, same feature for weather) over the SAME reference years
  as the target, so no additional years enter any baseline:
      pooled_var = sum_d sum_y (v_dy - mean_d)^2 / sum_d (n_d - 1)
  Yield pools relative deviations ((v - mean_d) / mean_d), because yield levels
  differ several-fold between districts (pooled_std = pooled_cv x |own mean|).
  Weather pools absolute deviations. Relative pooling was tested for rainfall and
  rejected: dry districts' rainfall varies proportionally more, so a shared CV
  inflated their z-scores (2018-2019 mean z^2: dry 2.32 vs wet 0.51) where absolute
  pooling kept both near 1 (1.40 vs 0.93). Day counts such as hot days can average
  ~0, where a CV is unstable. Per-climate-zone pools (2-6 districts) were also
  rejected: they underestimate spread (2018-2019 mean z^2 1.79 vs 1.18).
  If the crop pool has fewer than MIN_POOLED_DF degrees of freedom, yield falls back
  to a pool of all crops over the same reference years ("pooled_floor_all_crops");
  only if that is also too thin is the row marked `insufficient_pooled_history`
  (NaN), never guessed.
  `own_baseline_std`, `pooled_baseline_std`, `pooled_df` and `baseline_std_source`
  are written for every row.

Zero silent imputation: missing observations, and rows without a usable own or
pooled spread, stay NaN.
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
MIN_POOLED_DF = 3
TEST_YEARS = (2018, 2019)


def reference_years_for_target(target_year: int) -> tuple[list[int], str]:
    """Return strictly leak-free reference years and baseline protocol label."""
    if target_year in TRAIN_YEARS:
        return [y for y in TRAIN_YEARS if y != target_year], "train_only_loyo"
    if target_year in TEST_YEARS:
        return sorted([y for y in (*TRAIN_YEARS, *TEST_YEARS) if y < target_year]), "forward_chaining"
    raise ValueError(f"Unsupported target year: {target_year}")


def pooled_spread(
    df: pd.DataFrame,
    district_col: str,
    value_col: str,
    ref_years: list[int],
    eligible_col: str | None = None,
    relative: bool = False,
) -> tuple[float, int]:
    """Pooled within-district spread over `ref_years` for one pool (all districts).

    Returns (pooled std, pooled degrees of freedom). With `relative`, deviations are
    divided by each district's reference mean, so the result is a pooled CV.
    """
    ref = df[df["year"].isin(ref_years)]
    if eligible_col:
        ref = ref[ref[eligible_col].astype(bool)]
    ss, dof = 0.0, 0
    for _, g in ref.groupby(district_col):
        vals = pd.to_numeric(g[value_col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) < 2:
            continue
        m = float(np.mean(vals))
        if relative:
            if m == 0.0:
                continue
            dev = (vals - m) / m
        else:
            dev = vals - m
        ss += float(np.sum(dev ** 2))
        dof += len(vals) - 1
    return (float(np.sqrt(ss / dof)) if dof > 0 else np.nan), dof


def compute_group_anomalies(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    eligible_col: str | None = None,
    min_obs: int = 2,
    pool_cols: list[str] | None = None,
    relative_pool: bool = False,
    min_pooled_df: int = MIN_POOLED_DF,
    fallback_pool_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute baseline mean, floored baseline std, and z-scores without test leakage.

    `pool_cols` names the columns that define a pool (e.g. ["crop"]); [] pools all
    rows of `df`. None disables the floor (own std only; kept for comparison tests).
    `fallback_pool_cols` is a coarser pool (e.g. [] = all crops) used when the
    `pool_cols` pool has fewer than `min_pooled_df` degrees of freedom.
    """
    district_col = group_cols[0]
    pool_cache: dict[tuple, tuple[float, int]] = {}

    def _pool(key_dict: dict, ref_years: list[int], cols: list[str]) -> tuple[float, int]:
        pkey = (tuple(cols),) + tuple(key_dict[c] for c in cols) + (tuple(ref_years),)
        if pkey not in pool_cache:
            sub = df
            for c in cols:
                sub = sub[sub[c] == key_dict[c]]
            # Deviations are always taken per series (district, plus crop for yield),
            # never across different crops' means, even in the all-crops pool.
            unit = sub[group_cols].astype(str).agg("|".join, axis=1)
            pool_cache[pkey] = pooled_spread(sub.assign(_unit=unit), "_unit", value_col, ref_years, eligible_col, relative_pool)
        return pool_cache[pkey]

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
            own_std = float(np.std(ref_vals, ddof=1)) if n_ref >= min_obs else np.nan

            pooled_std, pooled_df, source = np.nan, 0, "own"
            std_val = own_std
            pool_too_thin = False
            if pool_cols is not None and n_ref >= min_obs:
                spread, pooled_df = _pool(key_dict, ref_years, pool_cols)
                floor_label = "pooled_floor"
                if (pooled_df < min_pooled_df or not np.isfinite(spread)) and fallback_pool_cols is not None:
                    spread, pooled_df = _pool(key_dict, ref_years, fallback_pool_cols)
                    floor_label = "pooled_floor_all_crops"
                if pooled_df < min_pooled_df or not np.isfinite(spread):
                    pool_too_thin = True
                else:
                    pooled_std = spread * abs(mean_val) if relative_pool else spread
                    if not np.isfinite(own_std) or pooled_std > own_std:
                        std_val, source = pooled_std, floor_label

            if not is_elig:
                status = "ineligible_observation"
                z_val = np.nan
            elif n_ref < min_obs:
                status = "insufficient_history"
                z_val = np.nan
            elif pool_too_thin:
                status = "insufficient_pooled_history"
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
                "own_baseline_std": own_std,
                "pooled_baseline_std": pooled_std,
                "pooled_df": int(pooled_df),
                # Which spread the z-score used; "none" whenever no z-score was computed.
                "baseline_std_source": source if status == "calculated" else "none",
                "anomaly_z": z_val,
                "anomaly_status": status,
            })
    return pd.DataFrame(rows)


def compute_v7_anomalies(cl: pd.DataFrame, weather_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weather and yield anomalies from a crop-long frame (the one v7 definition).

    Used by `build_v7_anomalies` and by `verify_v7.py`'s mutation test, so the
    verifier always checks exactly the method that produced the data.
    """
    # 1. Deduplicate weather to 1 row per (district_code, year) after verifying crop-row invariance
    wx_dedup = cl[["district_code", "district_name", "year", *weather_cols]].drop_duplicates()
    assert len(wx_dedup) == 65, f"Expected 65 unique district-years for weather, got {len(wx_dedup)}"

    wx_frames: list[pd.DataFrame] = []
    for col in weather_cols:
        window, indicator = col.split("__", 1)
        # Pool: all districts for this feature, absolute deviations (see module docstring).
        part = compute_group_anomalies(wx_dedup, ["district_code", "district_name"], col, pool_cols=[])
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
    # Pool: all districts growing the same crop (relative deviations, i.e. a pooled CV).
    yd_out = compute_group_anomalies(
        inc,
        ["district_code", "district_name", "crop"],
        "yield_kg_per_ha",
        eligible_col="eligible_for_baseline",
        pool_cols=["crop"],
        relative_pool=True,
        fallback_pool_cols=[],
    ).rename(columns={"anomaly_z": "yield_anomaly_zscore"})
    return wx_out, yd_out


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
    wx_out, yd_out = compute_v7_anomalies(cl, weather_cols)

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
