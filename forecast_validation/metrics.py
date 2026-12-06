"""Standardized evaluation metrics and interval-integrity checks across #49, #50, #51 (Issue #52)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = ~np.isnan(yt) & ~np.isnan(yp)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(yt[valid] - yp[valid])))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = ~np.isnan(yt) & ~np.isnan(yp)
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.mean((yt[valid] - yp[valid]) ** 2)))


def compute_skill_pct(model_mae: float, baseline_mae: float) -> float:
    """Percentage MAE improvement over baseline (>0 means model beats baseline)."""
    if baseline_mae <= 0 or np.isnan(baseline_mae):
        return float("nan")
    return float((1.0 - model_mae / baseline_mae) * 100.0)


def check_interval_integrity(
    y_pred: np.ndarray,
    pi_low: np.ndarray,
    pi_high: np.ndarray,
) -> dict[str, Any]:
    """Verify interval ordering (pi_low <= pi_high) and containment of point predictions."""
    yp = np.asarray(y_pred, dtype=float)
    lo = np.asarray(pi_low, dtype=float)
    hi = np.asarray(pi_high, dtype=float)
    valid = ~np.isnan(yp) & ~np.isnan(lo) & ~np.isnan(hi)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"n_valid": 0, "n_inverted": 0, "n_point_outside": 0, "intervals_valid": False}
    n_inverted = int((lo[valid] > hi[valid]).sum())
    n_outside = int(((yp[valid] < lo[valid]) | (yp[valid] > hi[valid])).sum())
    return {
        "n_valid": n_valid,
        "n_inverted": n_inverted,
        "n_point_outside": n_outside,
        "intervals_valid": n_inverted == 0 and n_outside == 0,
    }


def compute_interval_coverage(
    y_true: np.ndarray,
    pi_low: np.ndarray,
    pi_high: np.ndarray,
) -> float:
    """Empirical fraction of observations inside [pi_low, pi_high]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(pi_low, dtype=float)
    hi = np.asarray(pi_high, dtype=float)
    valid = ~np.isnan(yt) & ~np.isnan(lo) & ~np.isnan(hi)
    if not valid.any():
        return float("nan")
    return float(np.mean((yt[valid] >= lo[valid]) & (yt[valid] <= hi[valid])))


def evaluate_area_forecaster(df_area: pd.DataFrame) -> list[dict[str, Any]]:
    """Standardized evaluation across all Issue #49 Area baselines and ML models."""
    y_true = df_area["area_1000_ha"].values
    clim_mae = compute_mae(y_true, df_area["pred_Climatology"].values)
    last_mae = compute_mae(y_true, df_area["pred_LastValue"].values)

    model_names = [
        "LastValue", "Climatology", "LinearTrend",
        "XGBoost_L1_LogDelta", "HistGBR_L1_LogDelta",
        "RandomForest_L1_LogDelta", "Ridge_Delta",
    ]
    rows = []
    for m_name in model_names:
        col = f"pred_{m_name}"
        if col not in df_area.columns:
            continue
        yp = df_area[col].values
        mae = compute_mae(y_true, yp)
        rmse = compute_rmse(y_true, yp)

        lo_col, hi_col = f"{col}_pi_low", f"{col}_pi_high"
        if lo_col in df_area.columns and hi_col in df_area.columns:
            integ = check_interval_integrity(yp, df_area[lo_col].values, df_area[hi_col].values)
            cov = round(compute_interval_coverage(y_true, df_area[lo_col].values, df_area[hi_col].values) * 100.0, 2)
            if integ["intervals_valid"]:
                pi_status = "uncalibrated_in_sample_exploratory"
            else:
                pi_status = (
                    f"INVALID_INTERVALS(n_valid={integ['n_valid']},"
                    f"inv={integ['n_inverted']},out={integ['n_point_outside']})"
                )
        else:
            cov = float("nan")
            pi_status = "not_applicable"

        rows.append({
            "forecaster": "Issue_49_Area",
            "target_unit": "1000_ha",
            "model": m_name,
            "n_test_eval": int(len(df_area)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "skill_vs_climatology_pct": round(compute_skill_pct(mae, clim_mae), 2),
            "skill_vs_persistence_pct": round(compute_skill_pct(mae, last_mae), 2),
            "pi_coverage_pct": cov,
            "pi_nominal_pct": 80.0 if not np.isnan(cov) else float("nan"),
            "pi_status": pi_status,
        })
    return rows


def evaluate_yield_forecaster(df_yield: pd.DataFrame) -> list[dict[str, Any]]:
    """Standardized evaluation across all Issue #50 Yield Anomaly models."""
    clim_df = df_yield[df_yield["model"] == "Climatology"]
    clim_mae = compute_mae(clim_df["actual_yield_anomaly"].values, clim_df["predicted_yield_anomaly"].values)

    rows = []
    for m_name in ["Climatology", "XGBoost", "RandomForest", "CatBoost", "Ridge"]:
        grp = df_yield[df_yield["model"] == m_name]
        if grp.empty:
            continue
        yt = grp["actual_yield_anomaly"].values
        yp = grp["predicted_yield_anomaly"].values
        lo = grp["pi_lower_80"].values
        hi = grp["pi_upper_80"].values
        integ = check_interval_integrity(yp, lo, hi)
        mae = compute_mae(yt, yp)
        rmse = compute_rmse(yt, yp)
        cov = compute_interval_coverage(yt, lo, hi) * 100.0
        if integ["intervals_valid"]:
            pi_status = str(grp["pi_method"].iloc[0]) if "pi_method" in grp.columns else "oof_conformal_per_crop_exploratory"
        else:
            pi_status = (
                f"INVALID_INTERVALS(n_valid={integ['n_valid']},"
                f"inv={integ['n_inverted']},out={integ['n_point_outside']})"
            )
        rows.append({
            "forecaster": "Issue_50_Yield",
            "target_unit": "kg_per_ha_anomaly",
            "model": m_name,
            "n_test_eval": int(len(grp)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "skill_vs_climatology_pct": round(compute_skill_pct(mae, clim_mae), 2),
            "skill_vs_persistence_pct": float("nan"),
            "pi_coverage_pct": round(cov, 2),
            "pi_nominal_pct": 80.0,
            "pi_status": pi_status,
        })
    return rows


def evaluate_production_forecaster(df_prod: pd.DataFrame) -> list[dict[str, Any]]:
    """Standardized evaluation across Issue #51 Integrated Production forecasts & scenario envelopes."""
    clim_df = df_prod[df_prod["model"] == "Climatology"].dropna(subset=["actual_production_1000_tons", "predicted_production_1000_tons"])
    clim_mae = compute_mae(clim_df["actual_production_1000_tons"].values, clim_df["predicted_production_1000_tons"].values)

    rows = []
    for m_name in ["Climatology", "XGBoost", "RandomForest", "CatBoost", "Ridge"]:
        grp = df_prod[df_prod["model"] == m_name].dropna(subset=["actual_production_1000_tons", "predicted_production_1000_tons"])
        if grp.empty:
            continue
        yt = grp["actual_production_1000_tons"].values
        yp = grp["predicted_production_1000_tons"].values
        lo = grp["production_scenario_range_low_1000_tons"].values
        hi = grp["production_scenario_range_high_1000_tons"].values
        integ = check_interval_integrity(yp, lo, hi)
        mae = compute_mae(yt, yp)
        rmse = compute_rmse(yt, yp)
        cov = compute_interval_coverage(yt, lo, hi) * 100.0
        scope = str(grp["uncertainty_scope"].iloc[0])
        meth = str(grp["interval_methodology"].iloc[0])
        if integ["intervals_valid"]:
            pi_status = f"{scope}:{meth}"
        else:
            pi_status = (
                f"INVALID_INTERVALS(n_valid={integ['n_valid']},"
                f"inv={integ['n_inverted']},out={integ['n_point_outside']}):{scope}:{meth}"
            )
        rows.append({
            "forecaster": "Issue_51_Production",
            "target_unit": "1000_tons",
            "model": m_name,
            "n_test_eval": int(len(grp)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "skill_vs_climatology_pct": round(compute_skill_pct(mae, clim_mae), 2),
            "skill_vs_persistence_pct": float("nan"),
            "pi_coverage_pct": round(cov, 2),
            "pi_nominal_pct": float("nan"),
            "pi_status": pi_status,
        })
    return rows


def evaluate_all_forecasters(repo_root: Path) -> pd.DataFrame:
    """Load saved outputs for #49, #50, and #51 and return consolidated metrics table."""
    all_rows: list[dict[str, Any]] = []

    area_path = repo_root / "area_forecast" / "area_forecast_v1.csv"
    if area_path.exists():
        all_rows.extend(evaluate_area_forecaster(pd.read_csv(area_path)))

    yield_path = repo_root / "yield_forecast" / "results" / "predictions_forward_chaining_v1.csv"
    if yield_path.exists():
        all_rows.extend(evaluate_yield_forecaster(pd.read_csv(yield_path)))

    prod_path = repo_root / "yield_forecast" / "results" / "production_forecast_v1.csv"
    if prod_path.exists():
        all_rows.extend(evaluate_production_forecaster(pd.read_csv(prod_path)))

    return pd.DataFrame(all_rows)
