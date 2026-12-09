"""Problem B inputs: eligibility, relative yields, current crop mix and shrunk risk (Issue #98).

ILLUSTRATIVE. Yield risk only: no prices, costs or income are modelled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]
CROP_LONG = ROOT / "CropLongFormatv1" / "crop_long_v1.csv"
CROP_CALENDAR = ROOT / "crop_calendar" / "crop_calendar_v1.csv"

# Food-grain staples (cereals, millets, pulses); oilseeds, fibre and sugarcane are not.
STAPLE_CROPS = frozenset({
    "rice", "maize", "wheat", "pearl_millet", "finger_millet", "kharif_sorghum", "rabi_sorghum",
    "chickpea", "pigeonpea",
})


def load_crop_long(path: Path = CROP_LONG) -> pd.DataFrame:
    """Crop-level rows only (aggregate and group-category rows excluded), with a usable-yield flag."""
    cl = pd.read_csv(path)
    inc = cl[cl["modelling_role"] == "include"].copy()
    inc["yield_usable"] = (
        inc["yield_kg_per_ha"].notna()
        & (inc["yield_kg_per_ha"] > 0)
        & ~inc["flag_nan_filled_with_zero"].fillna(False).astype(bool)
        & ~inc["flag_positive_area_zero_production"].fillna(False).astype(bool)
    )
    return inc


def eligibility_table(inc: pd.DataFrame) -> pd.DataFrame:
    """Per district and crop: years with usable yield, area share, and eligibility with reason.

    A crop is eligible only if every year has a usable yield; nothing is filled.
    """
    years = sorted(inc["year"].unique())
    rows = []
    for (code, name), g in inc.groupby(["district_code", "district_name"]):
        total_area = float(g["area_1000_ha"].sum())
        for crop, gc in g.groupby("crop"):
            usable = int(gc["yield_usable"].sum())
            area = float(gc["area_1000_ha"].sum())
            ok = usable == len(years)
            r = gc.loc[gc["yield_usable"], "yield_kg_per_ha"]
            rel = r / r.mean() if len(r) else pd.Series(dtype=float)
            rows.append({
                "district_code": code, "district_name": name, "crop": crop,
                "years_with_usable_yield": usable, "years_total": len(years),
                "area_share": area / total_area if total_area else np.nan,
                "relative_yield_sd": float(rel.std(ddof=1)) if len(rel) > 1 else np.nan,
                "relative_yield_min": float(rel.min()) if len(rel) else np.nan,
                "staple": crop in STAPLE_CROPS,
                "eligible": ok,
                "eligibility_reason": "all years usable" if ok else f"only {usable} of {len(years)} years usable (not filled)",
            })
    return pd.DataFrame(rows)


def relative_yields(inc: pd.DataFrame, district_code: int, crops: list[str]) -> pd.DataFrame:
    """Years x crops matrix of r_ct = yield_ct / mean yield of crop c (district)."""
    g = inc[(inc["district_code"] == district_code) & inc["crop"].isin(crops)]
    piv = g.pivot(index="year", columns="crop", values="yield_kg_per_ha")[crops]
    if piv.isna().any().any() or not g["yield_usable"].all():
        raise ValueError("Relative yields need a usable yield for every year and crop (nothing is filled).")
    return piv / piv.mean()


def current_shares(inc: pd.DataFrame, district_code: int, crops: list[str]) -> pd.Series:
    """Area share over all years pooled: each crop's total 2015-2019 area / the selected crops' total.

    This is area-weighted (larger years count more), not the mean of the yearly shares.
    """
    g = inc[(inc["district_code"] == district_code) & inc["crop"].isin(crops)]
    area = g.groupby("crop")["area_1000_ha"].sum()[crops]
    return area / area.sum()


def max_shares(inc: pd.DataFrame, district_code: int, crops: list[str]) -> pd.Series:
    """Highest single-year share of each crop (renormalised over the selected crops)."""
    g = inc[(inc["district_code"] == district_code) & inc["crop"].isin(crops)]
    piv = g.pivot(index="year", columns="crop", values="area_1000_ha")[crops]
    return (piv.div(piv.sum(axis=1), axis=0)).max()


def shrunk_covariance(rel: pd.DataFrame) -> dict:
    """Ledoit-Wolf covariance of relative yields; reports shrinkage and condition numbers.

    With 5 years the sample covariance has rank <= 4 and cannot be used directly.
    """
    X = rel.to_numpy(dtype=float)
    lw = LedoitWolf().fit(X)
    sample = np.cov(X, rowvar=False)
    return {
        "cov": lw.covariance_,
        "shrinkage": float(lw.shrinkage_),
        "condition_number_shrunk": float(np.linalg.cond(lw.covariance_)),
        "condition_number_sample": float(np.linalg.cond(sample)),
        "sample_rank": int(np.linalg.matrix_rank(sample)),
    }


def crop_seasons(crops: list[str], path: Path = CROP_CALENDAR) -> dict[str, str]:
    """Typical season(s) per crop from crop_calendar (information only; areas are annual)."""
    cal = pd.read_csv(path)
    out = {}
    for c in crops:
        s = cal.loc[cal["crop"] == c, "season"].dropna().unique().tolist()
        out[c] = "/".join(sorted(s)) if s else "unknown"
    return out
